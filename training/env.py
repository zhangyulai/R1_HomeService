"""MJLab environment adapter for independent, floating-base native MuJoCo episodes."""

from copy import copy
import math
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
import torch
from tensordict import TensorDict

from controllers.gripper import Grippers
from controllers.locomotion import REST, Walk
from controllers.whole_body import WholeBody
from simulation.cola import add_can
from training.mjlab_bridge import Managers, register
from training.policy import Sense, Filter, safe
from training.rewards import score

STATE = mj.mjtState.mjSTATE_INTEGRATION
ROUTES = ("carry_back", "forward", "carry_turn", "side", "carry_forward", "retreat", "turn", "stand")


def model():
    """The service robot and the same unbound can, on a clear, flat practice lane."""
    path = safe("assets/robots/r1/r1.xml")
    root = ET.parse(path).getroot()
    root.find("option").set("impratio", "30")
    world = root.find("worldbody")
    ET.SubElement(
        world,
        "geom",
        name="floor",
        type="plane",
        size="7 7 .1",
        friction="1 .006 .0001",
        solref=".006 1",
        solimp=".97 .999 .001",
    )
    # The unattended can starts on the floor, clear of the walking lane.
    add_can(root).set("pos", "4 2 .05751")
    for body in world.iter():
        for g in body.findall("geom"):
            if g.get("contype") == "0" and g.get("conaffinity") == "0":
                body.remove(g)
    meshdir = path.parent / root.find("compiler").attrib.pop("meshdir", "")
    used = {geom.get("mesh") for geom in world.iter("geom")}
    assets = root.find("asset")
    for a in list(assets):
        if a.tag in ("material", "texture") or (a.tag == "mesh" and a.get("name") not in used):
            assets.remove(a)
        elif a.tag == "mesh":
            a.set("file", str(safe((meshdir / a.get("file")).resolve())))
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    if (m.nq, m.nv, m.nu, m.neq) != (44, 42, 30, 0) or m.opt.timestep != 0.002:
        raise RuntimeError("Training expects the R1 EDU, two Dex1-1 grippers and a free can")
    return m


class Episode:
    """One physical world per worker. Only reset/restore can assign simulator state."""

    def __init__(self, base, cfg, seed, lane, restored=None):
        self.base, self.m = base, copy(base)
        self.d = mj.MjData(self.m)
        self.sensor = Sense(self.m, estimate_payload=True)
        self.f = Filter(self.sensor, cfg)
        self.cfg, self.seed, self.lane = cfg, seed, lane
        self.round = -1 if restored is None else restored["round"] - 1
        self.reset()
        if restored is not None:
            self.restore(restored)

    def randomize(self, rng):
        m = self.m
        m.body_mass[:] = self.base.body_mass
        m.body_inertia[:] = self.base.body_inertia
        # Vary bare arm, claw, shoe contact and real free-object inertia independently.
        # For non-grasp tasks vary the equivalent mass of a wrist attachment instead.
        arm_scale = rng.uniform(0.98, 1.02)
        claw_scale = rng.uniform(0.94, 1.06)
        self.payload = 0.0 if self.carry or self.kind in ("stand", "forward") else rng.uniform(0.0, 0.5)
        if self.kind == "retreat":
            self.payload = 0.5
        for j in range(1, m.nbody):
            name = m.body(j).name
            if name == "can":
                scale = (rng.uniform(0.31, 0.39) if self.carry else 0.35) / m.body_mass[j]
            elif "Dex1" in name:
                scale = claw_scale
                if name == "right_Dex1_base_link":
                    scale += self.payload / m.body_mass[j]
            else:
                scale = arm_scale if any(x in name for x in ("shoulder", "elbow", "wrist")) else 1.0
            m.body_mass[j] *= scale
            m.body_inertia[j] *= scale
        mu = rng.uniform(0.86, 1.1)
        m.geom("floor").friction[0] = mu
        self.domain = dict(
            arm_scale=arm_scale,
            claw_scale=claw_scale,
            floor_friction=mu,
            wrist_mass_kg=self.payload,
            can_kg=float(m.body_mass[self.sensor.can]),
        )
        mj.mj_setConst(m, self.d)

    def plan(self, rng):
        if self.carry:
            idx = ("carry_back", "carry_turn", "carry_forward").index(self.kind)
            with np.load(safe("training/carry_reset.npz"), allow_pickle=False) as f:
                self.q0, self.v0 = f["qpos"][idx], f["qvel"][idx]
            heading = np.pi / 2
            start, end = [
                ([0.0, 0.0, 0.0], [-0.55, 0.0, 0.0]),
                ([-0.55, 0.0, 0.0], [-0.55, 0.0, heading]),
                ([-0.55, 0.0, heading], [-0.55, rng.uniform(0.85, 1.45), heading]),
            ][idx]
            upper = self.q0[self.sensor.j[12:26]]
            return Walk(self.m, start, end, upper=upper, load=0.35)

        target = {
            "forward": [rng.uniform(0.4, 0.8), 0.0, 0.0],
            "retreat": [-0.42, 0.0, 0.0],
            "turn": [0.0, 0.0, rng.choice([-1, 1]) * rng.uniform(0.38, 1.2)],
            "side": [0.0, rng.choice([-1, 1]) * 0.22, 0.0],
            "stand": [0.0, 0.0, 0.0],
        }[self.kind]
        upper = REST.copy()
        upper[:2] += rng.uniform(-0.035, 0.035, 2)
        upper[2] += rng.uniform(-0.14, 0.12)
        upper[7:12] = [
            rng.uniform(-0.18, 0.1),
            rng.uniform(-0.29, -0.235),
            0.145,
            rng.uniform(-0.46, -0.18),
            rng.uniform(-0.1, 0.1),
        ]
        upper[12:] += rng.uniform(-0.12, 0.08, 2)
        step = 0.060 if self.kind == "side" else rng.uniform(0.11, 0.155)
        w = Walk(
            self.m,
            np.zeros(3),
            target,
            upper=upper,
            step=step,
            half=rng.uniform(0.494, 0.534),
            first=int(rng.integers(2)),
        )
        if self.kind == "stand":
            for x in (w.q, w.weight, w.yaw):
                x[:] = x[0]
            w.v.fill(0)
            w.a.fill(0)
            w.command[:, :3] = 0
        return w

    def reset(self):
        self.round += 1
        self.id = self.seed + self.lane + 10000 * self.round
        rng = np.random.default_rng(self.id)
        self.kind = ROUTES[(self.lane + self.round * 3) % len(ROUTES)]
        self.carry = self.kind.startswith("carry")
        self.randomize(rng)
        self.walk = self.plan(rng)
        self.i, self.unheld, self.done, self.status = 0, 0, False, "running"
        self.servo = WholeBody(self.m)
        self.servo.freq[6:18] *= rng.uniform(0.988, 1.012)
        self.servo.limit[:12] *= rng.uniform(0.965, 1.0)
        self.delay = int(rng.integers(2))
        self.previous_cmd = np.zeros(12)
        self.f.previous.fill(0.0)
        d = self.d
        mj.mj_resetData(self.m, d)
        self.grip = Grippers(self.m, d)
        if self.carry:
            # Initial state of a previously integrated physical grasp. No attachment.
            d.qpos[:] = self.q0
            d.qvel[:] = self.v0
            self.grip.set_gripper_width("right", 0.024)
        else:
            d.qpos[:] = self.walk.q[0]
        self.grip.set_gripper_width("left", 0.038)
        d.qpos[7:19] += rng.normal(scale=0.0006, size=12)
        d.qvel[:3] += rng.normal(scale=0.008, size=3)
        # Apply the gripper motor setpoint before evaluating initial normal forces.
        self.grip.drive()
        mj.mj_forward(self.m, d)
        self.origin = d.qpos[:3].copy()
        self.offset = self.relative()
        self.max_pose = self.max_slip = self.max_tilt = self.total = self.rms = 0.0
        self.min_force = math.inf
        self.observe()
        if self.carry and not self.grip.get_grasp_status("right"):
            raise ValueError("V6 grasp reset has no bilateral can contact on this model")

    def relative(self):
        d, s = self.d, self.sensor
        return d.site_xmat[s.tcp].reshape(3, 3).T @ (d.xpos[s.can] - d.site_xpos[s.tcp])

    def observe(self):
        self.command = self.walk.command[self.i]
        self.ref = self.walk.q[self.i, self.sensor.j[:26]]
        self.obs, self.x = self.sensor.read(self.d, self.command, self.ref, self.carry, self.f.previous)

    def step(self, action):
        if self.done:
            raise RuntimeError("Ended episode requires reset")
        prev = self.f.previous.copy()
        req = self.f.apply(action, self.ref)
        self.rms += float(np.mean(req**2))
        applied = self.previous_cmd if self.delay else req
        for j in range(10):
            q, v, acc, w = self.walk.sample(self.i + 0.1 * j)
            mj.mj_step1(self.m, self.d)
            self.servo.torque(self.d, q, v, acc, w, 0.35 if self.carry else 0.0, applied)
            self.grip.drive()
            mj.mj_step2(self.m, self.d)
        self.previous_cmd = req
        self.i += 1
        mj.mj_forward(self.m, self.d)
        self.observe()
        if self.carry:
            force = float(self.grip.get_gripper_contact("right").min())
            self.unheld = self.unheld + 1 if force < 1.0 else 0
            self.max_slip = max(self.max_slip, float(np.linalg.norm(self.relative() - self.offset)))
            self.max_tilt = max(
                self.max_tilt,
                float(np.degrees(np.arccos(np.clip(self.d.xmat[self.sensor.can, 8], -1.0, 1.0)))),
            )
            self.min_force = min(self.min_force, force)
        self.scores, reason = score(self, self.x, self.f.previous - prev)
        self.total += float(self.scores @ np.asarray(list(self.cfg["weights"].values()))) * 0.02
        self.last_error = float(np.linalg.norm(self.d.qpos[:2] - self.walk.q[self.i, :2]))
        self.max_pose = max(self.max_pose, self.last_error)
        self.failure = reason is not None
        self.finished = self.i >= self.walk.n - 1
        self.done = self.finished or self.failure
        if self.done:
            r = self.d.xmat[self.sensor.base]
            yaw = math.atan2(r[3], r[0]) - self.walk.yaw[self.i]
            self.yaw_error = abs(math.degrees(math.remainder(yaw, 2 * math.pi)))
            reached = self.last_error < 0.03 and self.yaw_error < 5.0
            self.status = reason or ("reached" if reached else "offset")

    def metrics(self):
        return dict(
            seed=self.id,
            route=self.kind,
            status=self.status,
            steps=self.i,
            net_distance_m=float(np.linalg.norm(self.d.qpos[:2] - self.origin[:2])),
            final_tracking_error_m=self.last_error,
            final_yaw_error_deg=self.yaw_error,
            max_tracking_error_m=self.max_pose,
            residual_rms_rad=math.sqrt(self.rms / self.i),
            return_total=self.total,
            carry=self.carry,
            delay_ticks=self.delay,
            min_finger_force_N=self.min_force if self.carry else None,
            max_offset_change_m=self.max_slip,
            max_tilt_deg=self.max_tilt,
            domain=self.domain,
        )

    # torch weights_only=True can read the float tensors and plain Python metadata below.
    running = ("round", "i", "unheld", "rms", "max_pose", "max_slip", "max_tilt", "total", "min_force")

    def snapshot(self):
        state = np.empty(mj.mj_stateSize(self.m, STATE))
        mj.mj_getState(self.m, self.d, state, STATE)
        return dict(
            mujoco=torch.from_numpy(state),
            filtered=torch.tensor(self.f.previous),
            previous=torch.tensor(self.previous_cmd),
            obs=torch.tensor(self.obs),
            **{key: getattr(self, key) for key in self.running}
        )

    def restore(self, snapshot):
        # Preserve mjSTATE_INTEGRATION, including the solver's warm start.
        for key in self.running:
            setattr(self, key, snapshot[key])
        self.f.previous[:] = snapshot["filtered"].numpy()
        self.previous_cmd = snapshot["previous"].numpy().copy()
        state = snapshot["mujoco"].numpy()
        mj.mj_setState(self.m, self.d, state, STATE)
        mj.mj_forward(self.m, self.d)
        mj.mj_setState(self.m, self.d, state, STATE)
        self.observe()
        np.testing.assert_array_equal(self.obs, snapshot["obs"].numpy())


class Batch:
    """CPU integration, explicit device transfer for RSL-RL batches."""

    def __init__(self, cfg, episodes):
        self.envs = episodes
        self.num_envs = len(episodes)
        self.device = "cpu"
        sensor = episodes[0].sensor
        self.num_actions = sensor.nleg
        self.scene = {"r1": episodes}
        self.features = torch.from_numpy(np.stack([e.obs for e in episodes]))
        self.scores = torch.zeros(self.num_envs, len(cfg["weights"]))
        self.failure = torch.zeros(self.num_envs, dtype=torch.bool)
        self.finished = self.failure.clone()
        self.cfg, self.rl = register(cfg, sensor)
        self.cfg.scene.num_envs = self.num_envs
        self.managers = Managers(self.cfg, self)
        self.events = []

    def advance(self, actions):
        for row, a in zip(self.envs, actions, strict=True):
            row.step(a)
        self.features = torch.from_numpy(np.stack([e.obs for e in self.envs]))
        self.scores = torch.from_numpy(np.stack([e.scores for e in self.envs]))
        self.failure = torch.tensor([e.failure for e in self.envs])
        self.finished = torch.tensor([e.finished for e in self.envs])
        if not torch.isfinite(self.scores).all():
            raise FloatingPointError("reward error")

    def get_observations(self):
        obs = self.managers.observation()
        return TensorDict({"actor": obs}, batch_size=[self.num_envs], device=self.device)

    def step(self, actions):
        reward, ends = self.managers.step(actions)
        if ends.any():
            ids = torch.where(ends)[0]
            for i in ids.tolist():
                e = self.envs[i]
                self.events.append(e.metrics())
                e.reset()
                self.features[i] = torch.from_numpy(e.obs)
            self.managers.reset(ids)
        # Each completed finite route has a terminal value of zero.
        return self.get_observations(), reward, ends, {}
