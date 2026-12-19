"""500 Hz actuator-only integration, 50 Hz observation and independent contact audit."""

import numpy as np
import mujoco as mj
from controllers.arm_ik import Arm
from controllers.locomotion import blend
from simulation.environment import Robot, Segment
from scripts.safety import inside
import json

RANGES = json.loads(inside("configs/service_protocol.json").read_text())
from training.policy import Residual


class Fault(RuntimeError):
    pass


def need(ok, msg):
    if not ok:
        raise Fault(msg)


def init(m, start, seed=None, policy="checkpoints/leg_policy.npz"):
    q = Arm(m).stand(start, x=-0.066)
    if seed is not None:
        rng = np.random.default_rng(seed)
        j = m.joint("can_free").qposadr[0]
        q[j : j + 2] += rng.uniform(*RANGES["initial_can_xy_m"], size=2)
        q[0:2] += rng.uniform(*RANGES["initial_pelvis_xy_m"], size=2)
        for geom in ("left_pad_1", "left_pad_2", "right_pad_1", "right_pad_2"):
            m.geom(geom).friction[0] = rng.uniform(*RANGES["pad_friction"])
        m.geom("floor").friction[0] = rng.uniform(*RANGES["floor_friction"])
    r = Plant(m, q, policy=Residual(m, policy))
    r.left = Arm(m, "left")
    r.policy.reset()
    r.watchdog = np.inf
    r.monitor = r.guard
    return r


class Plant(Robot):
    @property
    def angle(self):
        return float(self.d.qpos[self.hinge]) if self.hinge is not None else 0.0

    @property
    def left_tcp(self):
        return self.d.site_xpos[self.left_site]

    @property
    def knob(self):
        return self.d.geom_xpos[self.handleid]

    @property
    def yaw(self):
        a = self.d.xmat[1]
        return float(np.arctan2(a[3], a[0]))

    def __init__(self, m, *args, **kw):
        self.fridge = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, "fridge_hinge") >= 0
        self.handleid = m.geom("handle").id if self.fridge else -1
        self.hinge = m.joint("fridge_hinge").qposadr[0] if self.fridge else None
        self.left_site = m.site("left_gripper_tcp").id
        self.invalid = []
        self.invalid_count = 0
        self.min_height = 1
        self.max_qerror = 0.0
        self.limit_indices = m.actuator_trnid[:26, 0]
        self.robot = m.body_rootid[m.geom_bodyid] == m.body("pelvis").id
        self.padset = {m.geom(s + "_pad_" + i).id for i in "12" for s in ["left", "right"]}
        self.limits = m.jnt_range[self.limit_indices]
        self.nsteps = 0
        self.inputs = []
        super().__init__(m, *args, **kw)
        self.observer = self.observe

    def observe(self, m, d):
        self.nsteps += 1
        if d.xfrc_applied.any() or d.qfrc_applied.any():
            raise Fault("external forces are disallowed")
        self.inputs.append(d.ctrl.copy())
        self.peak_torque = np.maximum(self.peak_torque, np.abs(d.ctrl))
        for a, b in d.contact.geom:
            if (a == self.floor and b in self.foot) or (b == self.floor and a in self.foot):
                continue
            if a == self.can or b == self.can:
                k = b if a == self.can else a
                if k in self.tables or k in self.grip.pad["right"]:
                    continue
            elif self.handleid in (a, b):
                if (a if b == self.handleid else b) in self.grip.pad["left"]:
                    continue
            elif not self.robot[a] and not self.robot[b]:
                continue
            self.invalid_count += 1
            if len(self.invalid) < 6:
                self.invalid.append(
                    [
                        round(d.time, 4),
                        self.phase,
                        *[m.geom(g).name or m.body(m.geom_bodyid[g]).name for g in (a, b)],
                    ]
                )

    def sample(self):
        super().sample()
        pos = self.d.qpos[self.body.iq[:26]]
        self.max_qerror = max(
            self.max_qerror,
            float(np.maximum(pos - self.limits[:, 1], self.limits[:, 0] - pos).max()),
        )
        self.min_height = min(self.min_height, float(self.d.qpos[2]))
        self.log[-1].update(
            angle=self.angle,
            left_force=self.grip.forces("left", self.handleid) if self.fridge else np.zeros(2),
            left_width=self.grip.get_gripper_width("left"),
            left_tcp=self.left_tcp.copy(),
            yaw=self.yaw,
        )

    def guard(self):
        need(np.isfinite(self.d.qpos).all(), "non-finite state")
        need(self.d.time < self.watchdog, "timeout " + self.phase)
        need(self.d.xmat[1, 8] > 0.84 and self.d.qpos[2] > 0.42, "fall")
        need(self.max_qerror < 0.025, "joint limit " + str(self.max_qerror))
        need(not self.invalid, "unexpected contact " + str(self.invalid[:1]))
        if self.carrying:
            need(self.canpos[2] > 0.49 and self.log[-1]["slip"] < 0.018, "lost payload")
            need(min(self.log[-1]["force"]) > 1.0, "lost right pad contact")

    def stable(self):
        return (
            all(self.support) and np.linalg.norm(self.d.qvel[:6]) < 0.1 and self.d.xmat[1, 8] > 0.99
        )

    def play(self, poses, seconds, update=None):
        ts = blend(np.linspace(0, 1, round(seconds * 50) + 1))
        self.run(Segment(list(poses(ts))), self.phase, update)

    def at(self, q, seconds, update=None):
        self.move(q, seconds, self.phase, update)

    def wait(self, sec, update=None):
        self.hold(sec, self.phase, update)

    def ramp(self, side, width, sec=0.41):
        w0 = self.grip.get_gripper_width(side)
        self.wait(sec, lambda t: self.grip.set_gripper_width(side, w0 + (width - w0) * blend(t)))
        self.grip.set_gripper_width(side, width)
