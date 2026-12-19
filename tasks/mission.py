"""Condition-gated service mission. Only Plant.tick actuates the live world."""

import numpy as np
from enum import Enum, auto
from controllers.arm_ik import MIRROR
from controllers.locomotion import Walk, blend, rot, H
from tasks.plant import init, need
from environments.scene import PICK, DEST, START, handle, ANGLE


class State(Enum):
    IDLE = auto()
    NAVIGATE_TO_FRIDGE = auto()
    ALIGN_FRIDGE = auto()
    REACH_HANDLE = auto()
    GRASP_HANDLE = auto()
    OPEN_FRIDGE = auto()
    REACH_CAN = auto()
    GRASP_CAN = auto()
    RETRACT_ARM = auto()
    CLOSE_FRIDGE = auto()
    TURN_AROUND = auto()
    CARRY_DRINK = auto()
    ALIGN_TABLE = auto()
    LOWER_BODY = auto()
    PLACE_CAN = auto()
    RELEASE_CAN = auto()
    STAND_UP = auto()
    SUCCESS = auto()
    RECOVERY = auto()
    FAILED = auto()


def world(dock, p):
    return np.r_[dock[:2] + rot(dock[2]) @ p[:2], p[2]]


CARRY = np.array([0.276, -0.20, 0.872])


class Mission:
    def __init__(self, m, mode, seed=None, policy="checkpoints/leg_policy.npz", verbose=False):
        self.mode = mode
        self.seed = seed
        self.verbose = verbose
        self.events = []
        self.log = {}
        self.start = START.copy() if mode in ("walk", "full_task") else PICK.copy()
        self.r = r = init(m, self.start, seed, policy)
        self.g = r.grip
        self.state = None
        self.at = self.start.copy()
        self.a = r.arm
        self.fridge = r.fridge
        self.target = world(
            DEST, [0.302 if self.low else 0.407, -0.2, 0.5575 if self.low else 0.7975]
        )
        self.log.update(
            mode=mode,
            seed=seed,
            target=self.target.tolist(),
            initial_can=r.canpos.tolist(),
            stages=self.events,
        )

    @property
    def low(self):
        return self.mode in ("low_table", "full_task", "fridge")

    def stage(self, key, entry, timeout, action, test):
        state = State[key]
        r = self.r
        prev = self.events[-1] if self.events else None
        row = dict(state=key, start=round(r.d.time, 4), deadline_s=timeout, ok=False)
        self.events.append(row)
        if self.verbose:
            print(
                key,
                round(r.d.time, 2),
                r.footcenter.round(4),
                r.canpos.round(4),
                round(r.angle, 4),
                flush=True,
            )
        r.phase = key
        self.state = state
        r.watchdog = r.d.time + timeout
        try:
            need((not prev or prev["ok"]) and entry(), "entry condition " + key)
            action()
            need(test(), "exit condition " + key)
            row["ok"] = True
        finally:
            row.update(
                end=round(r.d.time, 4),
                foot_xy=r.footcenter.tolist(),
                can=r.canpos.tolist(),
                angle=r.angle,
                force=r.log[-1]["force"].tolist(),
                left_force=r.log[-1]["left_force"].tolist(),
            )

    def held(self):
        return self.g.get_grasp_status("right")

    def grip_left(self):
        return (
            min(self.r.log[-1]["left_force"]) > 1.0
            and 0.047 < self.g.get_gripper_width("left") < 0.058
        )

    def path(self, arm, targets, sec, update=None, mirror=False):
        r = self.r

        def generate(ts):
            q = r.q
            fixed = q[arm.other].copy()
            for t in ts:
                q = arm.solve(q, *targets(t), seed=q[arm.axes])
                if mirror:
                    q[arm.other] = (1 - t) * fixed + t * (MIRROR * q[arm.axes])
                yield q

        r.play(generate, sec, update)

    def reach(self):
        r = self.r
        a = self.a
        self.source = x = r.canpos.copy()
        if not self.fridge:
            base = a.inspect(PICK, x=-0.043)
            base[35:37] = [0.31, -0.26]
            r.at(a.solve(base, world(PICK, [0.213, -0.23, 0.802]), 0.0, 0.02), 1.17)
            r.at(a.solve(base, x, 0.105), 0.91)
        else:
            r.at(a.solve(r.q, x, 0.187), 1.2)
        r.ramp("right", 0.084)
        need(self.g.get_gripper_width("right") > 0.081, "right did not open")
        self.path(a, lambda t: (x, (0.187 if self.fridge else 0.105) * (1 - t), 0.0), 1.25)

    def grasp(self):
        r = self.r
        r.ramp("right", 0.024, 0.6)
        r.wait(0.24)
        need(self.held() and all(min(e["force"]) > 2.0 for e in r.log[-10:]), "no bilateral grasp")
        r.slip0 = r.rel.copy()
        r.carrying = True
        self.log["grasp_s"] = r.d.time
        lift = 0.033 if self.fridge else 0.112
        self.lifted = self.source + [0.0, 0.0, lift]
        self.path(
            self.a,
            lambda t: (self.source + [0.0, 0.0, lift * t], 0.0, 0.035 * t),
            1.24,
            lambda t: setattr(r, "load", 0.35 * blend(t * 4)),
        )
        r.load = 0.35
        duration = 5.06 if self.mode == "grasp" else 0.32
        r.wait(duration)
        z = min(e["can"][2] for e in r.log[-round(duration * 50) :])
        self.log.update(min_lift_m=float(z - self.source[2]), hold_s=duration)
        need(z - self.source[2] > (0.1 if not self.fridge else 0.018), "insufficient lift")

    def retract(self):
        if self.fridge:
            return self.retract_fridge()
        r = self.r
        dst = world(PICK, CARRY)
        self.path(
            self.a,
            lambda t: ((1 - t) * self.lifted + t * dst, 0.0, 0.035 + 0.055 * t),
            1.42,
            mirror=True,
        )
        ready = r.q.copy()
        ready[35:37] = [0.185, -0.07]
        r.at(ready, 0.48)

    def execute(self):
        r = self.r
        self.stage(
            "IDLE",
            lambda: r.m.nu == 30,
            2,
            lambda: r.wait(0.7),
            lambda: r.stable() and r.contact[0],
        )
        if self.mode in ("walk", "full_task"):
            self.navigate()
            if self.mode == "walk":
                return
        if self.fridge:
            self.open_fridge()
        self.stage(
            "REACH_CAN",
            lambda: r.stable() and r.contact[0] and (not self.fridge or r.angle > 1.31),
            6,
            self.reach,
            lambda: r.contact[0] and np.linalg.norm(r.tcp - r.canpos) < 0.006,
        )
        self.stage(
            "GRASP_CAN",
            lambda: self.g.get_gripper_width("right") > 0.081,
            9,
            self.grasp,
            lambda: self.held() and not r.contact[0] and r.stable(),
        )
        if self.mode == "grasp":
            return
        self.stage("RETRACT_ARM", self.held, 6, self.retract, lambda: self.held() and r.stable())
        if self.fridge:
            self.close_fridge()
            if self.mode == "fridge":
                return
        self.transport()
        if self.mode != "carry":
            self.place()

    def run(self):
        r = self.r
        try:
            self.execute()
            need(
                r.stable() and not r.invalid and all(e["ok"] for e in self.events),
                "terminal stability",
            )
            self.state = State.SUCCESS
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            self.log.update(failure=str(exc), failed_phase=r.phase)
            self.state = State.RECOVERY
            self.events.append(
                dict(
                    state="RECOVERY",
                    start=r.d.time,
                    deadline_s=0.55,
                    action="hold position and retain grip",
                )
            )
            r.phase = "RECOVERY"
            r.watchdog = r.d.time + 0.55
            try:
                if r.stable() and not r.invalid:
                    r.wait(0.32)
                self.events[-1]["ok"] = bool(r.stable() and not r.invalid)
            except RuntimeError:
                self.events[-1]["ok"] = False
            self.events[-1]["end"] = r.d.time
            self.state = State.FAILED
            if self.verbose:
                import traceback

                traceback.print_exc()
        self.events.append(
            dict(
                state=self.state.name, start=r.d.time, end=r.d.time, ok=self.state == State.SUCCESS
            )
        )
        r.phase = self.state.name
        r.sample()
        self.log.update(
            passed=self.state == State.SUCCESS,
            sim_s=round(r.d.time, 5),
            steps=r.nsteps,
            min_height_m=r.min_height,
            foot_xy=r.footcenter.tolist(),
            final_angle=r.angle,
            peak_angle=max(e["angle"] for e in r.log),
            unexpected_contacts=r.invalid,
            unexpected_count=r.invalid_count,
            max_limit_error=r.max_qerror,
            peak_torque=r.peak_torque.tolist(),
            final_can=r.canpos.tolist(),
            tilt=r.tilt,
            max_slip_m=max(e["slip"] for e in r.log),
            final_right_width=self.g.get_gripper_width("right"),
        )
        return self.log

    def walk_to(self, goal):
        r = self.r
        start = self.at
        diff = goal - start
        lateral = max(abs((rot(t).T @ diff[:2])[1]) for t in np.linspace(start[2], goal[2], 9))
        n = max(
            1,
            int(
                np.ceil(
                    max(np.linalg.norm(diff[:2]) / 0.153, lateral / 0.064, abs(diff[2]) / 0.226)
                )
            ),
        )
        first = int((rot(start[2]).T @ diff[:2])[1] < 0)
        walk = Walk(
            r.m,
            start,
            goal,
            upper=r.q[r.body.iq[12:26]],
            load=r.load,
            first=first,
            step=max(0.0001, np.linalg.norm(diff[:2]) / (n - 0.01)),
            ang=0.227,
        )
        if np.dot(walk.q[0, 3:7], r.q[3:7]) < 0:
            walk.q[:, 3:7] *= -1
        if np.linalg.norm(r.q[:19] - walk.q[0, :19]) > 0.003:
            r.at(walk.q[0], 0.7)
        r.run(walk, r.phase)
        self.at = goal.copy()
        err = np.linalg.norm(r.footcenter - goal[:2])
        yaw = abs(np.angle(np.exp(1j * (r.yaw - goal[2]))))
        self.log.setdefault("navigation", []).append(
            dict(
                goal=goal.tolist(),
                error_m=float(err),
                yaw_rad=float(yaw),
                loaded=r.carrying,
                peak_command=np.max(abs(walk.command[:, :3]), axis=0).tolist(),
            )
        )
        need(err < 0.035 and yaw < 0.075, f"docking error {err:.3f}/{yaw:.3f}")

    def velocity(self, vx, vy, yaw_rate, seconds):
        from planning.velocity import command_goal

        g = command_goal(self.at, vx, vy, yaw_rate, seconds)
        if vx == vy == yaw_rate == 0:
            self.r.wait(seconds)
        elif vx == vy == 0:
            self.walk_to(g)
        else:
            self.route_to(g)

    def route_to(self, goal):
        from planning.grid import route

        for pt in route(self.at, goal, self.fridge)[1:]:
            self.walk_to(np.r_[pt, goal[2]])

    def align(self, goal):
        r = self.r
        q = self.a.stand(goal, x=-0.043)
        q[r.body.iq[12:26]] = r.q[r.body.iq[12:26]]
        r.at(q, 0.68)
        r.wait(0.34)
        need(
            np.linalg.norm(r.footcenter - goal[:2]) < 0.025
            and abs(np.angle(np.exp(1j * (r.yaw - goal[2])))) < 0.06,
            "alignment",
        )

    def navigate(self):
        r = self.r

        def nav():
            q = self.a.solve(self.a.stand(self.start), world(self.start, [0.19, -0.244, 0.858]))
            q[self.a.other] = MIRROR * q[self.a.axes]
            r.at(q, 1.32)
            start = r.footcenter.copy()
            self.route_to(PICK)
            self.log["empty_m"] = float(np.linalg.norm(r.footcenter - start))

        self.stage(
            "NAVIGATE_TO_FRIDGE",
            r.stable,
            32,
            nav,
            lambda: self.log["empty_m"] >= 3.95 and r.stable(),
        )
        self.stage("ALIGN_FRIDGE", r.stable, 4, lambda: self.align(PICK), r.stable)

    def transport(self):
        r = self.r
        start = r.footcenter.copy()

        def turn():
            self.route_to(np.array([1.54, 0.0, 0.0]))
            self.walk_to(np.array([1.54, 0.0, np.pi]))

        self.stage(
            "TURN_AROUND",
            self.held,
            22,
            turn,
            lambda: self.held() and r.stable() and abs(abs(r.yaw) - np.pi) < 0.06,
        )
        self.stage(
            "CARRY_DRINK",
            self.held,
            27,
            lambda: self.route_to(DEST),
            lambda: self.held() and r.stable(),
        )
        self.log["carried_m"] = float(np.linalg.norm(r.footcenter - start))
        self.stage(
            "ALIGN_TABLE",
            self.held,
            4,
            lambda: self.align(DEST),
            lambda: r.stable() and self.held() and self.log["carried_m"] > 3.94,
        )

    def place(self):
        r = self.r
        goal = self.target
        if self.low:
            self.stage(
                "LOWER_BODY",
                lambda: r.stable() and self.held(),
                7,
                self.lower_body,
                lambda: r.d.qpos[2] < 0.55 and self.held() and r.stable(),
            )

        def deposit():
            hover = goal + [0.0, 0.0, 0.094]
            if not self.low:
                start = world(DEST, CARRY)
                self.path(
                    self.a, lambda t: (start * (1 - t) + hover * t, 0.0, 0.09 - 0.055 * t), 1.5
                )
            self.path(self.a, lambda t: (hover - [0, 0, 0.0947 * t], 0.0, 0.035 * (1 - t)), 1.52)
            for depth in [0.0013, 0.0019, 0.0026]:
                if r.contact[1]:
                    break
                r.at(self.a.solve(r.q, goal - [0, 0, depth], seed=r.q[self.a.axes]), 0.18)
            need(r.contact[1] and r.tilt < 10, "table not supporting payload")
            r.carrying = False
            r.slip0 = None
            r.wait(0.2, lambda t: setattr(r, "load", 0.35 * (1 - blend(t))))
            r.load = 0.0

        self.stage(
            "PLACE_CAN",
            lambda: self.held() and not r.contact[1],
            6,
            deposit,
            lambda: r.contact[1] and r.tilt < 10 and np.linalg.norm(r.canpos - goal) < 0.05,
        )

        def release():
            def relax(t):
                self.g.set_gripper_force("right", 16 * (1 - blend(2.5 * t)))
                self.g.set_gripper_width("right", 0.024 + 0.060 * blend((t - 0.10) / 0.8))

            r.wait(0.65, relax)
            self.g.release("right")
            r.wait(0.16)
            need(r.contact[1] and max(r.log[-1]["force"]) < 0.02, "failed release")
            self.log["released_at_s"] = r.d.time
            self.path(self.a, lambda t: (goal, 0.106 * t, 0.0), 1.14)

        self.stage(
            "RELEASE_CAN",
            lambda: r.contact[1],
            4,
            release,
            lambda: r.contact[1]
            and self.g.get_gripper_width("right") > 0.08
            and np.linalg.norm(r.tcp - r.canpos) > 0.08,
        )

        def rise():
            if self.low:
                self.rise_body()
            else:
                high = self.a.solve(self.a.stand(DEST), world(DEST, [0.215, -0.24, 0.88]))
                high[self.a.other] = MIRROR * high[self.a.axes]
                r.at(high, 1.24)
            self.route_to(np.array([-1.67, 0.0, np.pi]))
            r.at(self.a.stand(self.at, x=-0.066), 1.46)
            r.wait(3.22)
            last = r.log[-151:]
            dof = r.m.joint("can_free").dofadr[0]
            self.log.update(
                placement_error_m=float(np.linalg.norm(r.canpos - goal)),
                independent_s=round(last[-1]["time"] - last[0]["time"], 6),
                final_clearance_m=float(np.linalg.norm(r.tcp - r.canpos)),
            )
            need(
                all(
                    x["table"][1]
                    and x["tilt"] < 10
                    and np.linalg.norm(x["can"] - goal) < 0.05
                    and max(x["force"]) < 0.01
                    and x["width"] > 0.08
                    and all(x["feet"])
                    and np.linalg.norm(x["qvel"][dof : dof + 3]) < 0.005
                    and np.linalg.norm(x["qvel"][dof + 3 : dof + 6]) < 0.08
                    for x in last
                ),
                "independent support test",
            )

        self.stage(
            "STAND_UP",
            lambda: r.contact[1],
            18,
            rise,
            lambda: r.stable()
            and r.d.qpos[2] > 0.68
            and self.log["final_clearance_m"] > 0.18
            and (not self.fridge or abs(r.angle) < 0.035),
        )

    def squat(self, ts, rise=False):
        # Preserve both stance anchors under the floating pelvis throughout knee flexion.
        a = self.a
        q = self.r.q
        for t in ts:
            u = 1 - t if rise else t
            base = a.stand(DEST, x=-0.043 - 0.068 * u, height=H - (H - 0.489) * u)
            base[35:37] = [0.185 + 0.12 * u, -0.07]
            if not rise:
                xyz = (1 - u) * world(DEST, CARRY) + u * (self.target + [0.0, 0.0, 0.094])
                pitch = 0.09 - 0.055 * u
            else:
                xyz = (1 - u) * world(DEST, [0.215, -0.24, 0.88]) + u * (
                    self.target + [0, 0, 0.094]
                )
                pitch = 0.035 * u
            base = a.solve(base, xyz, pitch=pitch, seed=q[a.axes])
            base[a.other] = MIRROR * base[a.axes]
            q = base
            yield q

    def lower_body(self):
        r = self.r
        r.play(self.squat, 2.34)
        r.wait(0.34)

    def rise_body(self):
        r = self.r
        q = self.a.solve(r.q, self.target + [0, 0, 0.094], 0.106, 0.035, seed=r.q[self.a.axes])
        r.at(q, 1.15)
        self.path(self.a, lambda t: (self.target + [0.0, 0.0, 0.094], 0.106 * (1 - t), 0.035), 0.92)
        r.play(lambda ts: self.squat(ts, True), 2.35)
        r.wait(0.32)

    def open_fridge(self):
        r = self.r
        g = self.g
        a = r.left
        x = handle(0)

        def reach_handle():
            base = a.inspect(PICK, x=-0.043)
            # Lift the right wrist clear of the entire descending front.
            base = r.arm.solve(base, [2.23, -0.23, 1.118], pitch=0.53)
            r.at(a.solve(base, [2.205, 0.26, 0.80]), 1.16)
            r.at(a.solve(base, x, 0.08), 1.34)
            r.ramp("left", 0.084)
            self.path(a, lambda t: (x, 0.08 * (1 - t), 0.0), 1.16)

        def grasp_handle():
            g.set_gripper_force("left", 24.0)
            r.ramp("left", 0.010, 0.58)
            r.wait(0.24)

        def pull():
            self.path(a, lambda t: (handle(ANGLE * t), 0.0, 0.0), 2.36)
            r.wait(0.24)

        self.stage(
            "REACH_HANDLE",
            lambda: r.stable() and abs(r.angle) < 0.03,
            6,
            reach_handle,
            lambda: np.linalg.norm(r.knob - r.left_tcp) < 0.006
            and g.get_gripper_width("left") > 0.08,
        )
        self.stage(
            "GRASP_HANDLE",
            lambda: np.linalg.norm(r.knob - r.left_tcp) < 0.006,
            2,
            grasp_handle,
            self.grip_left,
        )
        self.stage(
            "OPEN_FRIDGE",
            self.grip_left,
            4,
            pull,
            lambda: r.angle > 1.37 and np.linalg.norm(r.knob - r.left_tcp) < 0.018,
        )

    def retract_fridge(self):
        # First clear the lip of the shelf, then park the can outside the door sweep.
        p = np.array([2.25, -0.209, 0.944])
        self.park = np.array([2.207, -0.448, 0.929])
        self.path(self.a, lambda t: ((1 - t) * self.lifted + t * p, 0.0, 0.035), 1.32)
        self.path(self.a, lambda t: ((1 - t) * p + t * self.park, 0.0, 0.035), 1.52)
        need(self.r.canpos[1] < -0.39, "can still inside closing arc")

    def close_fridge(self):
        r = self.r
        g = self.g
        a = r.left

        def close():
            self.path(a, lambda t: (handle(ANGLE * (1 - t) - 0.020 * t), 0.0, 0.0), 2.4)
            r.wait(0.24)
            need(abs(r.angle) < 0.055, "door stalled")
            r.ramp("left", 0.084, 0.51)
            g.release("left")
            self.path(a, lambda t: (handle(0), 0.088 * t, 0.0), 1.08)
            r.ramp("left", 0.038)
            goal = world(PICK, CARRY)
            self.path(
                self.a,
                lambda t: ((1 - t) * self.park + t * goal, 0.0, 0.035 + 0.055 * t),
                1.64,
                mirror=True,
            )
            ready = r.q.copy()
            ready[35:37] = [0.185, -0.07]
            r.at(ready, 0.5)

        self.stage(
            "CLOSE_FRIDGE",
            lambda: self.held() and r.angle > 1.29 and np.linalg.norm(r.left_tcp - r.knob) < 0.019,
            9,
            close,
            lambda: abs(r.angle) < 0.035
            and r.stable()
            and self.held()
            and max(r.log[-1]["left_force"]) < 0.01,
        )
