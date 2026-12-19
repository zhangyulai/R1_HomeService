import numpy as np
from tasks.plant import init, need
from environments.scene import model, PICK, handle
from controllers.arm_ik import Arm


def stand(m, r=None):
    if r is None:
        r = init(m, PICK)
    r.phase = "STAND"
    r.wait(5)
    need(r.stable(), "unsteady stance")
    widths = {}
    for name in ["left", "right"]:
        other = "left" if name == "right" else "right"
        fixed = r.grip.get_gripper_width(other)
        row = []
        for width in [0.084, 0.004, 0.038]:
            r.ramp(name, width)
            r.wait(0.22)
            row.append(r.grip.get_gripper_width(name))
            need(
                abs(row[-1] - width) < 0.002
                and abs(r.grip.get_gripper_width(other) - fixed) < 0.002,
                "gripper independence",
            )
        widths[name] = row
    errs = []
    for a, goal in [(r.left, handle(0)), (r.arm, r.canpos.copy())]:
        base = a.inspect(PICK, x=-0.043)
        offset = 0.08 if a.side == "left" else 0.19
        pre = a.solve(base, goal, offset)
        ready = a.solve(base, [2.205, 0.26 if a.side == "left" else -0.26, 0.80])
        r.at(ready, 1.15)
        r.at(pre, 1.35)
        r.wait(0.25)
        err = float(
            np.linalg.norm(
                r.d.site_xpos[a.site] - goal + offset * r.d.site_xmat[a.site].reshape(3, 3)[:, 0]
            )
        )
        errs.append(err)
        need(err < 0.012, "IK tracking error " + str(err))
        r.at(ready, 1.0)
        r.at(a.stand(PICK, x=-0.066), 1.3)
    r.wait(0.75)
    need(r.stable(), "stand after arms")
    return r, dict(
        passed=True,
        stable_s=5,
        gripper_widths=widths,
        arm_errors=errs,
        root_z_min=r.min_height,
        max_joint_limit_violation=r.max_qerror,
    )


if __name__ == "__main__":
    import json

    r, s = stand(model())
    print(s)
    open("outputs/logs/stage2.json", "w").write(json.dumps(s, indent=2))
