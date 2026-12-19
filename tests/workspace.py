"""Static checks at service poses in disposable MuJoCo states. No robot actuation."""

import json
import numpy as np
import mujoco as mj

from controllers.arm_ik import Arm
from controllers.locomotion import H
from environments.scene import ANGLE, DEST, PICK, handle, model
from tasks.mission import world


def reachability():
    m = model()
    left, right = Arm(m, "left"), Arm(m, "right")
    d = mj.MjData(m)
    results = {}

    def measure(label, arm, ref, xyz, seed=None):
        try:
            q = arm.solve(ref, xyz, seed=seed)
        except ValueError as exc:
            results[label] = dict(solved=False, target_m=list(xyz), reason=str(exc))
            return None
        d.qpos[:] = q
        mj.mj_forward(m, d)
        angles = q[arm.axes]
        error = float(np.linalg.norm(d.site_xpos[arm.site] - xyz))
        margin = float(min(np.min(angles - arm.lo), np.min(arm.hi - angles)))
        results[label] = dict(
            solved=True, target_m=list(xyz), error_m=error, arm_joint_margin_rad=margin
        )
        if error > 0.0008 or margin < 0.01799:
            raise ValueError(label)
        return q

    q = left.stand(PICK)
    initial_can = m.qpos0[m.joint("can_free").qposadr[0] :][:3]
    seed = None
    for k, angle in enumerate(np.linspace(0, ANGLE, 30)):
        q = measure(f"handle_{k:02d}", left, q, handle(angle), seed)
        if q is None:
            raise ValueError("handle path")
        seed = q[left.axes]
    if measure("shelf_with_left_hand_on_handle", right, q, initial_can) is None:
        raise ValueError("shelf")
    goal = world(DEST, [0.302, -0.2, 0.5575])
    measure("low_table_from_standing", right, right.stand(DEST, height=H), goal)
    low = right.stand(DEST, x=-0.111, height=0.489)
    if measure("low_table_bent_knees", right, low, goal) is None:
        raise ValueError("squat")
    return dict(
        description="5D kinematics only. Door sweep sampled at 30 angles in [0, 1.45] rad.",
        solved=sum(x["solved"] for x in results.values()),
        poses=results,
    )


if __name__ == "__main__":
    print(json.dumps(reachability(), indent=2))
