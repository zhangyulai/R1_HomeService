"""Short, body-frame velocity requests realized as feasible preview steps."""

import numpy as np
from controllers.locomotion import rot


def command_goal(pose, vx, vy, yaw_rate, seconds):
    """Integrate an SE(2) twist. This produces a reference, never a physics state."""
    u = np.array([vx, vy, yaw_rate], float)
    if not np.isfinite(u).all() or np.any(abs(u) > [0.30, 0.125, 0.45]) or not 0 < seconds <= 15:
        raise ValueError("Outside the conservative velocity envelope")
    turn = yaw_rate * seconds
    s = np.sinc(turn / np.pi)
    a = 0.5 * turn * np.sinc(0.5 * turn / np.pi) ** 2
    displacement = seconds * np.array([[s, -a], [a, s]]) @ u[:2]
    return np.asarray(pose) + np.r_[rot(pose[2]) @ displacement, turn]
