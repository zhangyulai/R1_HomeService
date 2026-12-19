"""Count visible body pixels at the delivery video's presentation timestamps."""

from collections import defaultdict
import json

import mujoco as mj
import numpy as np

from scripts.film import Replay, shot
from scripts.safety import inside

TRACE = "outputs/traces/R1_HomeService.npz"


def visibility():
    replay = Replay(inside(TRACE))
    m = replay.m
    width, height = 320, 180
    groups = {
        "left_foot": [m.body("left_ankle_roll_link").id],
        "right_foot": [m.body("right_ankle_roll_link").id],
        "left_hand": [m.body("left_Dex1_base_link").id],
        "right_hand": [m.body("right_Dex1_base_link").id],
        "head": [m.body("head_yaw_link").id],
        "can": [m.body("can").id],
        "left_fingers": [int(m.geom(f"left_pad_{i}").bodyid[0]) for i in (1, 2)],
        "right_fingers": [int(m.geom(f"right_pad_{i}").bodyid[0]) for i in (1, 2)],
    }
    frames = defaultdict(list)
    handle = m.geom("handle").id
    root = m.body("pelvis").id
    with mj.Renderer(m, height=height, width=width, max_geom=5000) as ren:
        ren.enable_segmentation_rendering()
        for i in range(len(replay.frames)):
            phase = replay.pose(i)
            ren.update_scene(replay.d, shot(replay, i, "auto"))
            mask = ren.render()
            geom = mask[:, :, 1] == int(mj.mjtObj.mjOBJ_GEOM)
            ids = mask[:, :, 0]
            body = np.zeros_like(ids)
            body[geom] = m.geom_bodyid[ids[geom]]
            count = np.bincount(body.ravel(), minlength=m.nbody)
            row = {name: int(count[links].sum()) for name, links in groups.items()}
            row["handle"] = int(np.count_nonzero(geom & (ids == handle)))
            y, x = np.where(m.body_rootid[body] == root)
            row["margin"] = (
                int(min(x.min(), width - 1 - x.max(), y.min(), height - 1 - y.max())) if x.size else -1
            )
            frames[phase].append(row)
    stats = {}
    for phase, samples in frames.items():
        mins = {name: min(s[name] for s in samples) for name in samples[0]}
        hidden = {name: sum(s[name] == 0 for s in samples) for name in samples[0] if name != "margin"}
        stats[phase] = dict(n=len(samples), minimum_pixels=mins, hidden_frames=hidden)
    return dict(trace=TRACE, resolution=[width, height], frames=len(replay.frames), phases=stats)


if __name__ == "__main__":
    print(json.dumps(visibility(), indent=2))
