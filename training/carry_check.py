"""Paired end-to-end regression of a candidate residual on the service carry route."""

import argparse
from hashlib import sha256
import json
import re

from environments.scene import model
from tasks.mission import Mission
from training.policy import safe, save_json

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--iteration", type=int, required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,47}", args.run) or args.iteration <= 0:
        parser.error("Use the local PPO run name and a positive iteration number")
    folder = safe(f"outputs/logs/ppo_{args.run}")
    name = f"leg_{args.iteration:04d}"
    policy = safe(f"policies/ppo_{args.run}/{name}.npz")
    digest = sha256(policy.read_bytes()).hexdigest()
    if digest != json.loads(safe(folder / (name + "_export.json")).read_text())["sha256"]:
        raise ValueError("Re-export the model first")
    result = {}
    for label, path in [("export", policy), ("deployed", safe("checkpoints/leg_policy.npz"))]:
        mission = Mission(model(fridge=False, low=False, detail=False), "carry", policy=path)
        row = mission.run()
        row["policy_sha256"] = sha256(path.read_bytes()).hexdigest()
        result[label] = row
        print(label, {k: row.get(k) for k in ("passed", "carried_m", "max_slip_m", "tilt")}, flush=True)
    save_json(folder / (name + "_carry.json"), result)
    if not all(r["passed"] for r in result.values()):
        raise SystemExit(1)
