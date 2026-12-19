"""Compare two local learner checkpoints, ignoring elapsed seconds."""

import argparse
import re
from hashlib import sha256
import json

import torch

from training.policy import safe, save_json


def compare(a, b):
    if isinstance(a, torch.Tensor):
        assert a.dtype == b.dtype and torch.equal(a, b), "Resumed tensor differs"
        return 1
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        return sum(compare(a[k], b[k]) for k in a if k != "seconds")
    if isinstance(a, (tuple, list)):
        return sum(compare(x, y) for x, y in zip(a, b, strict=True))
    assert a == b, (a, b)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("resumed")
    parser.add_argument("continuous")
    args = parser.parse_args()
    runs = [args.resumed, args.continuous]
    if len(set(runs)) != 2 or any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,47}", r) for r in runs):
        parser.error("Expected two distinct run names")
    paths = [safe(f"policies/ppo_{r}/latest.pt") for r in runs]
    a, b = [torch.load(p, weights_only=True, map_location="cpu") for p in paths]
    n = compare(a, b)
    result = dict(
        iterations=a["iteration"],
        identical_tensors=n,
        checkpoint_sha256={r: sha256(p.read_bytes()).hexdigest() for r, p in zip(runs, paths)},
    )
    print(json.dumps(result, indent=2))
    save_json(f"outputs/logs/ppo_{args.resumed}/restart_test.json", result)
