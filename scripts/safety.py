"""Paths are resolved in this service workspace only."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if Path.cwd().resolve() != ROOT or not (ROOT / "run.py").is_file():
    raise RuntimeError("Run inside the R1_HomeService workspace")


def inside(p):
    p = ROOT / p
    if ".." in p.parts or not p.is_relative_to(ROOT) or not p.resolve().is_relative_to(ROOT):
        raise ValueError(p)
    cur = ROOT
    for part in p.relative_to(ROOT).parts:
        cur = cur / part
        if cur.is_symlink() or cur.is_file() and cur.stat().st_nlink != 1:
            raise ValueError(cur)
    return p
