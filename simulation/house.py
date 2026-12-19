"""File and rotation helpers shared by the MJCF scene builders."""

from pathlib import Path
import math

ROOT = Path(__file__).resolve().parents[1]


def local(path):
    value = Path(path)
    if (
        value.is_absolute()
        or ".." in value.parts
        or Path.cwd() != ROOT
        or value.resolve() != ROOT / value
        or not value.is_file()
    ):
        raise ValueError(path)
    return value


def fmt(x):
    return " ".join(f"{v:.9g}" for v in x)


def rot(degrees):
    a = math.radians(degrees) / 2
    return fmt((math.cos(a), 0.0, 0.0, math.sin(a)))
