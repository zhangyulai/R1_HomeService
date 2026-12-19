"""Open-plan 8 by 6 m apartment. Rendering detail never changes contact geometry.

NERV and RoboCasa meshes and the fitted-mesh helper come from the user's
R1_HomeManipulation assets. The galley, dining nook and lounge are arranged
around a clear central service route. The south elevation is cut away on film.
"""

from xml.etree import ElementTree as E
import math
import numpy as np

from simulation.house import fmt, local
from simulation.home_visuals import Flat, drapery

# Positions are metres. Proxies are deliberately a little conservative for planning.
# Each tuple gives label, centre XY, full width, full depth and height.
CHAIRS = [(x, y, 90 if x < 0 else -90) for x in (-1.267, 1.267) for y in (1.67, 2.30)]
FIXTURES = [
    ("west", -4.055, 0, 0.11, 6, 3.10),
    ("east", 4.055, 0, 0.11, 6, 3.10),
    ("north", 0, 3.055, 8, 0.11, 3.10),
    ("south", 0, -3.055, 8, 0.11, 3.10),
    ("sofa", -3.565, 0.05, 0.81, 2.36, 0.86),
    ("console", -2.75, 2.665, 2.02, 0.50, 0.59),
    ("palm", -3.54, 1.81, 0.49, 0.5, 1.56),
    ("lamp", -3.55, -1.57, 0.47, 0.47, 1.52),
    ("galley", 3.595, 0, 0.80, 5.9, 0.93),
    ("island", 2.432, 1.94, 0.828, 1.61, 0.92),
    ("plant", 1.89, -2.56, 0.57, 0.54, 1.30),
    ("dining", 0, 2.00, 1.953, 1.202, 0.76),
    ("bench", -0.52, -2.618, 2.3, 0.49, 0.52),
    ("lounge", -2.7, -2.15, 1.02, 1.04, 0.96),
    *[(f"chair_{i}", x, y, 0.58, 0.44, 0.965) for i, (x, y, _) in enumerate(CHAIRS)],
]
BOXES = [(cx, cy, w / 2, d / 2) for _, cx, cy, w, d, h in FIXTURES]


def add(root, detail=True):
    room = Flat(root, detail)
    room.lighting()
    for name, x, y, w, d, h in FIXTURES:
        E.SubElement(
            room.w,
            "geom",
            name="apt_" + name,
            type="box",
            pos=fmt((x, y, h / 2)),
            size=fmt((w / 2, d / 2, h / 2)),
            group="3",
            contype="1",
            conaffinity="1",
            rgba="0 0 0 0",
            friction=".78 .004 .0001",
            solref=".007 1",
        )
    floor = room.w.find("geom[@name='floor']")
    if floor is not None:
        floor.set("rgba", "0 0 0 0")
    E.SubElement(
        room.asset,
        "mesh",
        name="service_floor",
        file=str(local("assets/furniture/service_floor.obj")),
    )
    room.g("mesh", (0, 0, 0), "woodfloor", mesh="service_floor")
    if detail:
        shell(room)
        south_wall(room)
        lounge(room)
        dining(room)
        kitchen(room)
    return root


def shell(o):
    # Tall sliding window from the dining nook to the corner of the kitchen.
    for p, d in [
        ((-4.055, 0, 1.55), (0.11, 6, 3.1)),
        ((4.055, 0, 1.55), (0.11, 6, 3.1)),
        ((-2.90, 3.055, 1.55), (2.20, 0.11, 3.10)),
        ((3.47, 3.055, 1.55), (1.06, 0.11, 3.10)),
    ]:
        o.box(p, d, "plaster", r=0.003, tile=2.3)
        o.box((p[0], p[1], 0.045), (d[0] + 0.025, d[1] + 0.025, 0.09), "trim")
    for z, h, mat in (
        (0.095, 0.19, "stone"),
        (0.20, 0.03, "metal"),
        (2.98, 0.24, "stone"),
        (2.84, 0.04, "metal"),
    ):
        o.box((0.57, 2.993, z), (4.74, 0.136, h), mat)
    for x in np.linspace(-1.796, 2.936, 6):
        o.box((x, 2.995, 1.516), (0.049, 0.085, 2.63), "metal")
        o.box((x, 2.946, 1.516), (0.012, 0.023, 2.63), "steel")
    E.SubElement(o.asset, "mesh", name="apt_linen", inertia="shell", scale=".69 1 1", **drapery())
    for x in (-1.83, 2.971):
        o.g("mesh", (x, 2.84, 0.038), "flax", mesh="apt_linen")
    # City facades below the horizon and outside the physical envelope.
    for i in range(-4, 5):
        for j in range(4):
            o.box(
                (i * 9.92, 34 + 4.9 * math.cos(i * 17), -6.87 + 3.26 * math.sin(i * 9) - j * 8.24),
                (8.24, 8.24, 8.24),
                "city_glass" if i % 2 else "city_limestone",
            ).set("quat", ".70710678 .70710678 0 0")
    # Entry bench with low upholstered seat facing the service corridor.
    o.box((-0.52, -2.635, 0.206), (2.26, 0.425, 0.401), "oak", r=0.03)
    o.box((-0.52, -2.635, 0.445), (2.3, 0.48, 0.11), "teal", r=0.037)
    for x in (-1.29, -0.52, 0.25):
        o.box((x, -2.415, 0.236), (0.733, 0.022, 0.302), "walnut", r=0.011)
        o.box((x, -2.399, 0.318), (0.18, 0.024, 0.012), "brass")
    o.obj("plant_a", 1.89, -2.56, 0, 47, s=0.95)


def lounge(o):
    # Rug is a floor finish. Its visible top coincides with ground contact.
    o.box((-2.71, 0.07, 0.00034), (2.42, 3.34, 0.0006), "rug", r=0.0002, tile=1.28)
    for sign in (-1, 1):
        for t in (0.0, 0.042):
            o.box((-2.71 + sign * (1.149 - t), 0.07, 0.0009), (0.014, 3.24, 0.0004), "almond")
            o.box((-2.71, 0.07 + sign * (1.62 - t), 0.0009), (2.31, 0.015, 0.0004), "almond")
    x, y = -3.565, 0.05
    o.box((x, y, 0.106), (0.728, 2.26, 0.205), "walnut", r=0.03)
    o.box((x, y, 0.237), (0.804, 2.36, 0.184), "couch", r=0.045)
    o.box((x - 0.316, y, 0.526), (0.165, 2.32, 0.504), "couch", r=0.052)
    for sign in (-1, 1):
        o.box((x, y + 1.07 * sign, 0.439), (0.80, 0.213, 0.492), "cushion", r=0.066)
    for i in (-1, 0, 1):
        o.box((x + 0.092, y + 0.637 * i, 0.383), (0.625, 0.629, 0.184), "cushion", r=0.057)
        o.box((x - 0.165, y + 0.637 * i, 0.630), (0.18, 0.626, 0.455), "cushion", r=0.073)
    o.obj("pillows", x + 0.072, y - 0.49, 0.476, 90, s=0.73)
    o.obj("pillows", x + 0.072, y + 0.49, 0.476, -90, s=0.73)
    o.obj("armchair", -2.7, -2.15, 0.003, 153, s=0.911)
    o.art(-3.99, -0.252, 1.59, 0.88, 1.025, "E")
    o.art(-3.99, 0.815, 1.59, 0.88, 1.025, "E", landscape=True)
    o.obj("plant_b", -3.54, 1.81, 0.19, 24, s=0.734)
    o.cyl((-3.54, 1.81, 0.109), 0.179, 0.218, "cream")
    # Tall reading lamp, opal globe and brushed brass stem.
    x, y = -3.55, -1.57
    o.cyl((x, y, 0.024), 0.19, 0.048, "metal")
    o.cyl((x, y, 0.731), 0.014, 1.421, "brass")
    o.cyl((x, y, 1.36), 0.217, 0.319, "flax")
    o.cyl((x, y, 1.196), 0.211, 0.011, "sunlit")
    o.cyl((x, y, 1.524), 0.218, 0.013, "brass")
    x = -2.75
    for k in range(28):
        o.box((-3.697 + 0.07 * k, 2.967, 1.47), (0.035, 0.05, 2.94), "maple", r=0.004)
    o.obj("console", x, 2.665, 0, 0, s=0.81)
    o.box((x, 2.893, 1.263), (1.653, 0.048, 0.958), "black", r=0.012)
    o.box((x, 2.865, 1.263), (1.618, 0.012, 0.918), "ink_tv", r=0.005)
    o.box((x, 2.598, 0.583), (0.954, 0.103, 0.064), "metal", r=0.018)
    for s in (-1, 1):
        o.box((x + 0.816 * s, 2.645, 0.701), (0.15, 0.187, 0.294), "metal", r=0.012)
        for j in (-1, 1):
            o.rod(
                (x + 0.816 * s, 2.555, 0.701 + j * 0.069),
                (x + 0.816 * s, 2.535, 0.701 + j * 0.069),
                0.053,
                "black",
            )


def dining(o):
    o.box((0, 2, 0.732), (1.953, 1.202, 0.048), "oak", r=0.013)
    for i in (-1, 1):
        for j in (-1, 1):
            o.box((i * 0.783, 2 + 0.496 * j, 0.354), (0.083, 0.083, 0.708), "walnut", r=0.009)
    for a, b, angle in CHAIRS:
        o.obj("dining_chair", a, b, 0, angle, s=0.95)
        s = 1 if a > 0 else -1
        a = 0.73 * s
        o.box((a, b, 0.759), (0.325, 0.427, 0.005), "craie")
        o.cyl((a, b, 0.768), 0.116, 0.014, "whiteware")
        o.cyl((a, b, 0.779), 0.092, 0.010, "cream")
        o.cyl((a - 0.079 * s, b + 0.17 * s, 0.805), 0.036, 0.09, "ocean")
        o.cyl((a - 0.079 * s, b + 0.17 * s, 0.85), 0.031, 0.003, "coffee")
        o.box((a, b - 0.146, 0.767), (0.175, 0.014, 0.012), "steel")
    o.box((0, 2.55, 3.063), (0.055, 1.182, 0.073), "metal", r=0.007)
    o.obj("chandelier", 0, 2, 1.996, s=1.2)
    o.rod((0, 2, 2.90), (0, 2, 3.049), 0.006, "black")
    o.obj("vase_b", 0, 2, 0.755, s=1.14)
    for j in range(7):
        a = j * 2.4
        q = (0.14 * math.cos(a), 2 + 0.11 * math.sin(a), 1.24 + 0.075 * math.sin(4 * a))
        o.rod((0, 2, 1.03), q, 0.003, "olive")
        o.ell(q, (0.04, 0.04, 0.03), ("blush", "cream", "clay")[j % 3])


def kitchen(o):
    # RoboCasa 1:1 fixtures calibrated for a 0.92 m stone worktop.
    z = 0.92
    s, b = -1.494, 1.477
    o.obj("rc_stove", 3.60, s, 0, -90)
    o.obj("rc_hood", 3.841, s, 1.60, -90)
    o.obj("rc_sink", 3.588, b, z + 0.03 - 0.408494 * 0.5, -90)
    o.box((3.973, 0, 1.34), (0.05, 5.936, 0.84), "marble", r=0.005, tile=0.82)
    for lo, hi in ((-2.955, s - 0.387), (s + 0.387, 2.94)):
        mid = (lo + hi) / 2
        span = hi - lo
        o.box((3.625, mid, 0.437), (0.627, span, 0.864), "walnut")
        n = round(span / 0.54)
        for i in range(n):
            y = lo + (i + 0.5) * span / n
            o.box((3.298, y, 0.484), (0.039, span / n - 0.007, 0.781), "sage", r=0.008)
            o.box((3.270, y, 0.793), (0.025, 0.176, 0.013), "brass")
        cuts = [(lo, hi)] if hi < s else [(lo, b - 0.358), (b + 0.358, hi)]
        if hi > s:
            for side in (-1, 1):
                o.box((3.588 + side * 0.27, b, z - 0.018), (0.18, 0.716, 0.036), "marble", r=0.002)
        for l, r in cuts:
            o.box(
                (3.588, (l + r) * 0.5, z - 0.018),
                (0.72, r - l, 0.036),
                "marble",
                r=0.004,
                tile=0.80,
            )
    for lo, hi in ((-2.95, s - 0.5), (s + 0.5, 2.922)):
        n = max(1, round((hi - lo) / 0.54))
        for i in range(n):
            y = lo + (i + 0.5) * (hi - lo) / n
            o.box((3.79, y, 2.011), (0.38, (hi - lo) / n - 0.008, 0.98), "oak", r=0.004, tile=0.91)
            o.box((3.589, y, 1.614), (0.025, 0.028, 0.112), "brass")
        o.box((3.694, (lo + hi) * 0.5, 1.515), (0.034, hi - lo, 0.012), "sunlit")
    # Microwave at the open end of the galley.
    y = -2.526
    o.box((3.604, y, 1.102), (0.466, 0.584, 0.362), "inox", r=0.022)
    o.box((3.361, y + 0.056, 1.102), (0.029, 0.444, 0.315), "black", r=0.016)
    o.box((3.344, y + 0.056, 1.102), (0.011, 0.372, 0.215), "tv", r=0.006)
    o.box((3.347, y - 0.22, 1.204), (0.02, 0.109, 0.058), "metal", r=0.006)
    for v in (1.039, 1.116):
        o.rod((3.32, y - 0.22, v), (3.383, y - 0.22, v), 0.028, "black")
        o.rod((3.311, y - 0.22, v), (3.325, y - 0.22, v), 0.021, "inox")
    for j in range(3):
        o.cyl((3.642, 0.566 + j * 0.142, 1.031), 0.052, 0.222, "cream")
        o.cyl((3.642, 0.566 + j * 0.142, 1.15), 0.052, 0.016, "maple")
    # Accent end panels below the peninsula.
    x, y = 2.432, 1.94
    o.box((x, y, 0.451), (0.721, 1.49, 0.878), "walnut")
    o.box((x, y, 0.898), (0.828, 1.61, 0.044), "marble", r=0.006, tile=0.86)
    for i in range(20):
        o.box((x - 0.367, y - 0.673 + i * 0.071, 0.47), (0.036, 0.037, 0.793), "maple", r=0.004)
    o.box((x - 0.367, y, 0.045), (0.015, 1.45, 0.09), "metal")
    o.fruit(x, y - 0.437, 0.921)
    o.obj("vase_a", x - 0.156, y + 0.48, 0.921, s=0.75)
    o.obj("vase_c", x + 0.032, y + 0.39, 0.921, s=0.61)
    for j in range(4):
        o.cyl((3.497, 2.447, 0.926 + j * 0.014), 0.122, 0.014, "whiteware")
    o.cyl((3.603, 2.147, 0.976), 0.038, 0.111, "sage")
    o.cyl((3.603, 2.147, 1.031), 0.034, 0.006, "coffee")


def south_wall(o):
    # Single-sided veneer faces the interior. Backface culling opens the cutaway
    # from outside while the same floor-to-ceiling collision wall remains active.
    cache = {}

    def panel(x, z, width, height, inset, mat):
        if (width, height) not in cache:
            name = "apt_panel_" + str(len(cache))
            cache[(width, height)] = name
            a, b = width / 2, height / 2
            E.SubElement(
                o.asset,
                "mesh",
                name=name,
                inertia="shell",
                vertex=fmt((a, 0, -b, -a, 0, -b, -a, 0, b, a, 0, b, 0, 0.001, 0)),
                face="0 1 4 1 2 4 2 3 4 3 0 4",
                normal=fmt((0, 1, 0) * 5),
                texcoord=fmt((0, 0, a, 0, a, b, 0, b, a / 2, b / 2)),
            )
        o.g("mesh", (x, -3 + inset, z), mat, mesh=cache[(width, height)])

    panel(0, 1.55, 8, 3.10, 0, "plaster")
    panel(0, 0.05, 8, 0.10, 0.005, "trim")
    panel(2.56, 1.17, 1.13, 2.34, 0.009, "metal")
    panel(2.56, 1.136, 1.04, 2.272, 0.013, "oak")
    panel(2.92, 1.128, 0.046, 0.493, 0.019, "brass")
    panel(-0.52, 1.835, 2.12, 1.33, 0.009, "walnut")
    panel(-0.52, 1.835, 2.06, 1.27, 0.013, "cream")
    # Two colour fields and a sunset on rice paper.
    panel(-0.52, 1.972, 1.851, 0.78, 0.017, "almond")
    panel(-0.52, 1.456, 1.851, 0.27, 0.017, "teal")
    panel(-0.803, 1.593, 1.285, 0.267, 0.023, "ink")
    panel(-0.908, 2.061, 0.226, 0.226, 0.023, "clay")
    panel(-0.23, 1.528, 1.27, 0.022, 0.028, "brass")
