"""Service apartment. The two detail levels share every contact object."""

from pathlib import Path
import os
from xml.etree import ElementTree as E
import numpy as np
import mujoco as mj
from scripts.safety import inside, ROOT
from simulation.cola import add_can

PICK = np.array([2.0, 0.0, 0.0])
DEST = np.array([-2.0, 0.0, np.pi])
START = np.array([-2.0, 0.0, 0.0])
HINGE = np.array([2.367, 0.0, 0.811])
KNOB = np.array([-0.079, 0.296, 0.149])
ANGLE = 1.45
SHELF = 0.85
RADIUS = 0.027


def handle(t):
    c, s = np.cos(t), np.sin(t)
    return HINGE + np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]]) @ KNOB


def fmt(a):
    return " ".join("%.10g" % v for v in a)


def cam(w, name, eye, look, fovy):
    z = np.subtract(eye, look)
    z = z / np.linalg.norm(z)
    x = np.cross([0, 0, 1], z)
    x = x / np.linalg.norm(x)
    E.SubElement(
        w, "camera", name=name, pos=fmt(eye), xyaxes=fmt([*x, *np.cross(z, x)]), fovy=str(fovy)
    )


def build(fridge=True, low=True, detail=False):
    src = inside("assets/robots/r1/r1.xml")
    root = E.parse(src).getroot()
    root.set("model", "R1 Home Service")
    base = src.parent / root.find("compiler").attrib.pop("meshdir")
    for a in root.findall("asset/mesh"):
        a.set("file", str(inside((base / a.get("file")).resolve())))
    root.find("option").set("impratio", "30")
    w = root.find("worldbody")
    E.SubElement(
        w,
        "geom",
        name="floor",
        type="plane",
        size="4 3 .1",
        friction="1 .006 .0001",
        solref=".006 1",
        solimp=".97 .999 .001",
    )
    from simulation.interior import add

    add(root, detail=detail)
    asset = root.find("asset")
    for n, c, s in [
        ("graphite", "0.077 0.10 0.12 1", 0.5),
        ("silver", ".49 .57 .62 1", 0.73),
        ("ice", ".84 .93 .96 1", 0.1),
        ("slate", ".16 .22 .25 1", 0.38),
        ("trim", ".85 .57 .24 1", 0.7),
        ("display", ".11 .86 .97 1", 0.05),
    ]:
        E.SubElement(
            asset,
            "material",
            name="svc_" + n,
            rgba=c,
            specular=str(s),
            shininess=".54",
            emission=".55" if n == "display" else "0",
        )

    def box(name, p, size, mat="ice", parent=w, solid=True, kind="box", **kw):
        if not solid and not detail:
            return
        style = dict(material=("" if mat.startswith("home_") else "svc_") + mat)
        if not solid:
            style.update(contype="0", conaffinity="0", density="0", group="2")
        if name:
            style.update(name=name)
        E.SubElement(parent, "geom", type=kind, pos=fmt(p), size=fmt(size), **style, **kw)

    def table(k, x, y, h, dx, dy):
        box(
            k,
            (x, y, h - 0.022),
            (dx, dy, 0.022),
            "home_walnut",
            friction=".83 .006 .0002",
            solref=".006 1",
            solimp=".95 .995 .0006",
        )
        for a in [-1, 1]:
            for b in [-1, 1]:
                bx, by = x + a * (dx - 0.065), y + b * (dy - 0.065)
                box(None, (bx, by, (h - 0.044) / 2), (0.028, 0.028, (h - 0.044) / 2), "graphite")
                box(None, (bx, by, 0.039), (0.029, 0.029, 0.027), "trim", solid=False)
        box(None, (x, y, h - 0.055), (dx - 0.028, dy - 0.028, 0.012), "trim", solid=False)
        if k == "table_B":
            box("table_rack", (x, y, 0.13), (dx - 0.07, dy - 0.075, 0.012), "home_oak")
            for j in range(3):
                box(
                    None,
                    (x + 0.04, y + 0.28, 0.156 + j * 0.027),
                    (0.115, 0.09, 0.013),
                    ["ice", "slate", "trim"][j],
                    solid=False,
                    euler=fmt([0, 0, j * 0.1]),
                )

    table("table_B", -2.58, 0.15, 0.50 if low else 0.74, 0.36, 0.62)
    if fridge:
        # A drop-front drinks hatch, separate insulated freezer and crisper.
        box(
            "table_A",
            (2.65, 0.06, SHELF - 0.011),
            (0.258, 0.372, 0.011),
            "ice",
            friction=".83 .006 .0002",
            solref=".006 1",
            solimp=".95 .995 .0006",
        )
        box("fridge_back", (2.918, 0.06, 0.75), (0.022, 0.409, 0.75), "ice")
        for i, y in enumerate([-0.331, 0.451]):
            box("fridge_side_" + str(i), (2.648, y, 0.75), (0.25, 0.018, 0.75), "silver")
        box("freezer", (2.648, 0.06, 0.41), (0.249, 0.37, 0.407), "slate")
        box("upper", (2.648, 0.06, 1.275), (0.249, 0.37, 0.225), "slate")
        for z, h in [(0.219, 0.157), (0.603, 0.22), (1.274, 0.226)]:
            box(None, (2.381, 0.06, z), (0.017, 0.395, h), "silver", solid=False)
            box(None, (2.361, 0.06, z + h - 0.033), (0.005, 0.368, 0.01), "graphite", solid=False)
        box(None, (2.361, 0.245, 1.323), (0.006, 0.10, 0.055), "graphite", solid=False)
        for i in range(5):
            box(
                None,
                (2.354, 0.29 - i * 0.024, 1.328),
                (0.002, 0.007, 0.005 + i * 0.003),
                "display",
                solid=False,
            )
        for y in [-0.21, -0.075, 0.06, 0.195, 0.33]:
            box(
                None,
                (2.786, y, SHELF + 0.07),
                (0.035, 0.07),
                "trim" if y < 0 else "slate",
                kind="cylinder",
                solid=False,
            )
            box(
                None,
                (2.786, y, SHELF + 0.152),
                (0.017, 0.016),
                "silver",
                kind="cylinder",
                solid=False,
            )
        door = E.SubElement(w, "body", name="drink_door", pos=fmt(HINGE))
        E.SubElement(
            door,
            "joint",
            name="fridge_hinge",
            type="hinge",
            axis="0 -1 0",
            range="0 1.51",
            limited="true",
            damping=".32",
            frictionloss=".085",
            stiffness=".73",
            springref="-.085",
            armature=".004",
        )
        E.SubElement(
            door, "inertial", pos="-.004 .06 .112", mass="1.02", diaginertia=".050 .005 .046"
        )
        box("fridge_door", (0, 0.06, 0.12), (0.013, 0.38, 0.111), "graphite", door)
        box(None, (-0.014, 0.06, 0.12), (0.002, 0.358, 0.088), "slate", door, False)
        box(None, (-0.016, 0.06, 0.028), (0.002, 0.355, 0.0025), "trim", door, False)
        box("handle_stem", (-0.041, KNOB[1], KNOB[2]), (0.028, 0.009, 0.009), "silver", door)
        box(
            "handle",
            KNOB,
            (RADIUS,),
            "trim",
            door,
            kind="sphere",
            priority="3",
            friction="1.42 .003 .0001",
            condim="3",
            solref=".004 1",
            solimp=".96 .995 .0005",
        )
        for y in [-0.28, 0.40]:
            box(
                None,
                (0, y, 0),
                (0.015, 0.032),
                "silver",
                door,
                False,
                "cylinder",
                euler="1.570796 0 0",
            )
        cam(w, "inside", (2.739, 0.019, 1.013), (2.353, -0.204, 0.883), 63)
    else:
        table("table_A", 2.66, 0, 0.74, 0.35, 0.6)
        cam(w, "inside", (2.94, 0.39, 1.06), (2.37, -0.19, 0.8), 60)
    can = add_can(root)
    can.set("pos", fmt((2.456 if fridge else 2.42, -0.2, (SHELF if fridge else 0.74) + 0.05755)))
    cam(w, "global", (0.2, -7.3, 5.85), (0, 0.27, 0.84), 45)
    cam(w, "kitchen", (0.94, -1.63, 1.42), (2.25, -0.07, 0.84), 41)
    cam(w, "place", (-3.07, -1.70, 1.05), (-2.15, 0.12, 0.58), 39)
    cam(w, "door", (1.59, 1.075, 1.43), (2.32, 0.16, 0.915), 38)
    cam(w, "room", (3.5, -3.9, 3.8), (-0.45, 0, 0.8), 56)
    E.SubElement(
        w,
        "camera",
        name="follow",
        mode="track",
        pos="-1.8 -2.3 1.18",
        xyaxes=".787 -.617 0 .21 .268 .94",
        fovy="41",
    )
    # Use a pelvis-tracking mount. The renderer also provides a heading-aware trailing view.
    c = w.find('camera[@name="follow"]')
    w.remove(c)
    w.find('body[@name="pelvis"]').append(c)
    for name in ["right_wrist_camera", "head_camera"]:
        assert w.find(f'.//camera[@name="{name}"]') is not None
    vis = root.find("visual")
    if vis is None:
        vis = E.SubElement(root, "visual")
    glob = vis.find("global")
    if glob is None:
        glob = E.SubElement(vis, "global")
    glob.set("offwidth", "1920")
    glob.set("offheight", "1080")
    if not detail:
        for parent in w.iter():
            for g in parent.findall("geom"):
                if g.get("contype") == g.get("conaffinity") == "0" and g.get("group") != "2":
                    parent.remove(g)
        used = {g.get("mesh") for g in w.iter("geom")}
        for e in list(asset):
            if e.tag == "mesh" and e.get("name") not in used:
                asset.remove(e)
    return root


def model(fridge=True, low=True, detail=False, export=None):
    root = build(fridge, low, detail)
    for e in root.findall("asset/*"):
        for k in [attr for attr in e.attrib if attr.startswith("file")]:
            src = inside(Path(e.get(k)).resolve())
            assert src.is_file(), src
            e.set(k, str(src) if export is None else os.path.relpath(src, inside(export).parent))
    if export:
        E.indent(root)
        E.ElementTree(root).write(inside(export), encoding="unicode")
        return mj.MjModel.from_xml_path(str(inside(export)))
    return mj.MjModel.from_xml_string(E.tostring(root, encoding="unicode"))
