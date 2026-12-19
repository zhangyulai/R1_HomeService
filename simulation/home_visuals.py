"""Native MJCF apartment. Materials and real furniture are packed in assets/.

Coordinates are in metres. Furniture is assembled from baked assets and
rounded parametric surfaces. No visual mesh participates in contacts.
"""

import json
import math
from xml.etree import ElementTree as E
from functools import lru_cache
import numpy as np
from simulation.house import local, fmt, rot


def rgba(hexcolor):
    return fmt([v / 255 for v in bytes.fromhex(hexcolor)] + [1])


@lru_cache(128)
def upholstered(dim, rad, tile):
    """Sample bevels densely and broad faces sparsely. All UV distances use metres."""
    H = np.array(dim) * 0.5
    r = min(rad, min(H) * 0.8)
    B = H - r
    v, n, uv, f = [], [], [], []
    for a in range(3):
        i, j = (a + 1) % 3, (a + 2) % 3
        grid = lambda d: np.array([-H[d], -B[d] - 0.56 * r, -B[d], B[d], B[d] + 0.56 * r, H[d]])
        us = grid(i)
        vs = grid(j)
        for sign in (-1, 1):
            start = len(v) // 3
            for row, y in enumerate(vs):
                for col, x in enumerate(us):
                    q = np.zeros(3)
                    q[a], q[i], q[j] = H[a] * sign, x, y
                    mid = np.clip(q, -B, B)
                    normal = q - mid
                    normal /= np.linalg.norm(normal)
                    n.extend(normal)
                    v.extend(mid + r * normal)
                    uv.extend(((x + H[i]) / tile, (y + H[j]) / tile))
                    if row < 5 and col < 5:
                        idx = start + row * 6 + col
                        for t in ((idx, idx + 1, idx + 7), (idx, idx + 7, idx + 6)):
                            f.extend(t[::sign])
    return dict(vertex=fmt(v), normal=fmt(n), texcoord=fmt(uv), face=fmt(f))


@lru_cache(1)
def drapery():
    """Gather a linen panel at the track and flare the hem."""
    v, n, uv, f = [], [], [], []
    cols = 96
    for j in range(10):
        h = j / 9
        span = 1.03 - 0.25 * h
        for i in range(cols + 1):
            u = i / cols - 0.5
            t = 2 * math.pi * (7 * u + 0.05 * h * math.sin(10 * u))
            a = 0.056 + 0.011 * math.cos(14 * u)
            slope = -a * math.sin(t) * 2 * math.pi * 7 / span
            hem = 0.020 * math.sin(6 * math.pi * u)
            v.extend((u * span, a * math.cos(t), 3.025 * h + hem * (1 - h)))
            n.extend((slope / math.hypot(1, slope), -1 / math.hypot(1, slope), 0))
            uv.extend((u * 2.0, h * 4.3))
            if i < cols and j < 9:
                k = j * (cols + 1) + i
                f.extend((k, k + 1, k + cols + 2, k, k + cols + 2, k + cols + 1))
    return dict(vertex=fmt(v), normal=fmt(n), texcoord=fmt(uv), face=fmt(f))


class Flat:
    def __init__(self, root, detail=True):
        self.root = root
        self.asset = root.find("asset")
        self.w = root.find("worldbody")
        self.data = json.loads(local("assets/furniture/library.json").read_text())
        self.used = set()
        self.materials = set()
        self.textures = set()
        self.shapes = {}
        if detail:
            self.sky()
        for k, color in {
            "trim": "eee9df",
            "stone": "e6e0d6",
            "steel": "a6a9a5",
            "inox": "c7cbc8",
            "brass": "ae8651",
            "metal": "373935",
            "black": "161918",
            "walnut": "6a4329",
            "maple": "ad7544",
            "amber": "ca712a",
            "red": "b93221",
            "almond": "e1d1ac",
            "olive": "747e43",
            "ink": "34464c",
            "ocean": "3b6b6f",
            "clay": "c8694e",
            "blush": "f0c29d",
            "lime": "91a64b",
            "cream": "fff8ef",
            "white": "f6f8f2",
            "leaf": "477b44",
            "leaf2": "264e34",
            "tv": "141e25",
            "slate": "455862",
            "whiteware": "f5f0d8",
            "berry": "6b4146",
            "linen": "dfcbb3",
            "coffee": "402411",
            "night": "223039",
            "sage": "637c72",
            "wheat": "eac580",
            "brown": "392723",
            "green": "1d4c42",
            "charcoal": "262a2a",
            "grid": "c8c3b7",
        }.items():
            if detail and k == "walnut":
                self.mat(k, "e6d7d0", "textures/h3_oak_dark.png", em=0.07)
                continue
            self.mat(k, color, spec=0.60 if k in ("steel", "inox", "brass", "tv") else 0.075)
        self.mat("led", "fff4cf", em=0.95)
        self.mat("sunlit", "fff1ca", em=0.70)
        self.mat("leather", "8e5033", spec=0.19)
        self.mat("ceiling", "fff9ef", em=0.23)
        for k, tex, col in [
            ("plaster", "h3_plaster", "fffbf4"),
            ("oak", "h3_oak_dark", "ffffff"),
            ("marble", "h3_marble", "faf7ee"),
            ("rug", "h3_rug", "ffffff"),
            ("cushion", "h3_linen", "ffefdd"),
            ("couch", "h3_linen", "f1dfc8"),
            ("flax", "h3_linen", "f8f1e8"),
            ("onyx", "h3_marble_blk", "ffffff"),
            ("limestone", "h3_travertine", "f0e7d7"),
            ("craie", "h3_linen", "e7d7ba"),
            ("teal", "h3_linen", "4d7f7c"),
            ("kashmir", "h3_linen", "bb513b"),
        ]:
            self.mat(
                k,
                col,
                "textures/" + tex + ".png" if detail else None,
                em=0.08 if k == "oak" else 0.03,
            )
        self.mat("woodfloor", "ffffff", "textures/oak_day.png", spec=0.06)
        self.mat("ink_tv", "121d25", spec=0.35)

    def sky(self):
        E.SubElement(
            self.asset,
            "texture",
            type="skybox",
            **{
                "file" + s: str(local("assets/textures/sky_file" + s + ".png"))
                for s in ["left", "right", "up", "down", "back", "front"]
            },
        )
        for k in ["glass", "limestone"]:
            name = "home_city_" + k
            E.SubElement(
                self.asset,
                "texture",
                name=name,
                type="cube",
                file=str(local(f"assets/textures/facade_{k}.png")),
                gridsize="3 4",
                gridlayout=".U..LFRB.D..",
            )
            E.SubElement(
                self.asset,
                "material",
                name=name,
                texture=name,
                rgba="0.8 0.89 1 1",
                specular=".05",
                emission=".76",
            )

    def mat(self, key, color, file=None, spec=0.06, em=0.01):
        if key in self.materials:
            return
        self.materials.add(key)
        kw = {}
        if file:
            n = "home_tex_" + file.split("/")[-1].split(".")[0]
            if n not in self.textures:
                E.SubElement(
                    self.asset, "texture", type="2d", name=n, file=str(local("assets/" + file))
                )
                self.textures.add(n)
            kw["texture"] = n
        E.SubElement(
            self.asset,
            "material",
            name="home_" + key,
            rgba=rgba(color),
            specular=str(spec),
            shininess=".35",
            emission=str(em),
            **kw,
        )

    def g(self, kind, p, mat, d=None, group=2, **kw):
        if d is not None:
            kw["size"] = fmt(d)
        if p is not None:
            kw["pos"] = fmt(p)
        return E.SubElement(
            self.w,
            "geom",
            type=kind,
            material="home_" + mat,
            contype="0",
            conaffinity="0",
            group=str(group),
            **kw,
        )

    def box(self, p, d, mat, yaw=0, r=0.0, tile=1.0, group=2):
        if r:
            key = (tuple(d), r, tile)
            if key not in self.shapes:
                tag = "home_round_" + str(len(self.shapes))
                E.SubElement(self.asset, "mesh", name=tag, **upholstered(*key))
                self.shapes[key] = tag
            return self.g("mesh", p, mat, mesh=self.shapes[key], group=group, quat=rot(yaw))
        return self.g("box", p, mat, np.array(d) * 0.5, group=group, quat=rot(yaw))

    def cyl(self, p, r, h, mat):
        return self.g("cylinder", p, mat, (r, h * 0.5))

    def ell(self, p, r, mat):
        return self.g("ellipsoid", p, mat, r)

    def rod(self, p, q, r, mat):
        return self.g("cylinder", None, mat, (r,), fromto=fmt((*p, *q)))

    def obj(self, k, x, y, z=0, angle=0, s=1):
        """Place a calibrated NERV assembly on its supporting surface, not on its mesh COM."""
        item = self.data[k]
        theta = math.radians(angle)
        dx, dy, dz = np.array(item["center"]) * s
        p = (
            x - dx * math.cos(theta) + dy * math.sin(theta),
            y - dy * math.cos(theta) - dx * math.sin(theta),
            z + 0.5 * s * item["size"][2] - dz,
        )
        for part in item["parts"]:
            name = part["mesh"].split(".")[0]
            tag = f"home_{name}_{int(s*1000)}"
            if tag not in self.used:
                self.used.add(tag)
                E.SubElement(
                    self.asset,
                    "mesh",
                    name=tag,
                    file=str(local("assets/furniture/" + part["mesh"])),
                    scale=fmt([s] * 3),
                    inertia="shell",
                )
            mat = "piece_" + name
            if k == "dining_chair":
                mat = "leather"
            elif k == "rc_sink":
                mat = "steel"
            elif k == "rc_fridge" and name not in ["rc_fridge_1", "rc_fridge_4"]:
                mat = "inox"
            elif "texture" in part:
                self.mat(
                    mat,
                    "ffffff",
                    "furniture/" + part["texture"],
                    spec=0.23 if k.startswith("rc_") else 0.05,
                    em=0.08,
                )
            else:
                mat = "cream"
            self.g("mesh", p, mat, mesh=tag, quat=rot(angle))

    def lighting(self):
        vis = self.root.find("visual")
        if vis is None:
            vis = E.SubElement(self.root, "visual")
        for k, attrs in (
            ("global", dict(offwidth="1920", offheight="1080", fovy="49")),
            ("quality", dict(offsamples="4", shadowsize="2048", numslices="18", numstacks="10")),
            (
                "map",
                dict(
                    znear=".0014",
                    zfar="35",
                    fogstart="1.2",
                    fogend="6",
                    shadowclip=".77",
                    shadowscale="1.15",
                ),
            ),
            (
                "headlight",
                dict(ambient=".491 .489 .488", diffuse=".27 .26 .244", specular=".14 .14 .14"),
            ),
            ("rgba", dict(fog=".67 .79 .90 1")),
        ):
            node = vis.find(k)
            if node is None:
                node = E.SubElement(vis, k)
            node.attrib.update(attrs)
        stat = self.root.find("statistic")
        if stat is None:
            stat = E.SubElement(self.root, "statistic")
        stat.attrib.update(center="0 0 1.4", extent="7.8", meansize=".08")
        E.SubElement(
            self.w,
            "light",
            name="home_sun",
            type="directional",
            pos="2.45 5.18 5",
            dir="-.4 -.85 -.82",
            castshadow="true",
            diffuse=".446 .41 .36",
            specular=".24 .23 .19",
        )
        E.SubElement(
            self.w,
            "light",
            name="home_soft",
            type="directional",
            pos="-2 1 3",
            dir=".25 .33 -.88",
            castshadow="false",
            diffuse=".29 .302 .34",
            specular=".07 .08 .09",
        )
        for i, (x, y) in enumerate([(-2.50, -0.32), (2.05, -0.12), (-0.1, 2.08), (3.0, 1.8)]):
            E.SubElement(
                self.w,
                "light",
                name=f"home_spot{i}",
                pos=fmt((x, y, 2.67)),
                dir="0 0 -1",
                cutoff="68",
                exponent="9",
                attenuation=".9 .04 .19",
                castshadow="false",
                diffuse=".39 .296 .185",
                specular=".05 .04 .035",
            )

    def fruit(self, x, y, z):
        self.obj("bowl", x, y, z)
        for a, b, h, col in (
            (0.04, 0.07, 0.069, "lime"),
            (-0.049, 0.042, 0.068, "red"),
            (-0.08, -0.035, 0.069, "amber"),
            (0, -0.055, 0.065, "lime"),
            (0.074, -0.027, 0.067, "red"),
            (0.022, 0.006, 0.136, "amber"),
        ):
            self.ell((x + a, y + b, z + h), (0.043, 0.043, 0.04), col)
            if col != "amber":
                self.rod(
                    (x + a, y + b, z + h + 0.03),
                    (x + a + 0.01, y + b, z + h + 0.054),
                    0.0022,
                    "coffee",
                )

    def art(self, x, y, z, width, height, facing, landscape=False):
        # Abstract triptychs and screen prints built in their wall's local plane.
        def pos(u, v, d):
            if facing == "W":
                return (x - d, y + u, z + v)
            if facing == "E":
                return (x + d, y - u, z + v)
            return (x + u, y + d, z + v)

        def dim(w, h, d):
            return (d, w, h) if facing != "N" else (w, d, h)

        self.box(pos(0, 0, 0.014), dim(width, height, 0.028), "brown")
        self.box(pos(0, 0, 0.031), dim(0.946 * width, 0.954 * height, 0.012), "cream")
        self.box(pos(0, 0, 0.04), dim(0.82 * width, 0.842 * height, 0.008), "almond")
        if landscape:
            self.ell(
                pos(0.097 * width, 0.11 * height, 0.047),
                dim(0.191 * width, 0.191 * width, 0.003),
                "clay",
            )
            self.ell(
                pos(-0.172 * width, -0.085 * height, 0.054),
                dim(0.222 * width, 0.178 * width, 0.003),
                "ocean",
            )
            self.ell(
                pos(0.176 * width, -0.125 * height, 0.061),
                dim(0.206 * width, 0.096 * width, 0.003),
                "ink",
            )
            self.box(
                pos(0, -0.265 * height, 0.066), dim(0.812 * width, 0.295 * height, 0.006), "green"
            )
            for k in range(5):
                self.box(
                    pos(0, (-0.14 - k * 0.045) * height, 0.073),
                    dim((0.65 - 0.044 * k) * width, 0.006 * height, 0.004),
                    "wheat",
                )
            return
        self.box(
            pos(-0.152 * width, -0.153 * height, 0.046),
            dim(0.40 * width, 0.53 * height, 0.006),
            "clay",
        )
        self.ell(
            pos(-0.152 * width, 0.110 * height, 0.048),
            dim(0.207 * width, 0.207 * width, 0.003),
            "clay",
        )
        self.ell(
            pos(0.203 * width, 0.258 * height, 0.052),
            dim(0.106 * width, 0.106 * width, 0.003),
            "ocean",
        )
        self.box(
            pos(0.16 * width, -0.203 * height, 0.053),
            dim(0.48 * width, 0.43 * height, 0.004),
            "ink",
        )
        for k in range(6):
            self.box(
                pos(0.06 * width, (-0.16 + k * 0.036) * height, 0.063),
                dim(0.65 * width, 0.006 * height, 0.004),
                "cream",
            )
