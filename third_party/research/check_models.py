"""Read-only, offline comparison of the project and four upstream R1 definitions.

Run after sourcing env.sh from the project root. No ROS or deployment code is used.
The gap test changes only the slider qpos in dedicated, isolated test data.
"""

from hashlib import sha1, sha256
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
import yaml

from audit_sources import FILES, REPOS, root

project = root.parents[1]
robots = project / "assets/robots"
meshes = robots / "r1/meshes"
rl = "unitree_rl_mjlab"
ros = "unitree_ros"
um = "unitree_mujoco"


def require(check, name):
    if not check:
        raise ValueError(name)


def blob(data):
    return sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def verify_sources():
    sources = {}
    for name in FILES:
        rows = (root / (name + ".tree")).read_text().splitlines()
        sources[name] = {k.split("\t")[1]: k.split()[2] for k in rows}
        for f in FILES[name]:
            require(blob((root / name / f).read_bytes()) == sources[name][f], f)
    for f, digest in json.loads((robots / "source_hashes.json").read_text()).items():
        require(sha256((project / f).read_bytes()).hexdigest() == digest, f)
    for ref, local in (
        ("robots/r1_description/R1.urdf", "R1.urdf"),
        ("robots/dexterous_hand_description/dex1_1/dex1_1.urdf", "dex1_1.urdf"),
    ):
        require(
            (root / ros / ref).read_bytes() == (root.parent / ros / local).read_bytes(), ref
        )
    return sources


def upstream_model(name, xml, hashes, blob_map):
    path = root / name / xml
    # De-duplicate across projects by hash, not by filename. MuJoCo loads these in memory.
    assets = {}
    doc = ET.parse(path)
    folder = Path(xml).parent / doc.find("compiler").get("meshdir")
    for mesh in doc.findall("asset/mesh"):
        key = mesh.get("file")
        data = hashes[blob_map[name][str(folder / key)]].read_bytes()
        assets[key] = data
    return mj.MjModel.from_xml_string(path.read_text(), assets=assets)


def schema(model):
    return {
        "nq": model.nq,
        "nv": model.nv,
        "nu": model.nu,
        "mass_kg": round(mj.mj_getTotalmass(model), 7),
        "actuator_joints": [model.joint(int(j)).name for j in model.actuator_trnid[:, 0]],
        "hinge_count": int(np.sum(model.jnt_type == mj.mjtJoint.mjJNT_HINGE)),
        "slider_count": int(np.sum(model.jnt_type == mj.mjtJoint.mjJNT_SLIDE)),
    }


def gripper(m, side):
    # Static kinematic unit test, no floor, can, door, or stepping.
    d = mj.MjData(m)
    wrist = m.body(side + "_wrist_roll_link").id
    base = m.body(side + "_Dex1_base_link").id
    tip = m.site(side + "_gripper_tcp").id
    pads = [m.geom(f"{side}_pad_{i}").id for i in (1, 2)]
    fingers = [m.joint(f"{side}_finger_{i}").id for i in (1, 2)]
    require(m.body_parentid[base] == wrist, side)
    require(np.allclose(m.jnt_range[fingers], [0, 0.0425]), side + " travel")
    gaps = []
    for width in (0, 0.066, 0.085):
        d.qpos[m.jnt_qposadr[fingers]] = width / 2
        mj.mj_forward(m, d)
        r = d.xmat[wrist].reshape(3, 3)
        y = (d.geom_xpos[pads] - d.xpos[wrist]) @ r[:, 1]
        gap = y[1] - y[0] - m.geom_size[pads, 1].sum()
        require(abs(gap - width) < 1e-8, side + " gap")
        gaps.append(round(float(gap), 8))
    tcp = r.T @ (d.site_xpos[tip] - d.xpos[wrist])
    require(np.allclose(tcp, [0.181, 0, 0]), side + " TCP")
    return {
        "wrist_tcp_m": np.round(tcp, 8).tolist(),
        "pad_gaps_m": gaps,
        "mass_kg": round(float(m.body_subtreemass[base]), 8),
        "pad_dimensions_m": (2 * m.geom_size[pads[0]]).tolist(),
        "slider_qpos_indices": m.jnt_qposadr[fingers].tolist(),
    }


def check():
    blob_map = verify_sources()
    hashes = {
        blob(p.read_bytes()): p
        for subdir in [meshes, root / um / "unitree_robots/r1/meshes"]
        for p in subdir.iterdir()
        if p.is_file()
    }
    ros_model = ET.parse(root.parent / ros / "R1.urdf")
    joints = {j.get("name"): j for j in ros_model.findall("joint") if j.get("type") != "fixed"}
    require(len(joints) == 26, "R1 URDF")
    official = upstream_model(um, "unitree_robots/r1/R1_C++.xml", hashes, blob_map)
    velocity = upstream_model(rl, "src/assets/robots/unitree_r1/xmls/r1.xml", hashes, blob_map)
    sonic = ET.parse(root.parent / "sonic/r1.xml")
    sonic.find("compiler").set("meshdir", str(meshes))
    sonic_model = mj.MjModel.from_xml_string(ET.tostring(sonic.getroot(), encoding="unicode"))
    bare = mj.MjModel.from_xml_path(str(robots / "r1/bare.xml"))
    model = mj.MjModel.from_xml_path(str(robots / "r1/r1.xml"))
    variants = {
        "unitree_mujoco": schema(official),
        "unitree_rl_mjlab_xml": schema(velocity),
        "sonic": schema(sonic_model),
        "bare": schema(bare),
        "service": schema(model),
    }
    extra = [n for n in variants[um]["actuator_joints"] if n not in joints]
    require(len(extra) == 5 and official.nu == 29, "simulation mapping")
    for name in extra:
        i = official.jnt_bodyid[official.joint(name).id]
        require(official.body_parentid[i] == 0 and official.body_geomnum[i] == 0, name)
        require(np.allclose(official.body_pos[i], [0, 0, 20]), name)
    require(variants["service"]["actuator_joints"][:26] == list(joints), "R1 order")
    require(variants["bare"]["actuator_joints"] == list(joints), "bare order")
    require(variants["sonic"]["actuator_joints"] == list(joints), "SONIC order")
    require((model.nq, model.nv, model.nu) == (37, 36, 30), "simulation dimensions")
    require(model.jnt_type[0] == mj.mjtJoint.mjJNT_FREE and not model.neq, "base")
    cfg = yaml.safe_load((project / "configs/robot.yaml").read_text())["joints"]
    for i, (name, j) in enumerate(joints.items()):
        k = model.joint(name).id
        lim = j.find("limit")
        require(model.actuator_trnid[i, 0] == k and model.actuator_ctrllimited[i], name)
        require(
            np.allclose(model.jnt_range[k], [float(lim.get(f)) for f in ("lower", "upper")]),
            name,
        )
        require(
            np.allclose(
                model.actuator_ctrlrange[i], float(lim.get("effort")) * np.array([-1, 1])
            ),
            name,
        )
        require(cfg[name]["ctrl"] == i and cfg[name]["qpos"] == model.jnt_qposadr[k], name)
        require(cfg[name]["velocity_rad_s"] == float(lim.get("velocity")), name)
    d = mj.MjData(model)
    mj.mj_forward(model, d)
    require(d.ncon == 0, "initial inter-link contact")
    require(model.nexclude == 0, "body exclusions")
    deploy = yaml.safe_load(
        (
            root / rl / "deploy/robots/r1/config/policy/velocity/v0/params/deploy.yaml"
        ).read_text()
    )
    mapping = deploy["joint_ids_map"]
    require(len(mapping) == 24 and len(set(mapping)) == 24, "velocity map")
    require(
        [variants[um]["actuator_joints"][i] for i in mapping] == list(joints)[:24],
        "velocity names",
    )
    require(variants["unitree_rl_mjlab_xml"]["hinge_count"] == 24, "velocity joints")
    obs = sum(len(v["scale"]) * v["history_length"] for v in deploy["observations"].values())
    act = len(deploy["actions"]["JointPositionAction"]["scale"])
    require((obs, act) == (83, 24), "velocity tensor shape")
    return {
        "upstream": {
            repo: (root / (repo.split("/")[-1] + ".ref")).read_text().splitlines()[1].split()[0]
            for repo in REPOS
        },
        "upstream_files_checked": sum(map(len, FILES.values())),
        "variants": variants,
        "official_mjcf_placeholder_joints": extra,
        "official_velocity": {
            "actions": act,
            "observations": obs,
            "period_s": deploy["step_dt"],
            "indices_in_unitree_mujoco": mapping,
            "weight_files": [
                k
                for k in blob_map[rl]
                if Path(k).suffix.lower() in {".pt", ".pth", ".onnx", ".jit"}
            ],
        },
        "project": {
            "grippers": {s: gripper(model, s) for s in ["left", "right"]},
            "r1_xml_sha256": sha256((robots / "r1/r1.xml").read_bytes()).hexdigest(),
            "initial_contacts_no_floor": d.ncon,
            "mujoco": mj.__version__,
        },
    }


if __name__ == "__main__":
    result = check()
    print(json.dumps(result, indent=2))
