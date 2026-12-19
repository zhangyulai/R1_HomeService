import json
import numpy as np
import mujoco as mj
from PIL import Image
from controllers.arm_ik import Arm
from environments.scene import model, PICK
from scripts.safety import inside


def shapes(m):
    i = (m.geom_contype | m.geom_conaffinity) > 0
    return np.column_stack(
        [
            getattr(m, "geom_" + k)[i]
            for k in (
                "bodyid",
                "type",
                "contype",
                "conaffinity",
                "condim",
                "priority",
                "pos",
                "quat",
                "size",
                "friction",
                "solref",
                "solimp",
            )
        ]
    )


def stage1():
    a, b = (
        model(True, True, f, "assets/scenes/" + k + ".xml")
        for f, k in [(False, "train"), (True, "home")]
    )
    for k in (
        "body_mass",
        "body_inertia",
        "body_ipos",
        "jnt_range",
        "jnt_axis",
        "actuator_trnid",
        "actuator_ctrlrange",
        "dof_armature",
        "dof_damping",
        "qpos0",
    ):
        np.testing.assert_allclose(getattr(a, k), getattr(b, k), atol=1e-10)
    np.testing.assert_allclose(shapes(a), shapes(b), atol=1e-9)
    checks = {}
    for m in [a, b]:
        assert m.nu == 30 and m.neq == 0
        names = [m.joint(j).name for j in m.actuator_trnid[:, 0]]
        assert len(set(names)) == 30 and len([s for s in names if "finger" in s]) == 4
        d = mj.MjData(m)
        d.qpos[:] = Arm(m).stand(PICK)
        mj.mj_forward(m, d)
        checks["train" if m is a else "home"] = dict(
            geoms=m.ngeom, mesh=m.nmesh, textures=m.ntex, nq=m.nq, nv=m.nv, contacts=d.ncon
        )
    print(checks, flush=True)
    cams = [m.camera(i).name for i in range(m.ncam)]
    with mj.Renderer(m, height=720, width=1280, max_geom=5000) as ren:
        for name in (
            "global",
            "room",
            "kitchen",
            "follow",
            "place",
            "inside",
            "right_wrist_camera",
            "head_camera",
            "door",
        ):
            ren.update_scene(d, camera=name)
            frame = ren.render()
            assert frame.std() > 6, name
            Image.fromarray(frame).save(inside("outputs/screenshots/" + name + ".png"))
    result = dict(
        stage=1,
        passed=True,
        actuators=names,
        cameras=cams,
        models=checks,
        common_solids=len(shapes(m)),
        mass_kg=float(m.body_subtreemass[1]),
        dt=m.opt.timestep,
    )
    inside("outputs/logs/stage1.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    stage1()
