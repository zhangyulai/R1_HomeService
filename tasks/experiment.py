"""Run separate world/controller resets. Record all seeds including failures."""

import json, hashlib
from collections import Counter
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
from scripts.safety import inside
from environments.scene import model
from tasks.mission import Mission

PROTOCOL = json.loads(inside("configs/service_protocol.json").read_text())
MU_ORDER = ("left_pad_1", "left_pad_2", "right_pad_1", "right_pad_2", "floor")
DEFAULT_POLICY = "checkpoints/leg_policy.npz"


def sha(f):
    return hashlib.sha256(inside(f).read_bytes()).hexdigest()


def stamp(policy):
    return {
        str(k): sha(k)
        for k in [
            "configs/service_protocol.json",
            policy,
            "assets/robots/r1/r1.xml",
            "controllers/arm_ik.py",
            "controllers/whole_body.py",
            "controllers/gripper.py",
            "controllers/locomotion.py",
            "training/policy.py",
            "environments/scene.py",
            "simulation/environment.py",
            "simulation/interior.py",
            "tasks/mission.py",
            "tasks/plant.py",
            "tasks/experiment.py",
            "planning/grid.py",
            "planning/velocity.py",
            "simulation/cola.py",
            "scripts/safety.py",
            "configs/locomotion.yaml",
            "configs/gripper.yaml",
        ]
    }


def write(path, data):
    inside(path).parent.mkdir(parents=True, exist_ok=True)
    with inside(path).open("x") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)


def save_trace(r, low, path):
    inside(path).parent.mkdir(exist_ok=True, parents=True)
    with inside(path).open("xb") as f:
        np.savez(
            f, **r.data(), commands=np.asarray(r.inputs), fridge=r.fridge, low=low, geom_mu=mu(r.m)
        )


def mu(m):
    return [float(m.geom(k).friction[0]) for k in MU_ORDER]


def check(l, r):
    c = PROTOCOL["criteria"]
    states = {e["state"] for e in l["stages"] if e["ok"]}
    last = r.log[-151:]
    can = np.array([s["can"] for s in last])
    return dict(
        states=all(
            k in states
            for k in [
                "OPEN_FRIDGE",
                "GRASP_CAN",
                "CLOSE_FRIDGE",
                "CARRY_DRINK",
                "STAND_UP",
                "SUCCESS",
            ]
        ),
        upright=r.min_height > 0.42 and r.stable(),
        contacts=not r.invalid_count,
        grasp="GRASP_CAN" in states,
        bilateral_while_carrying=bool(
            any(s["carry"] for s in r.log) and all(min(s["force"]) > 1 for s in r.log if s["carry"])
        ),
        delivered=l.get("carried_m", 0) >= c["min_carry_m"],
        no_drop=l["max_slip_m"] < 0.018,
        error=l.get("placement_error_m", 999) < c["max_error_m"],
        tilt=l["tilt"] < c["max_tilt_deg"],
        detached=l["final_right_width"] > c["min_released_width_m"]
        and l.get("final_clearance_m", 0) > c["min_final_clearance_m"],
        stable=l.get("independent_s", 0) >= c["min_independent_s"] - 1e-8
        and all(s["table"][1] and max(s["force"]) < 0.01 for s in last)
        and np.linalg.norm(can - can[-1], axis=1).max() < 0.002,
        open=l["peak_angle"] > c["min_open_angle_rad"],
        closed=abs(l["final_angle"]) < c["max_closed_angle_rad"],
        no_warnings=r.d.warning.number.sum() == 0,
    )


def execute(mode, seed=None, policy=DEFAULT_POLICY, trace=None, verbose=False):
    m = model(
        mode in ("fridge", "full_task", "stand"),
        mode in ("fridge", "full_task", "low_table", "stand"),
    )
    if mode == "stand":
        from tests.stand import stand

        r, out = stand(m)
        r.sample()
        out.update(mode=mode, sim_s=r.d.time, steps=r.nsteps)
        low = True
    else:
        svc = Mission(m, mode, seed, policy, verbose=verbose)
        r = svc.r
        low = svc.low
        out = svc.run()
        if mode == "full_task":
            out["checks"] = {k: bool(v) for k, v in check(out, r).items()}
            if not all(out["checks"].values()):
                out["passed"] = False
                out.setdefault("failure", "; ".join(k for k, v in out["checks"].items() if not v))
    out.update(geom_mu=mu(m), policy=policy)
    if trace:
        save_trace(r, low, trace)
        out.update(trace=str(trace), trace_sha256=sha(trace))
    return out


def trial(params):
    seed, folder, policy = params
    try:
        l = execute("full_task", seed, policy)
    except Exception as exc:
        import traceback

        l = dict(seed=seed, passed=False, failure=repr(exc), traceback=traceback.format_exc())
    write(Path(folder) / f"case_{seed}.json", l)
    print(
        f"seed {seed} {'PASS' if l['passed'] else 'FAIL'} {l.get('placement_error_m','')} {l.get('failure','')}",
        flush=True,
    )
    return l


def evaluate(folder, count, workers, policy=DEFAULT_POLICY):
    seeds = range(PROTOCOL["seed_start"], PROTOCOL["seed_start"] + count)
    plan = dict(protocol=PROTOCOL, seeds=list(seeds), files=stamp(policy))
    write(Path(folder) / "plan.json", plan)
    jobs = [(s, folder, policy) for s in seeds]
    if workers == 1:
        results = list(map(trial, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
            results = list(pool.map(trial, jobs))
    assert plan["files"] == stamp(policy)
    good = [r for r in results if r["passed"]]
    metrics = {}
    if good:
        for k in [
            "placement_error_m",
            "tilt",
            "carried_m",
            "empty_m",
            "final_angle",
            "peak_angle",
            "max_slip_m",
            "min_height_m",
            "sim_s",
        ]:
            v = [g[k] for g in good]
            metrics[k] = dict(min=min(v), mean=float(np.mean(v)), max=max(v))
    summary = dict(
        passed=len(good),
        n=count,
        success_rate=len(good) / count,
        failures=dict(Counter(r.get("failure", "unknown") for r in results if not r["passed"])),
        success_metrics=metrics,
        plan_sha256=sha(Path(folder) / "plan.json"),
        cases={s: sha(Path(folder) / f"case_{s}.json") for s in seeds},
    )
    write(Path(folder) / "summary.json", summary)
    return summary
