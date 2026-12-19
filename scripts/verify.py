"""Check the delivered, fixed-apartment benchmark, motor replays and decoded recordings."""

import argparse
import csv
import io
import json
import math
from pathlib import Path
import subprocess

import numpy as np
import yaml

from scripts.safety import inside
from tasks.experiment import DEFAULT_POLICY, PROTOCOL, sha, stamp

LOG = Path("outputs/logs")
BATCH = LOG / "portable20"
MODES = ("stand", "grasp", "walk", "carry", "table_to_table", "low_table", "fridge", "full_task")
DEMOS = ("R1_HomeService", "global_19121600", "tabletop_demo")


def read(path):
    return json.loads(inside(path).read_text())


def check(valid, detail):
    if not valid:
        raise ValueError(f"Verification failed for {detail}")


def publish(path, text):
    target = inside(path)
    if target.exists():
        check(target.read_text() == text, f"{path} differs. Original preserved.")
        return
    with target.open("x") as writer:
        writer.write(text)


def benchmark():
    plan = read(BATCH / "plan.json")
    summary = read(BATCH / "summary.json")
    repeat = read(LOG / "benchmark20/summary.json")
    check(plan["files"] == stamp(DEFAULT_POLICY), "implementation hashes")
    check(summary["plan_sha256"] == sha(BATCH / "plan.json"), "plan digest")
    seeds = list(range(PROTOCOL["seed_start"], PROTOCOL["seed_start"] + 20))
    check(plan["protocol"] == PROTOCOL and plan["seeds"] == seeds, "experiment definition")
    check(set(summary["cases"]) == set(map(str, seeds)), "case list")
    check(summary["n"] == len(seeds) == PROTOCOL["episodes"], "sample size")
    csv_out = io.StringIO()
    writer = csv.writer(csv_out, lineterminator="\n")
    writer.writerow(
        [
            "seed",
            "pass",
            "empty_m",
            "carried_m",
            "error_mm",
            "tilt_deg",
            "peak_door_deg",
            "final_door_deg",
            "max_slip_mm",
            "independent_s",
            "total_steps",
            "reason",
        ]
    )
    good = []
    c = PROTOCOL["criteria"]
    for seed in seeds:
        p = BATCH / f"case_{seed}.json"
        case = read(p)
        check(sha(p) == summary["cases"][str(seed)] and case["seed"] == seed, p)
        if case["passed"]:
            check(case["mode"] == "full_task" and case["policy"] == DEFAULT_POLICY, p)
            check(
                case["stages"][-1]["state"] == "SUCCESS"
                and all(
                    x["ok"] and x["end"] - x["start"] <= x["deadline_s"] + 1e-8
                    for x in case["stages"]
                    if "deadline_s" in x
                ),
                p,
            )
            check(len(case["checks"]) == 14 and all(case["checks"].values()), p)
            check(case["unexpected_count"] == 0 and case["max_limit_error"] == 0, p)
            check(
                case["carried_m"] >= c["min_carry_m"]
                and case["peak_angle"] > c["min_open_angle_rad"]
                and abs(case["final_angle"]) < c["max_closed_angle_rad"]
                and case["independent_s"] >= c["min_independent_s"]
                and case["final_right_width"] > c["min_released_width_m"]
                and case["final_clearance_m"] > c["min_final_clearance_m"]
                and case["tilt"] < c["max_tilt_deg"],
                p,
            )
            error = math.dist(case["target"], case["final_can"])
            check(
                math.isclose(error, case["placement_error_m"], abs_tol=1e-10)
                and error < c["max_error_m"],
                p,
            )
            good.append(case)
        writer.writerow(
            [
                seed,
                case["passed"],
                case.get("empty_m"),
                case.get("carried_m"),
                case.get("placement_error_m", float("nan")) * 1000,
                case.get("tilt"),
                math.degrees(case.get("peak_angle", float("nan"))),
                math.degrees(case.get("final_angle", float("nan"))),
                case.get("max_slip_m", float("nan")) * 1000,
                case.get("independent_s"),
                case.get("steps"),
                case.get("failure", ""),
            ]
        )
        first = LOG / "benchmark20" / p.name
        earlier = read(first)
        check(sha(first) == repeat["cases"][str(seed)], first)
        check(
            case["passed"] == earlier["passed"]
            and all(case.get(key) == earlier.get(key) for key in summary["success_metrics"]),
            first,
        )
    for key, stats in summary["success_metrics"].items():
        values = [x[key] for x in good]
        check(stats == dict(min=min(values), mean=np.mean(values), max=max(values)), key)
    check(summary["passed"] == len(good) and summary["success_rate"] == len(good) / 20, "results")
    return (
        dict(
            passed=len(good),
            trials=len(seeds),
            repeat_metrics_identical=True,
            summary_sha256=sha(BATCH / "summary.json"),
            files_checked=len(plan["files"]),
        ),
        csv_out.getvalue(),
    )


def physics(name):
    result = read(LOG / f"{name}.json")
    replay = read(LOG / f"replay_{name}_detail.json")
    check(result["passed"] and replay["verified"] and replay["detail"], name)
    check(result["trace_sha256"] == sha(result["trace"]) == replay["sha256"], name)
    check(
        replay["steps"] == result["steps"]
        and replay["unexpected_contacts"] == 0
        and replay["warnings"] == replay["command_limit_excess"] == 0
        and replay["snapshots"] == replay["identical_snapshots"],
        name,
    )
    joints = read_joints()
    with np.load(inside(result["trace"]), allow_pickle=False) as trace:
        speed = np.abs(trace["qvel"][:, [j["qvel"] for j in joints]]).max(axis=0)
        check(len(joints) == 26 and np.all(speed <= [j["velocity_rad_s"] for j in joints]), name)
        check(trace["commands"].shape == (replay["steps"], 30), name)
        check(len(trace["time"]) == replay["snapshots"], name)
    if result["mode"] == "full_task":
        check(replay["door"]["work_J_opening"] > 0 and replay["door"]["work_J_closing"] > 0, name)
        check(
            replay["can"]["terminal_B_support_without_pad_s"] >= 3
            and replay["can"]["feet_midpoint_net_m_during_grip"] > 3.94,
            name,
        )
    if name == "global_19121600":
        trial = read(BATCH / "case_19121600.json")
        check(all(result[k] == v for k, v in trial.items()), "filmed seed")
    if name == "R1_HomeService":
        light = read(LOG / "replay_R1_HomeService.json")
        check(light["verified"] and light["sha256"] == replay["sha256"], "lightweight model")
    return dict(
        steps=replay["steps"],
        exact_snapshots=replay["identical_snapshots"],
        max_body_speed_at_50Hz_rad_s=float(speed.max()),
        trace_sha256=replay["sha256"],
    )


def read_joints():
    data = yaml.safe_load(inside("configs/robot.yaml").read_text())
    return [j for j in data["joints"].values() if j["type"] == "hinge"]


def video(name, trace):
    meta = read(LOG / f"{name}_video.json")
    path = inside(meta["file"])
    check(sha(path) == meta["sha256"] and meta["source_sha256"] == trace["trace_sha256"], path)
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_frames",
            "-show_streams",
            "-show_entries",
            "stream=codec_name,width,height,r_frame_rate,pix_fmt,duration:frame=best_effort_timestamp_time",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
    )
    check(not probe.stderr, probe.stderr[:200])
    data = json.loads(probe.stdout)
    s = data["streams"][0]
    check(
        (s["codec_name"], s["width"], s["height"], s["r_frame_rate"], s["pix_fmt"])
        == ("h264", 1920, 1080, "30/1", "yuv420p"),
        path,
    )
    frames = len(data["frames"])
    check(frames == meta["frames"] == round(meta["sim_seconds"] * 30) + 1, path)
    check(
        all(
            abs(float(frame["best_effort_timestamp_time"]) - k / 30) < 1e-6
            for k, frame in enumerate(data["frames"])
        ),
        "frame timing",
    )
    return dict(
        frames=frames, duration_s=float(s["duration"]), timing_continuous=True, sha256=meta["sha256"]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--no-video",
        action="store_true",
        help="Verify benchmark and motor traces without downloading release videos",
    )
    args = parser.parse_args()
    batch, table = benchmark()
    checks = {key: physics(key) for key in MODES + DEMOS}
    if args.no_video:
        print(f"Verified {batch['trials']} cases and {len(checks)} detailed replays. Videos skipped.")
        return
    recordings = {key: video(key, checks[key]) for key in DEMOS}
    report = dict(benchmark=batch, motor_replays=checks, videos=recordings)
    publish(BATCH / "trials.csv", table)
    publish(BATCH / "verification.json", json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        f"Verified {batch['trials']} cases, {len(checks)} detailed replays and "
        f"{sum(d['frames'] for d in recordings.values())} decoded frames."
    )


if __name__ == "__main__":
    main()
