"""Single entry point, even when called via the system Python or an active conda shell."""

import sys, os
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    if not (root / "env.sh").is_file() or not (root / "scripts/safety.py").is_file():
        raise SystemExit("Invalid R1_HomeService checkout")
    os.chdir(root)
    if os.getenv("SERVICE_ROOT") != str(root) or Path(sys.prefix) != root / ".venv":
        if not (root / ".venv/bin/python").is_file():
            raise SystemExit("Run bash scripts/setup.sh first")
        os.execv(
            "/bin/bash",
            [
                "bash",
                "-c",
                'set -e; source ./env.sh; exec .venv/bin/python -B run.py "$@"',
                "run.py",
            ]
            + sys.argv[1:],
        )
    import argparse, json, re

    if "--live" in sys.argv[1:]:
        os.environ["MUJOCO_GL"] = "glfw"
    from scripts.safety import inside
    from tasks.experiment import execute, evaluate, write, DEFAULT_POLICY
    from scripts.film import CAMERAS

    parser = argparse.ArgumentParser(description="R1 Home Service • MuJoCo")
    parser.add_argument(
        "--mode",
        default="full_task",
        choices=[
            "scene",
            "stand",
            "grasp",
            "walk",
            "carry",
            "table_to_table",
            "low_table",
            "fridge",
            "full_task",
            "evaluate",
        ],
    )
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--name")
    parser.add_argument("--policy", default=DEFAULT_POLICY)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--camera", choices=CAMERAS, default="auto")
    parser.add_argument("--live", action="store_true", help="Open the interactive MuJoCo window")
    parser.add_argument(
        "--speed",
        default="1",
        choices=("0.25", "0.5", "1", "2", "4", "max"),
        help="Live simulation speed relative to real time",
    )
    parser.add_argument("--paused", action="store_true", help="Wait at the initial state")
    parser.add_argument(
        "--exit-on-finish", action="store_true", help="Close the live window on completion"
    )
    args = parser.parse_args()
    if args.live and args.mode == "evaluate":
        parser.error("Use --mode full_task --live --seed 19121600 to watch an evaluation case")
    if args.live and args.mode == "scene" and args.record:
        parser.error("Static scene preview does not have a trajectory to record")
    if not args.live and (args.paused or args.exit_on_finish or args.speed != "1"):
        parser.error("--paused, --exit-on-finish and --speed require --live")
    if args.mode == "scene" and not args.live:
        from scripts.scenes import stage1

        print(stage1())
        return
    if not 1 <= args.workers <= 12 or args.episodes < 1:
        parser.error("invalid workers or episode count")
    if args.mode == "evaluate" and (args.seed is not None or args.record):
        parser.error("evaluate uses a predeclared seed list and no rendering")
    if not inside(args.policy).is_file():
        parser.error("missing policy")
    base = args.name or args.mode
    if not re.fullmatch("[A-Za-z0-9_-]{1,60}", base):
        parser.error("invalid output name")
    name = base
    n = 1
    while any(
        inside(p).exists()
        for p in [
            f"outputs/logs/{name}",
            f"outputs/logs/{name}.json",
            f"outputs/traces/{name}.npz",
            f"outputs/videos/{name}.mp4",
            f"outputs/logs/{name}_video.json",
        ]
    ):
        n += 1
        name = f"{base}_{n}"
    if args.mode == "evaluate":
        folder = "outputs/logs/" + name
        s = evaluate(folder, args.episodes, args.workers, args.policy)
        print(f"{s['passed']}/{s['n']}  {folder}/summary.json")
        return
    trace = f"outputs/traces/{name}.npz"

    def report_result(result):
        write(f"outputs/logs/{name}.json", result)
        print("PASS" if result["passed"] else "FAILED", result.get("failure", ""), trace, flush=True)

    if args.live:
        from scripts.live import live, DesktopError

        try:
            result = live(args, trace, report_result)
        except DesktopError as exc:
            print(exc, file=sys.stderr)
            return 2
        if result is None:
            return 0
    else:
        result = execute(args.mode, args.seed, args.policy, trace, verbose=True)
        report_result(result)
    if args.record:
        from scripts.film import render

        report = render(Path(trace), Path("outputs/videos") / (name + ".mp4"), args.camera)
        write(f"outputs/logs/{name}_video.json", report)
        print(json.dumps(report, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
