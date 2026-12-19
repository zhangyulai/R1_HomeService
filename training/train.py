"""MJLab + RSL-RL PPO training, resumable checkpoints and deployment evaluation."""

import argparse
from collections import Counter
from dataclasses import asdict
import fcntl
from hashlib import sha256
from importlib.metadata import version
import json
import math
import os
import re
import time

import mujoco as mj
import numpy as np
import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter
import yaml
from mjlab.rl import MjlabOnPolicyRunner
from rsl_rl.algorithms import PPO

from training.env import Batch, Episode, model
from training.policy import Residual, Sense, safe, save_json


def configuration(profile):
    cfg = yaml.safe_load(safe("configs/ppo.yaml").read_text())
    cfg.update(cfg.pop("profiles")[profile])
    cfg["profile"] = profile
    if cfg["device"] == "auto":
        cfg["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    return cfg


def sources(model):
    # Reject changes in the model, observation schema or deployment network on resume.
    h = sha256()
    for a in (
        model.body_mass,
        model.body_inertia,
        model.body_pos,
        model.jnt_range,
        model.actuator_trnid,
        model.actuator_ctrlrange,
        model.site_pos,
        model.geom_size,
        model.geom_pos,
        model.geom_friction,
        model.geom_solref,
        model.geom_solimp,
    ):
        h.update(a.tobytes())
    inputs = [
        "checkpoints/leg_policy.npz",
        "training/carry_reset.npz",
        "training/policy.py",
        "training/env.py",
        "training/train.py",
        "training/rewards.py",
        "training/mjlab_bridge.py",
        "controllers/locomotion.py",
        "controllers/gripper.py",
        "controllers/whole_body.py",
        "configs/gripper.yaml",
        "configs/locomotion.yaml",
    ]
    return dict(physics=h.hexdigest(), **{s: sha256(safe(s).read_bytes()).hexdigest() for s in inputs})


def matching_inputs(current, saved):
    """Recognise the two pinned source revisions across the path-only migration."""
    if current == saved:
        return True
    revisions = json.loads(safe("configs/portable_checkpoints.json").read_text())
    if current.keys() != saved.keys():
        return False
    changed = {key: [saved[key], current[key]] for key in current if current[key] != saved[key]}
    return changed == revisions


def actor_layers(alg):
    return [layer for layer in alg.get_policy().mlp.modules() if isinstance(layer, nn.Linear)]


@torch.no_grad()
def initialize(alg, model, cfg):
    net = Residual(model)
    if net.scale != cfg["action_scale"] or net.alpha != cfg["command_filter"]:
        raise ValueError("Pretrained residual scale does not match the configured filter")
    for layer, (w, b) in zip(actor_layers(alg), net.net, strict=True):
        layer.weight.copy_(torch.from_numpy(w))
        layer.bias.copy_(torch.from_numpy(b))


def runner_for(cfg, base, state=None, *, inference=False):
    device = "cpu" if inference else cfg["device"]
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA PyTorch unavailable. Use --profile low_vram or cpu, see TRAINING.md")
    torch.manual_seed(cfg["seed"])
    n = 1 if inference else cfg["num_envs"]
    episodes = [
        Episode(base, cfg, cfg["seed"], j, None if inference or state is None else state["sim"][j])
        for j in range(n)
    ]
    batch = Batch(cfg, episodes)
    runner = MjlabOnPolicyRunner(batch, asdict(batch.rl), log_dir=None, device=device)
    if not isinstance(runner.alg, PPO):
        raise RuntimeError("Registered algorithm did not resolve to RSL-RL PPO")
    if state is not None:
        runner.alg.load(state, None, strict=True)
        runner.current_learning_iteration = state["iteration"]
        if not inference:
            torch.set_rng_state(state["cpu_rng"])
            if device == "cuda":
                torch.cuda.set_rng_state(state["cuda_rng"])
    elif cfg["warm_start"]:
        initialize(runner.alg, base, cfg)
    return runner


def update(runner):
    """Run one complete on-policy rollout and optimize with the registered RSL-RL PPO."""
    alg, batch, device = runner.alg, runner.env, runner.device
    alg.train_mode()
    n = batch.rl.num_steps_per_env
    weights = batch.envs[0].cfg["weights"]
    rewards = torch.zeros(n)
    terms = torch.zeros(len(weights))
    with torch.no_grad():
        obs = batch.get_observations().to(device)
        for i in range(n):
            action = alg.act(obs)
            if not torch.isfinite(action).all():
                raise FloatingPointError("Non-finite action")
            nxt, r, end, extras = batch.step(action.cpu())
            rewards[i] = r.mean()
            terms += batch.scores.mean(dim=0)
            obs = nxt.to(device)
            alg.process_env_step(obs, r.to(device), end.to(device), extras)
        alg.compute_returns(obs)
    weights0 = nn.utils.parameters_to_vector(alg.get_policy().mlp.parameters()).detach().clone()
    loss = alg.update()
    weights1 = nn.utils.parameters_to_vector(alg.get_policy().mlp.parameters()).detach()
    delta = float((weights1 - weights0).norm())
    if not delta > 0 or not all(math.isfinite(x) for x in [*loss.values(), delta]):
        raise FloatingPointError("Invalid policy update")
    row = dict(
        average_reward=float(rewards.mean()),
        actor_mlp_delta_l2=delta,
        **loss,
        terms=dict(zip(weights, (terms / n).tolist())),
        episodes=list(batch.events),
    )
    batch.events.clear()
    return row


def train(cfg, base, path, logs, state, target):
    runner = runner_for(cfg, base, state)
    sensor = runner.env.envs[0].sensor
    rows = [] if state is None else state["rows"]
    meta = dict(
        config=cfg,
        inputs=sources(base),
        motor_names=sensor.names,
        fields=sensor.fields,
        observations=sensor.size,
        actions=sensor.nleg,
        mjlab=version("mjlab"),
        mujoco=mj.__version__,
        torch=str(torch.__version__),
        rsl_rl=version("rsl-rl-lib"),
        learner=runner.device,
        physics="cpu",
        cuda=torch.cuda.get_device_name() if runner.device == "cuda" else None,
    )
    if state is not None and meta != state["meta"]:
        raise ValueError("Environment changed since this checkpoint")
    if len(rows) >= target:
        raise ValueError("--iterations specifies a total greater than the existing checkpoint")
    save_json(logs / "details.json", meta)
    print("Training", cfg["profile"], runner.device, "from", len(rows), "to", target, flush=True)
    with SummaryWriter(str(safe(logs / "tensorboard")), flush_secs=5) as writer:
        for i in range(len(rows) + 1, target + 1):
            start = time.monotonic()
            row = update(runner)
            steps = i * cfg["horizon"] * cfg["num_envs"]
            row.update(
                iteration=i,
                control_steps=steps,
                physics_steps=10 * steps,
                seconds=time.monotonic() - start,
                active=[dict(route=e.kind, step=e.i, seed=e.id, **e.domain) for e in runner.env.envs],
            )
            for k, value in row.items():
                if isinstance(value, float):
                    writer.add_scalar("ppo/" + k, value, i)
            for k, value in row["terms"].items():
                writer.add_scalar("terms/" + k, value, i)
            rows.append(row)
            runner.current_learning_iteration = i
            checkpoint = dict(
                **runner.alg.save(),
                iteration=i,
                meta=meta,
                rows=rows,
                cpu_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state() if runner.device == "cuda" else None,
                sim=[e.snapshot() for e in runner.env.envs],
            )
            temp = safe(str(path) + ".part")
            torch.save(checkpoint, temp)
            os.replace(temp, path)
            save_json(logs / "iterations.json", rows)
            print(
                "PPO",
                i,
                steps,
                round(row["average_reward"], 5),
                round(row["actor_mlp_delta_l2"], 5),
                dict(Counter(t["status"] for t in row["episodes"])),
                flush=True,
            )


@torch.no_grad()
def export(cfg, base, state, out, logs):
    runner = runner_for(cfg, base, state, inference=True)
    actor = runner.get_inference_policy(device="cpu")
    sensor = runner.env.envs[0].sensor
    layers = actor_layers(runner.alg)
    params = {f"w{i}": l.weight.numpy(force=True) for i, l in enumerate(layers)}
    params.update({f"b{i}": l.bias.numpy(force=True) for i, l in enumerate(layers)})
    temp = safe(str(out) + ".part")
    with temp.open("wb") as f:
        np.savez_compressed(
            f,
            **params,
            names=sensor.names,
            layers=len(layers),
            action_scale=cfg["action_scale"],
            command_filter=cfg["command_filter"],
        )
    restored = Residual(base, temp)
    probes = torch.cat([s["obs"][None] for s in state["sim"]] + [torch.randn(20, sensor.size)])
    reference = actor.mlp(probes).numpy()
    actual = np.stack([restored.mean(p.numpy()) for p in probes])
    error = float(np.max(np.abs(actual - reference)))
    if not error < 1.0e-5:
        raise ValueError(f"Actor mismatch {error}")
    os.replace(temp, out)
    result = dict(
        iteration=state["iteration"],
        sha256=sha256(out.read_bytes()).hexdigest(),
        max_abs_error=error,
        probes=len(probes),
        names=sensor.names,
    )
    save_json(logs / (out.stem + "_export.json"), result)
    print("Export", out, "max absolute error", error)


def evaluate(cfg, base, num, out, logs):
    # Compare paired physical episodes against the warm start on the same held-out disturbances.
    result = dict(policy=out.name, sha256=sha256(out.read_bytes()).hexdigest(), episodes=[])
    for lane in range(num):
        row = {}
        for name, weights in [("export", out), ("deployed", safe("checkpoints/leg_policy.npz"))]:
            episode = Episode(base, cfg, 510001, lane)
            policy = Residual(episode.m, weights)
            while not episode.done:
                episode.step(policy.mean(episode.obs))
            row[name] = episode.metrics()
        print(
            lane,
            row["export"]["route"],
            row["export"]["status"],
            round(row["export"]["final_tracking_error_m"], 5),
            row["deployed"]["status"],
        )
        result["episodes"].append(row)
    for name in ("export", "deployed"):
        rows = [r[name] for r in result["episodes"]]
        count = sum(r["status"] == "reached" for r in rows)
        result[name] = dict(
            reached=count,
            n=num,
            success_rate=count / num,
            outcomes=dict(Counter(r["status"] for r in rows)),
            carrying=sum(r["carry"] for r in rows),
            mean_error_m=float(np.mean([r["final_tracking_error_m"] for r in rows])),
        )
        print(name, result[name])
    save_json(logs / (out.stem + f"_evaluation_{num}.json"), result)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("train", "resume", "export", "evaluate"))
    p.add_argument("--run", required=True)
    p.add_argument("--profile", choices=("cpu", "low_vram", "rtx4090"))
    p.add_argument("--iterations", type=int)
    p.add_argument("--episodes", type=int, default=8)
    p.add_argument(
        "--scratch", action="store_true", help="Use a new actor rather than the bundled weights"
    )
    args = p.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,47}", args.run):
        p.error("--run requires a simple local name")
    if args.command != "train" and (args.profile or args.scratch):
        p.error("Training profile and initialization come from the checkpoint")
    if args.episodes <= 0 or args.iterations is not None and args.iterations <= 0:
        p.error("Iterations and episode count must be positive")
    if args.command in ("evaluate", "export") and args.iterations is not None:
        p.error("Export and evaluation use the latest complete checkpoint")
    torch.set_num_threads(1)
    folder = safe(f"policies/ppo_{args.run}")
    logs = safe(f"outputs/logs/ppo_{args.run}")
    folder.mkdir(exist_ok=True)
    logs.mkdir(exist_ok=True)
    with safe(logs / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        base = model()
        path = safe(folder / "latest.pt")
        if args.command == "train":
            if path.exists():
                p.error("Existing run, use resume or a new --run name")
            cfg = configuration(args.profile or "cpu")
            cfg["warm_start"] = not args.scratch
            state = None
        else:
            state = torch.load(path, weights_only=True, map_location="cpu")
            cfg = state["meta"]["config"]
            if (
                not matching_inputs(sources(base), state["meta"]["inputs"])
                or Sense(base).names != state["meta"]["motor_names"]
            ):
                raise ValueError("Simulator or weights do not match checkpoint")
        if args.command in ("train", "resume"):
            train(cfg, base, path, logs, state, args.iterations or cfg["iterations"])
        else:
            out = safe(folder / "leg_{:04d}.npz".format(state["iteration"]))
            if args.command == "export":
                export(cfg, base, state, out, logs)
            else:
                proof = safe(logs / (out.stem + "_export.json"))
                if (
                    not proof.exists()
                    or json.loads(proof.read_text())["sha256"] != sha256(out.read_bytes()).hexdigest()
                ):
                    p.error("Missing or stale export, run export first")
                evaluate(cfg, base, args.episodes, out, logs)


if __name__ == "__main__":
    main()
