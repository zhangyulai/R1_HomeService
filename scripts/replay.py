"""Replay the 500 Hz motor stream and compare the 50 Hz snapshots without feedback.

A verified replay means the motor history reproduces the saved states. Task success
needs separate evaluation. The checker ignores the controller, FSM and saved event flags.
"""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from environments.scene import model
from scripts.safety import ROOT, inside

PADS = ("left_pad_1", "left_pad_2", "right_pad_1", "right_pad_2")
MU_ORDER = PADS + ("floor",)
FIELDS = ("time", "qpos", "qvel", "ctrl")
TOL = 1e-9


def require(test, message):
    if not test:
        raise ValueError(message)


def interval(mask):
    """Return the [start, end) of the longest uninterrupted True run."""
    edges = np.diff(np.r_[False, mask, False].astype(int))
    start, stop = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    if not len(start):
        return 0, 0
    i = np.argmax(stop - start)
    return int(start[i]), int(stop[i])


class Contacts:
    """Sample solved contacts at every physics step, including the signed handle moment."""

    def __init__(self, m, steps, fridge):
        names = MU_ORDER + ("left_foot", "right_foot", "table_A", "table_B", "can_collision")
        g = {k: m.geom(k).id for k in names}
        self.force = np.zeros((steps, 8))
        self.torque = np.zeros(steps)
        self.wrench = np.empty(6)
        self.pairs = {}
        self.robot = m.body_rootid[m.geom_bodyid] == m.body("pelvis").id
        self.handle = m.geom("handle").id if fridge else -1
        self.hinge = m.joint("fridge_hinge").id if fridge else None
        self.can = g["can_collision"]
        self.bad = 0
        self.first = None

        def register(a, b, index):
            self.pairs[a, b] = self.pairs[b, a] = index

        # Normal force columns: feet, table A/B, can pads, knob pads.
        for i, side in enumerate(("left", "right")):
            register(g["floor"], g[side + "_foot"], i)
            register(self.can, g["table_" + "AB"[i]], i + 2)
            register(self.can, g[PADS[i + 2]], i + 4)
            if fridge:
                register(self.handle, g[PADS[i]], i + 6)

    def observe(self, m, d, step):
        # mj_step2 has solved the contacts at the pose from mj_step1. Read them
        # before mj_forward replaces these forces for the next pose.
        row = self.force[step]
        for k, (a, b) in enumerate(d.contact.geom):
            column = self.pairs.get((a, b))
            if column is None:
                if self.robot[a] or self.robot[b] or self.can in (a, b) or self.handle in (a, b):
                    self.bad += 1
                    if self.first is None:
                        self.first = dict(
                            step=step,
                            geoms=[m.geom(j).name or m.body(m.geom_bodyid[j]).name for j in (a, b)],
                        )
                continue
            mj.mj_contactForce(m, d, k, self.wrench)
            row[column] += max(0.0, self.wrench[0])
            if column >= 6:
                contact = d.contact[k]
                # MuJoCo's contact-frame wrench acts on geom 2. Project the
                # wrench on the handle about the world-space hinge axis.
                f, torque = self.wrench.reshape(2, 3) @ contact.frame.reshape(3, 3)
                r = contact.pos - d.xanchor[self.hinge]
                moment = (np.cross(r, f) + torque) @ d.xaxis[self.hinge]
                self.torque[step] += moment if b == self.handle else -moment


def audit(trace, detail=False):
    path = inside(trace)
    with np.load(path, allow_pickle=False) as z:
        fridge, low = (bool(z[k].item()) for k in ("fridge", "low"))
        obs = {k: z[k] for k in FIELDS}
        commands = z["commands"]
        mu = z["geom_mu"] if "geom_mu" in z else None
    m = model(fridge, low, detail)
    if mu is not None:
        require(mu.shape == (5,) and np.all(np.isfinite(mu)) and min(mu) > 0, "invalid geom_mu")
        for name, value in zip(MU_ORDER, mu):
            m.geom(name).friction[0] = value
    steps, n = len(commands), len(obs["time"])
    dt = m.opt.timestep
    require(
        dt == 0.002
        and steps > 0
        and (
            steps == 10 * (n - 1) or (steps == 10 * (n - 2) and obs["time"][-1] == obs["time"][-2])
        ),
        "expected 10 steps per sample, with an optional repeated terminal sample",
    )
    require(
        commands.shape == (steps, 30) and m.nu == 30 and commands.dtype == np.float64,
        "expected 30 float64 motor commands",
    )
    require(np.isfinite(commands).all(), "nonfinite controls")
    for k, shape in zip(FIELDS, [(n,), (n, m.nq), (n, m.nv), (n, m.nu)]):
        require(obs[k].shape == shape and np.isfinite(obs[k]).all(), "invalid " + k)
    root = m.body("pelvis").id
    joint_ids = m.actuator_trnid[:, 0]
    require(
        m.neq == 0
        and np.all(m.actuator_trntype == mj.mjtTrn.mjTRN_JOINT)
        and np.all(m.body_rootid[m.jnt_bodyid[joint_ids]] == root),
        "non-robot motor or equality constraint",
    )
    lo, hi = m.actuator_ctrlrange.T
    excess = float(max(0, np.max(commands - hi), np.max(lo - commands)))
    d = mj.MjData(m)
    d.qpos[:] = obs["qpos"][0]  # Only initialization. All velocities start at zero.
    mj.mj_forward(m, d)
    errors = np.empty((n, 4))

    def compare(i):
        errors[i] = (
            abs(d.time - obs["time"][i]),
            np.max(np.abs(d.qpos - obs["qpos"][i])),
            np.max(np.abs(d.qvel - obs["qvel"][i])),
            np.max(np.abs(d.ctrl - obs["ctrl"][i])),
        )

    compare(0)
    contacts = Contacts(m, steps, fridge)
    q = int(m.joint("can_free").qposadr[0])
    xyz = np.empty((steps + 1, 3))
    xyz[0] = d.qpos[q : q + 3]
    z = np.empty(steps)
    upright = np.empty(steps)
    foot_ids = [m.site(s + "_sole").id for s in ("left", "right")]
    midpoint = np.empty((steps, 2))
    angle = np.zeros(steps + 1)
    if fridge:
        j = int(m.jnt_qposadr[contacts.hinge])
        angle[0] = d.qpos[j]
    for i, command in enumerate(commands):
        mj.mj_step1(m, d)
        d.ctrl[:] = command
        mj.mj_step2(m, d)
        contacts.observe(m, d, i)
        if d.qfrc_applied.any() or d.xfrc_applied.any():
            raise ValueError("external force detected")
        midpoint[i] = 0.5 * (d.site_xpos[foot_ids[0], :2] + d.site_xpos[foot_ids[1], :2])
        xyz[i + 1] = d.qpos[q : q + 3]
        z[i] = d.qpos[2]
        upright[i] = d.xmat[root, 8]
        if fridge:
            angle[i + 1] = d.qpos[j]
        if (i + 1) % 10 == 0:
            mj.mj_forward(m, d)
            compare((i + 1) // 10)
    compare(n - 1)
    require(np.all(np.isfinite(errors)), "nonfinite replay")
    f = contacts.force
    foot, table = f[:, :2] > 0.01, f[:, 2:4] > 0.01
    pads = np.min(f[:, 4:6], axis=1) > 1.0
    both = np.min(f[:, 6:8], axis=1) > 1.0
    airborne = pads & ~np.any(table, axis=1)
    lift = xyz[:-1, 2] - xyz[0, 2]
    start, stop = interval(airborne)
    raised, lowered = interval(airborne & (lift >= 0.1))
    net = np.linalg.norm(midpoint[stop - 1] - midpoint[start]) if stop > start else 0.0
    # Count continuous terminal time with target support and no right-pad load.
    on_b = table[:, 1] & ~table[:, 0] & (np.max(f[:, 4:6], axis=1) <= 0.01)
    tail = int(steps - 1 - np.max(np.flatnonzero(~on_b), initial=-1))
    tail_xyz = xyz[-min(tail, round(3 / dt)) - 1 :]
    drift = np.max(np.linalg.norm(tail_xyz - tail_xyz[-1], axis=1))
    tilt = np.degrees(np.arccos(np.clip(d.body("can").xmat[8], -1, 1)))
    first_bad = np.flatnonzero(np.max(errors, axis=1) > TOL)
    warnings = int(np.sum(d.warning.number))
    result = dict(
        trace=str(path.relative_to(ROOT)),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        mujoco=mj.__version__,
        detail=detail,
        fridge=fridge,
        low=low,
        geom_mu={name: float(m.geom(name).friction[0]) for name in MU_ORDER},
        steps=steps,
        sim_s=steps * dt,
        snapshots=n,
        identical_snapshots=int(np.sum(np.max(errors, axis=1) == 0)),
        abs_tolerance=TOL,
        max_abs_error=dict(zip(FIELDS, errors.max(axis=0).tolist())),
        first_bad_snapshot=int(first_bad[0]) if len(first_bad) else None,
        warnings=warnings,
        command_limit_excess=excess,
        verified=not len(first_bad) and warnings == 0 and excess <= TOL,
        unexpected_contacts=contacts.bad,
        first_unexpected=contacts.first,
        support=dict(
            left_steps=int(foot[:, 0].sum()),
            right_steps=int(foot[:, 1].sum()),
            no_foot_steps=int((~np.any(foot, axis=1)).sum()),
            min_pelvis_m=float(z.min()),
            min_up_axis_z=float(upright.min()),
            both_feet_final_step=bool(foot[-1].all()),
        ),
        can=dict(
            bilateral_steps=int(pads.sum()),
            peak_pad_N=f[:, 4:6].max(axis=0).tolist(),
            longest_unsupported_bilateral_grip_s=(stop - start) * dt,
            feet_midpoint_net_m_during_grip=float(net),
            max_lift_m=float(lift.max()),
            longest_grip_above_10cm_s=(lowered - raised) * dt,
            table_A_steps=int(table[:, 0].sum()),
            table_B_steps=int(table[:, 1].sum()),
            terminal_B_support_without_pad_s=tail * dt,
            final_3s_B_max_offset_m=float(drift) if tail * dt >= 3 else None,
            final_xyz_m=xyz[-1].tolist(),
            final_tilt_deg=float(tilt),
        ),
    )
    if fridge:
        delta = np.diff(angle)
        result["door"] = dict(
            bilateral_handle_steps=int(both.sum()),
            peak_left_pad_N=f[:, 6:].max(axis=0).tolist(),
            peak_rad=float(angle.max()),
            final_rad=float(angle[-1]),
            opening_rad_with_two_pads=float(np.maximum(delta[both], 0).sum()),
            closing_rad_with_two_pads=float(np.maximum(-delta[both], 0).sum()),
            min_handle_moment_Nm=float(contacts.torque.min()),
            max_handle_moment_Nm=float(contacts.torque.max()),
            handle_work_J=float(contacts.torque @ delta),
            work_J_opening=float(contacts.torque @ np.maximum(delta, 0)),
            work_J_closing=float(contacts.torque @ np.minimum(delta, 0)),
        )
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("trace", type=Path)
    ap.add_argument("--detail", action="store_true", help="use the furnished scene")
    ap.add_argument("--stdout", action="store_true", help="print JSON without writing a report")
    args = ap.parse_args()
    result = audit(args.trace, args.detail)
    raw = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.stdout:
        print(raw, end="")
    else:
        extra = "_detail" if args.detail else ""
        out = inside(f"outputs/logs/replay_{args.trace.stem}{extra}.json")
        out.parent.mkdir(exist_ok=True, parents=True)
        if out.exists() and out.read_text() != raw:
            raise FileExistsError(f"Preserving {out}. Use --stdout or a different trace name.")
        if not out.exists():
            with out.open("x") as stream:
                stream.write(raw)
        print(
            f"Verified={result['verified']}  steps={result['steps']}  snapshots={result['snapshots']}  {out.relative_to(ROOT)}"
        )
    return 0 if result["verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
