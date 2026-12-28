"""Compare equally trained policies on paired unseen initial conditions without tactile sensors."""

import argparse
import hashlib
import json
import multiprocessing as mp
from copy import copy
from pathlib import Path
from time import monotonic

import mujoco as mj
import numpy as np
from demo import profile
from effort import NAMES
from fruit import FINGER_DOF, initial_pose, motion_args, play, specimen
from hand import ROOT
from weighted import OUTPUT

OUT = OUTPUT / "economy"
POLICIES = ("original", "simple", "task", "economy")
FINGERS = tuple(FINGER_DOF)


def initialize(kind, policies):
    global base, profile_kwargs
    base = specimen(kind)
    if base.nsensordata or base.neq:
        raise ValueError("Unconstrained object and blind control required")
    profile_kwargs = {
        mode: motion_args(profile(kind + "_" + mode) if mode != "original" else None)
        for mode in policies
    }


def trial(args):
    kind, mode, delta, ratio, mu, angle, *extra = args
    m = copy(base)
    m.body("item").mass[:] *= ratio
    m.body("item").inertia[:] *= ratio
    m.geom("skin").friction[0] = mu
    mj.mj_setConst(m, mj.MjData(m))
    r, d = play(
        kind,
        m=m,
        delta=delta,
        rotation=angle,
        camera_seed=extra[0] if extra else None,
        **profile_kwargs[mode],
    )
    if d["penetration_m"][0] > 0:
        raise RuntimeError("An invalid placement was passed to paired evaluation")
    eff = r["effort"]
    fingers = eff["fingers"]
    start = int(d["settle_steps"])
    end = int(d["stop_steps"])
    f = d["normal_n"][start:end, 1:]
    return {
        **{
            k: r[k]
            for k in (
                "passed",
                "retained",
                "turns",
                "max_penetration_mm",
                "max_self_penetration_mm",
                "max_joint_speed_ratio",
                "final_center_span_mm_500ms",
            )
        },
        **{
            k: r[k]
            for k in ("cycles", "cycle_gains", "camera_seed", "visible_both")
            if extra and k in r
        },
        **{k: eff[k] for k in (*NAMES, "peak_torque_nm")},
        "work_j_by_digit": [fingers[k]["positive_work_j"] for k in FINGERS],
        "travel_deg_by_digit": [fingers[k]["travel_deg"] for k in FINGERS],
        "contact_active_ms": (f > 0.01).sum(axis=0).tolist(),
        "max_load_n": float(d["normal_n"].max()),
    }


def cases(kind, n, seed, orientation):
    rng = np.random.default_rng(seed)
    m = specimen(kind)
    skin = m.geom("skin").id
    xyz = rng.uniform(-0.001, 0.001, (n, 3))
    mass = rng.uniform(0.95, 1.05, n)
    mu = rng.uniform(0.74, 0.82, n)
    yaw = rng.uniform(-np.pi, np.pi, n) if orientation else np.zeros(n)
    retries = 0
    result = []
    for i in range(n):
        a = [float(yaw[i]), 0.0, 0.0] if orientation else None
        for _ in range(128):
            d = initial_pose(m, xyz[i], a)
            mj.mj_fwdPosition(m, d)
            if not any(skin in c.geom and c.dist < 0 for c in d.contact):
                break
            xyz[i] = rng.uniform(-0.001, 0.001, 3)
            retries += 1
        else:
            raise RuntimeError("Unable to avoid an initial intersection")
        result.append((xyz[i].tolist(), float(mass[i]), float(mu[i]), a))
    return result, retries


def summarize(rows):
    ok = np.array([r["passed"] for r in rows])
    summary = {
        "n": len(rows),
        "passed": int(ok.sum()),
        "retained": sum(r["retained"] for r in rows),
    }
    for k in (
        "turns",
        *NAMES,
        "peak_torque_nm",
        "max_load_n",
        "max_joint_speed_ratio",
        "max_penetration_mm",
        "max_self_penetration_mm",
    ):
        col = np.array([r[k] for r in rows])
        summary[k] = np.percentile(col, [5, 50, 95]).tolist()
    for k in ("work_j_by_digit", "travel_deg_by_digit", "contact_active_ms"):
        col = np.array([r[k] for r in rows])
        summary[k] = np.median(col, axis=0).tolist()
    return summary


def paired(first, second):
    a, b = [np.array([r["passed"] for r in rows]) for rows in (first, second)]
    ok = a & b
    rng = np.random.default_rng(69881)
    resample = rng.integers(len(a), size=(5000, len(a)))
    ci = (b.astype(int) - a.astype(int))[resample].mean(1)
    out = {
        "both": int(ok.sum()),
        "lost": int((a & ~b).sum()),
        "rescued": int((~a & b).sum()),
        "success_diff_95pct_bootstrap": np.percentile(ci, [2.5, 97.5]).tolist(),
    }
    if ok.any():
        for k in NAMES[:3]:
            m, n = [np.array([r[k] for r in rows])[ok] for rows in (first, second)]
            out[k] = {
                "before": float(m.mean()),
                "after": float(n.mean()),
                "saving_pct": float((1 - n.mean() / m.mean()) * 100),
                "saved_trials": int((m > n).sum()),
            }
    return out


def run(opt):
    policies = tuple(opt.policies)
    kind = opt.kind
    t = monotonic()
    params, retries = cases(kind, opt.n, opt.seed, opt.yaw)
    jobs = [(kind, mode, *scene) for scene in params for mode in policies]
    trials = {k: [] for k in policies}
    with mp.get_context("spawn").Pool(
        opt.jobs, initializer=initialize, initargs=(kind, policies)
    ) as pool:
        for j, value in enumerate(pool.imap(trial, jobs, chunksize=2)):
            trials[policies[j % len(policies)]].append(value)
            if (j + 1) % (64 * len(policies)) == 0:
                print(
                    kind,
                    (j + 1) // len(policies),
                    "of",
                    opt.n,
                    round(monotonic() - t, 1),
                    flush=True,
                )
    summary = {k: summarize(rows) for k, rows in trials.items()}
    changes = {
        k: paired(rows, trials["economy"])
        for k, rows in trials.items()
        if k != "economy"
    }
    hashes = {}
    for name in policies:
        src = (
            ROOT
            / "controls"
            / (kind + ("" if name == "original" else "_" + name) + ".json")
        )
        hashes[name] = hashlib.sha256(src.read_bytes()).hexdigest()
    result = {
        "kind": kind,
        "n": opt.n,
        "seed": opt.seed,
        "placement_retries": retries,
        "yaw": opt.yaw,
        "profiles_sha256": hashes,
        "params_order": ["xyz_m", "mass_ratio", "friction", "rotation_rad"],
        "digits": FINGERS,
        "percentiles": [5, 50, 95],
        "params": params,
        "summary": summary,
        "paired_vs_economy": changes,
        "trials": trials,
    }
    opt.out.mkdir(exist_ok=True, parents=True)
    fn = opt.out / (kind + ("_yaw" if opt.yaw else "_paired") + ".json")
    fn.write_text(json.dumps(result, separators=(",", ":")) + "\n")
    print(
        fn,
        {
            k: (
                r["passed"],
                round(r["positive_work_j"][1], 3),
                round(r["travel_rad"][1], 2),
            )
            for k, r in summary.items()
        },
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["apple", "ball"])
    p.add_argument("--seed", type=int, default=938473)
    p.add_argument("--n", type=int, default=512)
    p.add_argument("--jobs", type=int, default=12)
    p.add_argument("--policies", choices=POLICIES, nargs="+", default=POLICIES)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--yaw", action="store_true")
    opt = p.parse_args()
    if (
        "economy" not in opt.policies
        or min(opt.jobs, opt.n) < 1
        or len(opt.policies) != len(set(opt.policies))
    ):
        p.error("Include economy once and use positive counts")
    run(opt)
