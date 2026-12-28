"""Paired trials under continuous perturbations, a fixed camera, and no contact observation."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import argparse
import hashlib
import json
import multiprocessing as mp
from time import monotonic

import numpy as np
from spin import CACHE, DIR, cases
from spin_run import Engine, config

CHALLENGES = ("fixed", "clock", "clear", "edge", "mixed", "lost", "blur")


def setup(g, camera, feedback=False):
    global sim, adaptive, ref
    from multiprocessing.util import Finalize

    with np.load(config(g)) as f:
        ref = dict(f)
    adaptive = ref
    if feedback:
        from spin_stop import PATH

        adaptive = dict(np.load(PATH))
        ref["brake"] = adaptive["brake"].copy()
    sim = Engine(adaptive, vision=camera)
    Finalize(sim, sim.close, exitpriority=10)


def trial(args):
    i, row, horizon, name, seed = args
    mode = name if name in ("fixed", "clock") else "camera"
    sim.net = ref if name == "rule" else adaptive
    scene = "clear" if mode != "camera" or name == "rule" else name
    r, _d = sim.run(row, horizon, mode, scene, seed, save_frames=False, early=True)
    return (
        i,
        name,
        r["valid_turns"],
        int(r["passed"]),
        r["corrections"],
        r.get("failure", np.full(6, np.nan)),
    )


def paths(g, feedback):
    if feedback:
        from spin_stop import PATH

        return CACHE / "bench_feedback", PATH
    return CACHE / "bench", config(g)


def batch(g, items, num, horizon, seed, jobs, feedback=False):
    scenes = cases(num, seed)
    runs = [
        (i, row, horizon, key, seed + 4000 + i)
        for i, row in enumerate(scenes)
        for key in items
    ]
    camera = not set(items).issubset({"fixed", "clock"})
    dest, model = paths(g, feedback)
    dest.mkdir(parents=True, exist_ok=True)
    data = np.full((len(items), num, 9), np.nan)
    begin = monotonic()
    sig = hashlib.sha256(model.read_bytes()).hexdigest()
    print("Evaluating", g, horizon, len(runs), items, flush=True)
    with mp.get_context("spawn").Pool(
        jobs, initializer=setup, initargs=(g, camera, feedback)
    ) as pool:
        for count, (i, name, hits, ok, correct, fault) in enumerate(
            pool.imap_unordered(trial, runs)
        ):
            j = items.index(name)
            data[j, i] = [hits, ok, correct, *fault]
            if (count + 1) % 32 == 0:
                print(
                    g,
                    count + 1,
                    round(monotonic() - begin, 1),
                    np.nanmean(data[:, :, :2], axis=1).round(3).ravel(),
                    flush=True,
                )
    for key, raw in zip(items, data):
        np.savez_compressed(
            dest / f"{g}_{horizon}_{key}.npz",
            measurements=raw,
            cases=scenes,
            seed=seed,
            sha256=sig,
        )
        print(
            g,
            horizon,
            key,
            num,
            "mean",
            raw[:, 0].mean(),
            "finished",
            raw[:, 1].sum(),
            flush=True,
        )


def report(g, horizon, items, feedback=False):
    dest, model = paths(g, feedback)
    data = {}
    for name in items:
        with np.load(dest / f"{g}_{horizon}_{name}.npz") as f:
            assert f["sha256"].item() == hashlib.sha256(model.read_bytes()).hexdigest()
            if not data:
                cases = f["cases"]
                seed = int(f["seed"])
                sha = f["sha256"].item()
            np.testing.assert_array_equal(cases, f["cases"])
            data[name] = f["measurements"]
    summary = {
        "g": g,
        "seed": seed,
        "n": len(cases),
        "horizon": horizon,
        "sha256": sha,
        "measurements": {},
    }
    summary["columns"] = [
        "valid_turns",
        "passed",
        "updates",
        "failed_turn",
        "min_projection",
        "mean_projection",
        "speed_ratio",
        "penetration_mm",
        "contact_pct",
    ]
    rng = np.random.default_rng(seed + 113)
    for name, a in data.items():
        hits = a[:, 0]
        assert np.all(np.isfinite(a[:, :3]))
        result = {
            "survival": [
                int(np.count_nonzero(hits >= k)) for k in range(1, horizon + 1)
            ],
            "completed_and_held": int(a[:, 1].sum()),
            "average_turns": float(hits.mean()),
            "median_turns": float(np.median(hits)),
            "updates_pct": float(
                100.0 * a[:, 2].sum() / max(1, np.minimum(hits, horizon - 1).sum())
            ),
        }
        if "clock" in data and name != "clock":
            delta = hits - data["clock"][:, 0]
            result["mean_vs_clock"] = float(delta.mean())
            result["paired_bootstrap_95"] = np.percentile(
                rng.choice(delta, (10000, len(hits))).mean(1), [2.5, 97.5]
            ).tolist()
            result["win_tie_loss"] = [
                int(np.sum(f)) for f in (delta > 0.0, delta == 0.0, delta < 0.0)
            ]
        summary["measurements"][name] = result
    DIR.mkdir(exist_ok=True, parents=True)
    path = DIR / f"trials_{g}_{horizon}"
    if feedback:
        path = DIR / "feedback_trials"
        summary["common_brake"] = True
        summary["reference_sha256"] = hashlib.sha256(config(g).read_bytes()).hexdigest()
        summary["comparisons"] = {}
        for name in ("rule", "clock", "fixed"):
            if name not in data or "clear" not in data:
                continue
            delta = data["clear"][:, :2] - data[name][:, :2]
            means = rng.choice(delta, (10000, len(cases)), axis=0).mean(1)
            summary["comparisons"][name] = {
                "mean_difference": delta.mean(0).tolist(),
                "paired_percentiles": np.percentile(
                    means, [2.5, 97.5], axis=0
                ).T.tolist(),
            }
    path.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    np.savez_compressed(path.with_suffix(".npz"), cases=cases, **data)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--g", type=int, choices=[0, 2], default=2)
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--horizon", type=int)
    ap.add_argument("--seed", type=int, default=913706)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--items", nargs="+", choices=CHALLENGES, default=list(CHALLENGES))
    ap.add_argument("--feedback", action="store_true")
    ap.add_argument("--report", action="store_true")
    opt = ap.parse_args()
    horizon = opt.horizon or (100 if opt.g == 2 else 16)
    if opt.feedback:
        if opt.g != 2:
            ap.error("Feedback policy is for placement 2")
        opt.items = ["rule", *opt.items]
    if opt.report:
        report(opt.g, horizon, opt.items, opt.feedback)
    else:
        batch(opt.g, opt.items, opt.n, horizon, opt.seed, opt.jobs, opt.feedback)
