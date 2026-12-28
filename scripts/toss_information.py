"""New placements with a fixed pre-catch time window. No contact oracle."""

import argparse
import json

import numpy as np
from flight_estimator import measure
from hand import ROOT
from pen_lab import BASE
from toss_eval import GRAVITY, Palm, scenarios
from toss_id import JOINTS, METHODS, TIMES, coarse, features, predict
from toss_lab import SHIFT, SIDE
from toss_policy import LENS, PRE, from_image

DEST = BASE / "toss_information"


def one(engine, net, est, z, x, seed, high):
    row, d = engine.run(net, z, x, seed, estimate=False, retain=True)
    images = dict(zip(TIMES[:3], d["rgb"], strict=True))
    window = np.arange(50, 111, 10)
    for t in window:
        if t not in images:
            images[t] = engine.rig.image(
                d["qpos"][PRE + t], SIDE, shift=SHIFT, dense=True
            )[0]
    measured = np.full((len(window), 6), np.nan)
    for i, t in enumerate(window):
        fit = measure(images[t], LENS)
        if fit is not None:
            measured[i] = fit
    valid = np.isfinite(measured).all(1)
    c = coarse(window, measured, GRAVITY)
    p = np.stack([from_image(images[t]) for t in TIMES])[None]
    # Reproduce the exact encoder samples used to issue the two actuator blocks.
    rng = np.random.default_rng(seed)
    bias = rng.normal(0.0, 0.00025, 22)
    jitter = rng.normal(0.0, 0.00045, (6, 22))
    jitter[[1, 4]] = jitter[[4, 1]]
    enc = (d["qpos"][PRE + JOINTS, :22] + bias + jitter)[None]
    values = {}
    for method in METHODS:
        raw = features(method, p, enc, float(high))
        values[method] = float(predict(est, method, raw)[0])
    # Check in hindsight whether the fixed window contained contact. Never
    # reject a result based on this flag.
    return {
        "retrieved": row["retrieved"],
        "angle": row["axis_degrees"],
        "home": row.get("home", False),
        "seen": int(valid.sum()),
        "free_window": bool(d["free"][PRE + window - 1].all()),
        "physical": None if c is None else c[0],
        "evidence": None if c is None else c[1],
        "visual_valid": np.isfinite(p[0]).all((1, 2)).tolist(),
        **values,
    }


def stats(rows):
    report = {}
    for tag, select in [
        ("all", lambda x: True),
        ("opposite", lambda x: x["group"] == "opposite"),
        ("mixed", lambda x: x["group"] == "mixed"),
        ("stress", lambda x: x["group"] == "stress"),
    ]:
        data = [d for d in rows if select(d)]
        out = report[tag] = {
            "count": len(data),
            "retrieved": sum(r["retrieved"] for r in data),
            "free": sum(r["free_window"] for r in data),
            "home": sum(r["home"] for r in data),
        }
        for method in ("physical", "threshold", *METHODS):
            key = "physical" if method == "threshold" else method
            valid = [
                r
                for r in data
                if r[key] is not None
                and (method != "threshold" or r["evidence"] >= 2.5)
            ]
            err = np.array([abs(r[key] - r["z"][1]) for r in valid])
            out[method] = {
                "available": len(valid),
                "correct": sum(r[key] * r["z"][1] > 0 for r in valid),
                "correct_home": sum(
                    r[key] * r["z"][1] > 0 and r["home"] for r in valid
                ),
                "correct_retrieved": sum(
                    r[key] * r["z"][1] > 0 and r["retrieved"] for r in valid
                ),
                "median_mm": float(np.median(err)) if len(err) else None,
                "mae_mm": float(np.mean(err)) if len(err) else None,
            }
    return report


def run(n, seed, home=False, probe=False):
    suffix_id = "_home" if home else "_probe" if probe else ""
    DEST.mkdir(parents=True, exist_ok=True)
    learner = dict(np.load(ROOT / f"models/pen_toss{suffix_id}_id.npz"))
    test = Palm()
    try:
        for high, suffix in enumerate((suffix_id,) if suffix_id else ("", "_high")):
            net = dict(np.load(ROOT / f"models/pen_toss{suffix}.npz"))
            rows = []
            for g, i, z, x, s in scenarios(n, seed):
                state = one(test, net, learner, z, x, s, high)
                rows.append({"group": g, "pair": i, "z": z, **state})
            results = stats(rows)
            print(high, results["all"], flush=True)
            (DEST / f"score{suffix}.json").write_text(
                json.dumps(
                    {
                        "seed": seed,
                        "pairs_per_condition": n,
                        "result": results,
                        "examples": rows,
                    },
                    indent=2,
                    allow_nan=False,
                )
                + "\n"
            )
    finally:
        test.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pairs", type=int, default=64)
    ap.add_argument("--seed", type=int, default=7185325)
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--home", action="store_true")
    group.add_argument("--probe", action="store_true")
    opt = ap.parse_args()
    run(opt.pairs, opt.seed, opt.home, opt.probe)
