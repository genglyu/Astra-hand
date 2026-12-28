"""Paired out-of-sample evaluation of raw 10-turn policies, before visual correction."""

import argparse
import json
from pathlib import Path

import numpy as np
from spin import CACHE, DIR, PLACEMENTS, ROOT, cases, cycle, digits
from spin_train import COL_NAMES, NORM, WEIGHTS, Lab

DRIVES = ROOT / "controls/spin_drives.npz"


def collect(path):
    pool = []
    for g in range(3):
        pair = []
        for key in ("0", "0.9"):
            with np.load(path / f"drive{g}_{key}.npz") as z:
                assert (
                    float(z["coef"]) == float(key)
                    and int(z["pop"]) == 20
                    and int(z["n"]) == 50
                )
                pair.append(z["p"][0])
        pool.append(pair)
    np.savez_compressed(DRIVES, p=pool, penalty=[0.0, 0.9])


def means(x):
    return (
        {k: float(x[:, j].mean()) for j, k in enumerate(COL_NAMES) if j >= 11}
        if len(x)
        else None
    )


def score(opt):
    if opt.collect:
        collect(opt.source)
    with np.load(DRIVES) as f:
        p = f["p"]
    lab = Lab(opt.jobs)
    try:
        results = {}
        raw = []
        for g in range(3):
            scenes = lab.start(g, opt.n, opt.seed, nominal=False)
            s = lab.batch(g, p[g], scenes, 10)
            rows = cases(opt.n, opt.seed)
            for row, m in zip(rows, scenes[1]):
                row[5] = m.body("pen").mass[0] * 1e3
                row[6] = m.geom("barrel").friction[0]
            raw.append(s)
            joint = np.all(s[:, :, 1] > 0.5, axis=0)
            v = {"both": int(joint.sum())}
            for j, k in enumerate(("free", "penalty")):
                ok = s[j, :, 1] > 0.5
                v[k] = {
                    "passed": int(ok.sum()),
                    "periodic_fingers": digits(cycle(p[g, j])),
                    "all": means(s[j]),
                    "passed_means": means(s[j, ok]),
                    "common_means": means(s[j, joint]),
                }
            if joint.any():
                delta = s[1, joint, 11:] - s[0, joint, 11:]
                idx = np.random.default_rng(opt.seed + 1).integers(
                    0, len(delta), (10000, len(delta))
                )
                v["paired_95_delta"] = {
                    k: ci.tolist()
                    for k, ci in zip(
                        COL_NAMES[11:],
                        np.percentile(delta[idx].mean(1), [2.5, 97.5], axis=0).T,
                    )
                }
            results[PLACEMENTS[g]] = v
            print(g, v, flush=True)
        summary = {
            "n": opt.n,
            "seed": opt.seed,
            "turns": 10,
            "penalties": [0.0, 0.9],
            "weights": WEIGHTS.tolist(),
            "norms": NORM.tolist(),
            "results": results,
        }
        DIR.mkdir(exist_ok=True, parents=True)
        (DIR / "effort.json").write_text(json.dumps(summary, indent=2) + "\n")
        np.savez_compressed(
            DIR / "effort.npz", p=p, rows=rows, stats=raw, columns=COL_NAMES
        )
    finally:
        lab.pool.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--source", type=Path, default=CACHE / "compare")
    ap.add_argument("--seed", type=int, default=291375)
    ap.add_argument("--n", type=int, default=128)
    score(ap.parse_args())
