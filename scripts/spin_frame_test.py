"""Matched tests of which two of the three delayed exposures are used each turn."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import argparse
import json
import multiprocessing as mp
from time import monotonic

import numpy as np
from spin import DIR, cases
from spin_bench import setup, trial

LAYOUTS = ("clear", "drop_first", "lost", "drop_last")


def run(g, h, n, seed, jobs):
    start = monotonic()
    rows = cases(n, seed)
    tasks = [
        (i, row, h, kind, seed + 4000 + i)
        for i, row in enumerate(rows)
        for kind in LAYOUTS
    ]
    data = np.full((len(LAYOUTS), n, 3), np.nan)
    with mp.get_context("spawn").Pool(
        jobs, initializer=setup, initargs=(g, True)
    ) as pool:
        for j, (i, name, turns, ok, correct, fault) in enumerate(
            pool.imap_unordered(trial, tasks)
        ):
            data[LAYOUTS.index(name), i] = [turns, ok, correct]
            if (j + 1) % 64 == 0:
                print(j + 1, round(monotonic() - start, 2), flush=True)
    rowsout = {}
    for j, name in enumerate(LAYOUTS):
        s = data[j]
        delta = s - data[0]
        gain = delta[np.random.default_rng(seed + 23).integers(0, n, (10000, n))].mean(
            1
        )
        rowsout[name] = {
            "mean_turns": float(s[:, 0].mean()),
            "completed": int(s[:, 1].sum()),
            "updates": int(s[:, 2].sum()),
            "paired_turns_vs_clear": np.percentile(gain[:, 0], [2.5, 97.5]).tolist(),
            "paired_completion_pp": np.percentile(
                100.0 * gain[:, 1], [2.5, 97.5]
            ).tolist(),
        }
    path = DIR / f"windows_{g}"
    np.savez_compressed(
        path.with_suffix(".npz"), cases=rows, stats=data, layouts=LAYOUTS
    )
    result = {"g": g, "horizon": h, "n": n, "seed": seed, "rows": rowsout}
    path.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k, v in {"g": 0, "n": 128, "h": 16, "seed": 607114, "jobs": 3}.items():
        ap.add_argument("--" + k, type=int, default=v)
    run(**vars(ap.parse_args()))
