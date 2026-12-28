"""Evaluate one-window command memory on fresh paired RGB occlusion sequences."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import argparse
import json
import multiprocessing as mp
from multiprocessing.util import Finalize
from time import monotonic

import numpy as np
from spin import CACHE, DIR, cases
from spin_run import Engine
from spin_stop import PATH


def init():
    global engine
    engine = Engine(dict(np.load(PATH)))
    Finalize(engine, engine.close, exitpriority=10)


def pair(item):
    row, n, seed = item
    outcomes = []
    for retain in [False, True]:
        r, _ = engine.run(row, n, "camera", "mixed", seed, early=True, retain=retain)
        outcomes.append([r["valid_turns"], r["passed"], r["corrections"]])
    return outcomes


def run(n, horizon, seed, jobs, trial):
    tic = monotonic()
    rows = cases(n, seed)
    args = [(row, horizon, seed + i + 4000) for i, row in enumerate(rows)]
    values = []
    with mp.get_context("spawn").Pool(jobs, initializer=init) as pool:
        for i, p in enumerate(pool.imap(pair, args)):
            values.append(p)
            if (i + 1) % 4 == 0:
                print(
                    i + 1,
                    round(monotonic() - tic, 1),
                    np.asarray(values)[:, :, :2].mean(0).round(3).ravel(),
                    flush=True,
                )
    data = np.array(values)
    delta = data[:, 1, :2] - data[:, 0, :2]
    means = (
        np.random.default_rng(seed + 14)
        .choice(delta, (10000, len(delta)), axis=0)
        .mean(1)
    )
    result = {
        "n": n,
        "horizon": horizon,
        "seed": seed,
        "average_turns": data[:, :, 0].mean(0).tolist(),
        "completed": data[:, :, 1].sum(0).astype(int).tolist(),
        "means": delta.mean(0).tolist(),
        "paired_95": np.percentile(means, [2.5, 97.5], axis=0).T.tolist(),
    }
    path = CACHE if trial else DIR
    np.savez_compressed(
        path / "memory.npz",
        cases=rows,
        stats=data,
        conditions=["clock_fallback", "retain_once"],
        columns=["valid_turns", "passed", "corrections"],
    )
    (path / "memory.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k, v in {"n": 128, "horizon": 100, "seed": 518437, "jobs": 3}.items():
        ap.add_argument("--" + k, type=type(v), default=v)
    ap.add_argument("--trial", action="store_true")
    run(**vars(ap.parse_args()))
