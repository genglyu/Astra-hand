"""Learn an actual release-time shift using independent development trajectories."""

import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from sklearn.tree import DecisionTreeRegressor
from thumb_attention_stats import read
from thumb_probe import choose_pulse, command, model
from thumb_probe_data import split
from thumb_probe_trials import Sense
from thumb_timing_data import SCALE, write_csv
from thumb_timing_fit import pack
from thumb_trials import trial


@lru_cache
def shifted(pulse, delay):
    u = command(pulse).copy()
    if delay:
        u[110 + delay : 370] = u[110 : 370 - delay]
        u[110 : 110 + delay] = u[109]
    return u


def physical(load, b):
    force = load[110 * b : 180 * b, 1]
    steps = np.flatnonzero(force > 0.005)
    return {
        "release_ms": 110 + (steps[-1] + 1) / b if len(steps) else None,
        "impulse_mNs": round(force.sum() / b, 6),
    }


def branch(job):
    (g, s, b, mode), a, delay = job
    sensor = Sense(s, mode, model()["ref"])
    r, tr = trial(
        ("refined", g, s, b, -1), True, targets=shifted(a, delay) / SCALE, servo=sensor
    )
    return {
        "seed": s,
        "pulse": a,
        "delay": delay,
        "passed": r["passed"],
        **physical(tr["load"], b),
    }


def fit(folder):
    x = np.load(folder / "launch0.npz")["x"]
    work = split("dev", 32) + split("val", 12)
    n = 32 * 24
    pulse = [choose_pulse(model()["launch"], row) for row in x]
    data = read(folder / "shifts.csv")
    assert [(int(r["seed"]), int(r["pulse"]), int(r["delay"])) for r in data] == [
        (c[1], a, t) for c, a in zip(work, pulse, strict=True) for t in (1, 2)
    ]
    y0 = np.array(
        [[int(r["passed"]) for r in read(folder / f"launch{a}.csv")] for a in range(6)]
    ).T[np.arange(len(work)), pulse]
    y = np.column_stack((y0, np.array([int(r["passed"]) for r in data]).reshape(-1, 2)))
    best = None
    for depth in (1, 2, 3, 4):
        for size in (96, 48, 24, 12):
            reg = DecisionTreeRegressor(
                max_depth=depth, min_samples_leaf=size, random_state=551
            ).fit(x[:n], y[:n] - y[:n].mean(1, keepdims=True))
            act = reg.predict(x).argmax(1)
            if len(set(act)) < 2:
                continue
            score = (y[np.arange(n, len(y)), act[n:]].sum(), -reg.get_n_leaves())
            if best is None or score > best[0]:
                best = score, pack(reg), act, depth, size
    score, tree, act, depth, size = best
    print(
        "validation fixed delays",
        y[n:].sum(0),
        "adaptive",
        score,
        depth,
        size,
        np.bincount(act[n:]),
        tree[tree[:, 0] >= 0, :2],
    )
    np.save(folder / "delay.npy", tree)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    if "--fit" not in sys.argv:
        x = np.load(folder / "launch0.npz")["x"]
        work = split("dev", 32) + split("val", 12)
        jobs = [
            (c, choose_pulse(model()["launch"], row), t)
            for c, row in zip(work, x, strict=True)
            for t in (1, 2)
        ]
        with ProcessPoolExecutor(6) as pool:
            write_csv(folder / "shifts.csv", list(pool.map(branch, jobs)))
    fit(folder)
