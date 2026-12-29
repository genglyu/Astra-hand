"""Search pre-launch thumb motions. Candidate scores are measured, never fed to the hand."""

import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from thumb_inspect_data import MODES, action
from thumb_probe_trials import Sense
from thumb_timing_data import write_csv
from thumb_trials import trial

GRID = [(0, 0, 0)] + [
    (j, w, z) for j in range(5) for w in (0, 1) for z in (-60, -35, -15, 15, 35, 60)
]
COUPLED = [(x, y) for x in (-30, -50, -70, -90) for y in (20, 40, 60, 80)]
LABELS = ("passed", "safe", "turn", "solo", "stable")


@lru_cache
def motion(k, a):
    u = action(0, a).copy()
    t = np.arange(70) / 70
    if k >= len(GRID):
        x, y = COUPLED[k - len(GRID)]
        u[30:100, 0] += x * 0.001 * np.sin(2 * np.pi * t)
        u[30:100, 3] += y * 0.001 * np.sin(2 * np.pi * t)
        return u
    j, w, z = GRID[k]
    u[30:100, j] += (
        z * 0.001 * (np.sin(np.pi * t) ** 2 if w == 0 else np.sin(2 * np.pi * t))
    )
    return u


@lru_cache
def reference(k):
    q = trial(("refined", "still", 0, 1, -1), True, targets=motion(k, 0))[1]["q"]
    return q[:110, :22] * 1e6


def sample(job):
    seed, k, a = job
    sensor = Sense(seed, MODES[seed % 4], reference(k), stress="start")
    r, tr = trial(
        ("refined", "mix", seed, 1, -1), True, targets=motion(k, a), servo=sensor
    )
    q = tr["q"]
    y = q[110, 23] * 1000
    row = {
        "seed": seed,
        "move": k,
        "launch": a,
        **{x: r[x] for x in LABELS},
        "y_mm": y,
        "rel_mm": y - tr["pivot"][110, 1] * 1000,
        "vy": tr["v"][109, 23] * 1000,
        "support_ms": int((tr["load"][30:110, 0] > 0.005).sum()),
        "peak_n": tr["load"][30:110, 0].max(),
        "travel_mrad": 1000 * abs(np.diff(q[30:111, :5], axis=0)).sum(),
    }
    e = sensor.estimate
    early = np.r_[
        e.force[4:20].max(),
        np.argmax(e.force[4:20]),
        e.force[10:30].mean(),
        e.force[20:30].mean(),
        e.delta[:30, :13].mean(0),
    ]
    late = np.r_[e.pre(), e.force[30:110].reshape(8, 10).mean(1)]
    return row, early, late, q[[19, 90]]


def high(folder):
    grid = np.genfromtxt(folder / "grid.csv", names=True, delimiter=",")
    seeds = [int(r["seed"]) for r in grid if r["move"] == 0 and r["y_mm"] > 15.8]
    work = [
        (s, k, a)
        for k in range(len(GRID), len(GRID) + len(COUPLED))
        for s in seeds
        for a in range(3)
    ]
    with ProcessPoolExecutor(6) as pool:
        rows = [x[0] for x in pool.map(sample, work)]
    write_csv(folder / "high.csv", rows)


def screen(folder):
    rows = []
    with ProcessPoolExecutor(14) as pool:
        for k in range(len(GRID)):
            data = list(pool.map(sample, [(5500000 + i, k, 0) for i in range(32)]))
            results = [x[0] for x in data]
            rows += results
            print(
                k,
                GRID[k],
                *[sum(r[f] for r in results) for f in ("passed", "safe")],
                flush=True,
            )
    write_csv(folder / "grid.csv", rows)


if __name__ == "__main__":
    (high if "--high" in sys.argv else screen)(Path(sys.argv[1]))
