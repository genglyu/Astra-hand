"""Independent onset branches on the development split only."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from thumb_probe import PULSES, command
from thumb_probe_trials import Sense, nominal
from thumb_timing_data import SCALE, cases, write_csv
from thumb_trials import trial


def split(kind, n):
    base = {"dev": 4000000, "val": 4100000, "test": 4200000, "stress": 4300000}[kind]
    return [
        (g, s - 2000000 + base, b, mode)
        for g, s, b, mode in cases("dev")
        if s % 1000 < n
    ]


def branch(job):
    (g, s, b, mode), pulse = job
    sensor = Sense(s, mode, nominal(True))
    r = trial(("refined", g, s, b, -1), targets=command(pulse) / SCALE, servo=sensor)
    return (
        {**r, "mode": mode, "pulse": pulse},
        sensor.estimate.pre(),
        sensor.estimate.force,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--jobs", type=int, default=16)
    args = p.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    work = split("dev", 32) + split("val", 12)
    with ProcessPoolExecutor(args.jobs) as pool:
        for a in range(len(PULSES)):
            results = list(pool.map(branch, [(c, a) for c in work]))
            rows, x, z = zip(*results, strict=True)
            write_csv(args.folder / f"launch{a}.csv", rows)
            np.savez(args.folder / f"launch{a}.npz", x=np.array(x), pad=np.array(z))
            print(
                "pulse",
                a,
                [sum(r[k] for r in rows) for k in ["passed", "safe", "solo", "stable"]],
                flush=True,
            )
