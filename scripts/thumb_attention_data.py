"""Offline counterfactual labels for the Wave 01 local observation policy."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import thumb_once
import thumb_spin
import thumb_trials
from thumb_once_camera import Camera, exposure

# Independent seeds, equal weight per condition. Keep 0.25 ms for transfer tests.
GROUPS = (
    ("light", 1),
    ("draft", 1),
    ("material", 1),
    ("mix", 1),
    ("light", 2),
    ("draft", 2),
)
SCALE = 10**9


def cases(base, n, groups=GROUPS):
    for i in range(n):
        for k, (group, sub) in enumerate(groups):
            yield group, base + 1000 * k + i, sub


@lru_cache
def commands(action):
    grip = thumb_once.load()[0][action]
    u = thumb_spin.commands("refined", grip=grip)
    return np.rint(u * SCALE).astype(np.int32)


def sample(case):
    group, seed, sub = case
    spec = ("refined", group, seed, sub, -1)
    one, t = thumb_trials.trial(spec, True, targets=commands(1) / SCALE)
    three = thumb_trials.trial(spec, targets=commands(3) / SCALE)
    joints = t["q"][301 * sub : 351 * sub : sub, :5]
    return one["passed"], three["passed"], joints, t["q"][350 * sub]


def collect(out, n, jobs):
    out.mkdir(parents=True, exist_ok=True)
    assert np.array_equal(commands(1)[:360], commands(3)[:360])
    rule = thumb_once.load()[1]["C"]
    with ProcessPoolExecutor(jobs) as pool:
        batch = list(cases(1200000, n))
        results = pool.map(sample, batch)
        cam = Camera()
        try:
            with (out / "dev.csv").open("w", newline="") as f:
                writer = csv.writer(f, lineterminator="\n")
                writer.writerow(
                    [
                        "group",
                        "seed",
                        "substeps",
                        "pass1",
                        "pass3",
                        "C",
                        "passC",
                        "x",
                        "y",
                    ]
                    + [f"s{j}_{t}" for t in range(310, 351, 10) for j in range(5)]
                )
                for i, ((g, s, b), (a, d, q, snapshot)) in enumerate(
                    zip(batch, results, strict=True)
                ):
                    obs = thumb_once.features(exposure(cam, snapshot, s))
                    branch = thumb_once.choose(rule, obs)
                    pc = {1: a, 3: d}.get(branch)
                    if pc is None:
                        pc = thumb_trials.trial(
                            ("refined", g, s, b, -1), targets=commands(0) / SCALE
                        )["passed"]
                    writer.writerow(
                        [
                            g,
                            s,
                            b,
                            a,
                            d,
                            branch,
                            pc,
                            *(obs[:2] if obs is not None else ("", "")),
                            *average_features(encoders(q, s)),
                        ]
                    )
                    if i % 300 == 0:
                        f.flush()
                        print(i, flush=True)
        finally:
            cam.renderer.close()


def average_features(q):
    # Integer window sums in urad, non-overlapping 10 ms windows.
    return q.reshape(5, 10, 5).sum(axis=1).ravel()


def encoders(q, seed, noise=50, quantum=100):
    rng = np.random.default_rng([5719, seed])
    return (
        np.rint((q * 1e6 + rng.normal(0, noise, q.shape)) / quantum).astype(np.int32)
        * quantum
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--count", default=480, type=int)
    p.add_argument("--jobs", default=15, type=int)
    args = p.parse_args()
    collect(args.out, args.count, args.jobs)
