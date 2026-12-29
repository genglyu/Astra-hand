"""Supervise one-look scheduling with matched catches and real MuJoCo exposures."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from thumb_attention_data import GROUPS, SCALE, commands
from thumb_attention_trials import camera
from thumb_once import choose, features, load
from thumb_once_camera import exposure
from thumb_timing import ACTIONS, DECISION, TIMES
from thumb_timing_servo import Servo
from thumb_trials import trial

MODES = ("clean", "mild", "both", "walk")


@lru_cache
def targets(a):
    if a in (0, 1, 3):
        return commands(a)
    if a not in ACTIONS:
        raise ValueError(a)
    d = a - 100
    u = commands(1).copy()
    u[360 + d :] = u[360:-d]
    return u


def cases(split):
    n, base = {"dev": (96, 2000000), "test": (48, 2100000)}[split]
    for i in range(n):
        for j, mode in enumerate(MODES):
            for k, (g, b) in enumerate(GROUPS):
                yield g, base + (6 * j + k) * 1000 + i, b, mode


def visual(q, seed):
    x = features(exposure(camera(), q, seed))
    return [None] * 4 if x is None else x.tolist()


def simulate(case, a, keep=False, inner=True):
    g, s, b, mode = case
    sensor = Servo(s, mode, inner)
    r = trial(("refined", g, s, b, -1), keep, targets=targets(a) / SCALE, servo=sensor)
    if keep:
        row, path = r
        return {**row, "mode": mode, "action": a}, path["q"][::b], sensor.encoder
    return {**r, "mode": mode, "action": a}


def sample(case):
    _, s, _, _ = case
    r, q, enc = simulate(case, 1, True)
    obs = [visual(q[t], s) for t in TIMES]
    c = choose(load()[1]["C"], obs[-2] if obs[-2][0] is not None else None)
    # Old C uses the original catch for an invalid frame.
    rows = [r]
    if c == 0:
        rows.append(simulate(case, 0))
    return rows, obs, enc[: DECISION + 1, :13], q[list(TIMES)], c


def alt(job):
    case, a = job
    row, q, _ = simulate(case, a, True)
    return row, q[list(TIMES)]


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def collect(folder, split, jobs, images):
    folder.mkdir(parents=True, exist_ok=True)
    assert all(
        np.array_equal(targets(a)[:DECISION], targets(1)[:DECISION])
        for a in (*ACTIONS, 0)
    )
    work = list(cases(split))
    rows = []
    frames = []
    snapshots = []
    history = []
    with ProcessPoolExecutor(jobs) as pool:
        if images:
            for i, (rr, obs, enc, q, c) in enumerate(pool.map(sample, work)):
                rows.extend(rr)
                frames.append(
                    {
                        "group": rr[0]["group"],
                        "seed": rr[0]["seed"],
                        "substeps": rr[0]["substeps"],
                        "mode": rr[0]["mode"],
                        "C": c,
                        **{
                            f"{k}{t}": v
                            for t, values in zip(TIMES, obs, strict=True)
                            for k, v in zip(
                                ("x", "y", "ax", "size"), values, strict=True
                            )
                        },
                    }
                )
                snapshots.append(q)
                history.append(enc)
                if i % 200 == 0:
                    print(split, "images", i, flush=True)
            write_csv(folder / "frames.csv", frames)
            np.save(folder / "encoder.npy", np.stack(history))
            np.save(folder / "snapshots.npy", np.stack(snapshots))
            write_csv(folder / "base.csv", rows)
        else:
            todo = [(case, a) for case in work for a in ACTIONS[1:]]
            for i, (r, q) in enumerate(pool.map(alt, todo)):
                if i % len(ACTIONS[1:]) == 0:
                    snapshots.append(q)
                else:
                    np.testing.assert_array_equal(q, snapshots[-1])
                rows.append(r)
                if i % 600 == 0:
                    print(split, "actions", i, flush=True)
            np.save(folder / "alt.npy", np.stack(snapshots))
            write_csv(folder / "alternatives.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("split", choices=["dev", "test"])
    p.add_argument("--images", action="store_true")
    p.add_argument("--jobs", type=int, default=6)
    args = p.parse_args()
    collect(args.folder, args.split, args.jobs, args.images)
