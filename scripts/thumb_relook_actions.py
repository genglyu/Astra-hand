"""Post-release interventions. Applied only to joint commands, never to the pen."""

import argparse
from pathlib import Path

import numpy as np
from thumb_pause import PHOTO, RETURN, plan
from thumb_pause_data import SHIFTS
from thumb_relook_data import EARLY, LATENCY, branch, jobs, pool
from thumb_relook_fast import Fork

SCAN = (
    [("base", 0, 0)]
    + [("flick", 0, x) for x in (-3, -1.5, -0.7, 0, 0.7, 1.5, 3)]
    + [("thumb", axis, x) for axis in (0, 1, 2, 3, 4) for x in (-40, -16, 16, 40)]
)

BANK = [SCAN[i] for i in (0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 13, 14, 21, 22, 24, 27)]


def apply(z, action, reply):
    kind, j, x = action
    start = reply + EARLY + LATENCY
    launch = reply + RETURN
    if kind == "base":
        return z
    z = z.copy()
    if kind == "flick":
        z[launch : launch + 33, 6] = plan(True, 10, x)[-1040:-1007, 6]
    elif kind == "thumb":
        t = np.arange(launch - start) / (launch - start)
        z[start:launch, j] += x * 0.001 * np.sin(2 * np.pi * t)
    else:
        raise ValueError(action)
    return z


KEYS = (
    "ok",
    "restored",
    "safe",
    "ready",
    "turn",
    "solo",
    "stable",
    "passed",
    "bounds",
    "dist_mm",
    "tilt_deg",
    "error_mrad",
    "degrees",
    "coast_deg",
    "depth_mm",
    "speed_ratio",
)


def batch(job):
    case, a, actions = job
    _seed, _group, _mode, _sub, delay, _eta = case
    hold = branch(case)
    shift = SHIFTS[a]
    z = plan(hold, delay, shift)
    reply = PHOTO + delay
    fork = Fork(case, z, reply + EARLY + LATENCY if hold else len(z) - 1040)
    rows = []
    for act in actions if hold else actions[:1]:
        cmd = apply(z, act, reply)
        result = fork.evaluate(cmd, hold, shift)
        rows.append([result[k] for k in KEYS])
    if not hold:
        rows = rows * len(actions)
    return rows


def collect(folder, split, actions, j, tag=""):
    items = jobs(split)
    choices = np.load(folder / f"{split}_pixels.npz")["choices"]
    with pool(j) as workers:
        rows = []
        for i, r in enumerate(
            workers.map(
                batch, [(c, a, actions) for c, a in zip(items, choices, strict=True)]
            )
        ):
            rows.append(r)
            if i % 80 == 0:
                print(split, i, flush=True)
    y = np.array(rows)
    np.savez_compressed(
        folder / f"{split}{tag}_scores.npz",
        scores=y,
        keys=KEYS,
        seed=[c[0] for c in items],
    )
    return y


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("splits", nargs="+")
    p.add_argument("--jobs", type=int, default=8)
    a = p.parse_args()
    for split in a.splits:
        collect(a.folder, split, SCAN if split == "pilot" else BANK, a.jobs)
