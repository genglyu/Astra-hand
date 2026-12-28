"""A fixed, unfiltered stress distribution for diagonally placed corner pens."""

import argparse
import json
from pathlib import Path

import numpy as np
from pen_protocol import dump
from pick_check import cases
from pick_world import OUT, X_BOUNDS, Y_BOUND

SEED = 39102737
PAIRS = 48
TASK_SEED = 39103019
TASK_GRIP = 39103020
TASK_PAIRS = 24


def corner_cases(seed=SEED, pairs=PAIRS):
    # Independent of controller outputs, collisions, IK and visibility.
    rng = np.random.default_rng(seed)
    rows = cases(seed, {"rim": pairs})
    for i in range(0, len(rows), 2):
        side = int(rng.choice([-1, 1]))
        a = side * rng.uniform(1.00, 1.26)
        if rng.integers(2):
            a -= side * np.pi
        reach = 0.065 * np.abs([np.cos(a), np.sin(a)]) + 0.0075
        margin = rng.uniform([0, 0], [0.025, 0.012])
        x, y = np.array([X_BOUNDS[1], Y_BOUND]) - reach - margin
        for row in rows[i : i + 2]:
            row.update(group="corner", xy=[float(x), float(side * y)], yaw=float(a))
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=OUT / "corners/cases.json")
    p.add_argument(
        "--full-task",
        action="store_true",
        help="Fresh paired inputs for transfer and spin",
    )
    opt = p.parse_args()
    file = opt.out
    file.parent.mkdir(parents=True, exist_ok=True)
    rows = corner_cases(TASK_SEED, TASK_PAIRS) if opt.full_task else corner_cases()
    if file.exists():
        if not opt.full_task or json.loads(file.read_text()) != rows:
            raise FileExistsError(file)
    else:
        dump(file, rows)
