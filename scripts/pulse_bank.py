"""Training distribution of complete revolutions under separately randomized actuators."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
from hand import ROOT
from pass_lab import held_out
from pen_lab import WORK
from pulse_lab import Fixture, batch, domain, retry, start

FIELDS = (
    "x",
    "command",
    "hardware",
    "z",
    "mult",
    "gravity",
    "soft",
    "fifo",
    "bias",
    "repeat",
    "origin",
    "total",
    "d",
    "images",
    "previous",
    "fast",
    "old",
    "id",
    "live",
)


def select(a, i):
    return {k: v[i] for k, v in a.items()}


def concatenate(items):
    return {k: np.concatenate([a[k] for a in items]) for k in items[0]}


def varied(data, rng):
    base = domain(data, rng, "random")
    n = len(data["x"])
    # No correlation between actuator gain, time constant, or camera error.
    typ = rng.random(n)
    base["soft"] = np.where(
        typ < 0.24,
        0.003,
        np.where(
            typ > 0.64, rng.uniform(0.004, 0.00443, n), rng.uniform(0.0029, 0.0042, n)
        ),
    )
    return base


def build(lab, net, data, rng, repeats=2):
    blocks = []
    stage = start(varied(data, rng), net)

    def save(a, k, target):
        if not 1 <= k <= 5:
            return
        close = abs(a["total"] - (k - 1)) < 0.245
        close &= (
            np.linalg.norm(a["x"][:, 23:26] - [0.011, -0.026, 0.145], axis=1) < 0.037
        )
        if not close.any():
            return
        items = {key: a[key][close] for key in FIELDS}
        items["index"] = np.full(close.sum(), k - 1)
        items["base"] = target[close].copy()
        blocks.append(items)

    for cycle in range(repeats):
        if cycle:
            stage = retry(stage)
        stage, _, _ = batch(lab, net, stage, rng, again=cycle > 0, observe_block=save)
    return concatenate(blocks)


def main(o):
    net = dict(np.load(o.net))
    data = dict(np.load(o.data))
    # Initial T800 handovers have distinct training and holdout ids.
    idx = np.flatnonzero(~held_out(data))
    lab = Fixture(o.jobs)
    rng = np.random.default_rng(o.seed)
    tic = monotonic()
    batches = []
    try:
        for i in range(o.batches):
            draw = rng.choice(idx, o.size, replace=True)
            pool = build(lab, net, select(data, draw), rng, o.repeats)
            batches.append(pool)
            print(i, len(pool["x"]), round(monotonic() - tic, 1), flush=True)
    finally:
        lab.close()
    bank = concatenate(batches)
    np.savez(o.out, **bank)
    print("turns", len(bank["x"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=WORK / "passed.npz")
    p.add_argument("--out", type=Path, default=WORK / "pulse_bank.npz")
    p.add_argument("--net", type=Path, default=ROOT / "models/desk_spin.npz")
    p.add_argument("--seed", type=int, default=2283441)
    p.add_argument("--batches", type=int, default=7)
    p.add_argument("--size", type=int, default=112)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--jobs", type=int, default=14)
    main(p.parse_args())
