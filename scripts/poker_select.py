"""Rank intermediate traces with independent offsets, discarded before the final benchmark."""

import argparse
from pathlib import Path

import numpy as np
from poker_robust import CACHE, PRE, PRIOR, Lab, performance, rank, read, start


def variants(path):
    a = read(path)
    with np.load(path) as f:
        if "history" not in f:
            return a["cmd"][None]
        block = f["history"]
        lo, hi = int(f["lo"]), int(f["hi"])
    u = np.tile(a["cmd"], (len(block), 1, 1))
    u[:, lo:hi] = block
    if hi >= (PRE + 334) // 2 and not path.stem.startswith("transfer"):
        u[:, hi:] = block[:, [-1]]
    return u


def screen(paths, seed, n, jobs, length):
    ref = read(PRIOR)
    lab = Lab(ref, jobs)
    rng = np.random.default_rng(seed)
    x = start(ref, np.vstack([np.zeros(2), rng.uniform(-0.20, 0.20, (n - 1, 2))]))
    moves = np.unique(np.vstack([variants(p) for p in paths]), axis=0)
    change = (np.max(np.ptp(moves, axis=0), axis=1) > 1.0e-10).nonzero()[0]
    lo = change[0] if len(change) else PRE // 2
    hi = (length + PRE) // 2
    try:
        x = lab.advance(x, moves[0, :lo])
        raw = lab.evaluate(x, moves[:, lo:hi], performance, None)
        cost = rank(raw)
        rank_raw = cost - 1.55 * raw[:, :, 1].mean(1) + 0.8 * (1.0 - raw[:, 0, 1])
        out = rank_raw.argsort()
        for j in out[:6]:
            print(j, *raw[j, :, :3].sum(0).round(2), raw[j, 0].round(2), flush=True)
        scene = {**ref, "cmd": moves[out[0]]}
        np.savez_compressed(
            CACHE / f"choice{seed}.npz", **scene, moves=moves[out], stats=raw[out]
        )
    finally:
        lab.lab.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", type=Path)
    for k, v in {"seed": 9338, "n": 26, "jobs": 9, "length": 578}.items():
        ap.add_argument("--" + k, type=type(v), default=v)
    screen(**vars(ap.parse_args()))
