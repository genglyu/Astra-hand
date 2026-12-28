"""Select a terminal motor sequence without using the held-out physical tests."""

import argparse
import time
from pathlib import Path

import numpy as np
from poker_eval import SPEED, coords
from poker_play import occlusion
from poker_robust import CACHE, PRE, Lab, read, start
from poker_select import variants


def batch(a, s, r, first):
    t = round(0.001 / float(a["dt"]))
    p = s[:, (650 - first) * t - 1 :: t * 4]
    end = s[:, -500 * t :: t * 4]
    q = p[..., 1:37]
    gap, behind = occlusion(q, a["eye"], a["size"])
    margin = gap.min(1)
    depth = behind.min(1)
    dev = np.degrees(np.arccos(np.clip(coords(end)[1][..., 2, 2], -1.0, 1.0)))
    tilt = abs(dev - 92).max(1)
    drift = (
        np.linalg.norm(
            np.ptp(end[:, :, [23, 24, 25, 30, 31, 32]], axis=1).reshape(-1, 2, 3),
            axis=2,
        ).max(1)
        * 1.0e3
    )
    contact = r[:, -500 * t :, [1, 7, 10, 13]]
    frac = (contact > 0.005).mean(1).min(1)
    speed = (np.max(np.abs(s[:, :, 37:59]), axis=1) / SPEED).max(1)
    overlap = -r[:, :, 0].min(1) * 1000.0
    between = -r[:, :, -1].min(1) * 1000.0
    force = r[:, :, 1:19:3].max((1, 2))
    ordered = np.ones(len(s), dtype=bool)
    if first <= 330:
        ticks = np.arange(len(s[0]))
        red = np.where(r[:, :, 4] > 0.005, ticks, -1).max(1)
        black = np.where(r[:, :, 13] > 0.005, ticks, len(ticks)).min(1)
        ordered = (red < black) & (black < len(ticks))
    hold = (
        ordered
        & (frac > 0.95)
        & (tilt < 12.0)
        & (drift < 1.5)
        & (speed < 1.0)
        & (overlap < 0.50)
        & (between < 0.24)
    )
    success = hold & (margin > 0.0) & (depth >= 0.0)
    return np.column_stack(
        [
            success,
            hold,
            margin,
            depth,
            dev[:, -1],
            tilt,
            drift,
            speed,
            overlap,
            between,
            force,
        ]
    )


def evaluate(lab, a, x, cmd, first):
    sc = []
    for i in range(0, len(x), lab.chunk):
        s, r = lab.roll(x[i : i + lab.chunk], cmd[first // 2 :])
        sc.append(batch(a, s, r, first))
    return np.vstack(sc)


def fast(a):
    lab = Lab(a, 1)
    try:
        return evaluate(lab, a, start(a, np.zeros((1, 2))), a["cmd"], 0)[0]
    finally:
        lab.lab.close()


def select(paths, jobs, n, seed, limit):
    tic = time.monotonic()
    rng = np.random.default_rng(seed)
    a = read(paths[0])
    moves = np.unique(np.vstack([variants(p) for p in paths]), axis=0)
    lo = np.flatnonzero(np.ptp(moves, axis=0).max(1) > 1.0e-10)
    first = int(lo[0]) * 2 if len(lo) else PRE
    lab = Lab(a, jobs)
    x = lab.advance(
        start(a, np.vstack([np.zeros(2), rng.uniform(-0.2, 0.2, (n, 2))])),
        moves[0, : first // 2],
    )
    try:
        scores = []
        for i in range(0, len(moves), lab.chunk):
            s, r = lab.roll(x[0], moves[i : i + lab.chunk, first // 2 :])
            scores.append(batch(a, s, r, first))
        nominal = np.vstack(scores)
        ids = np.flatnonzero((nominal[:, 0] > 0.5) & (nominal[:, 2] > 0.18))
        print("feasible", len(ids), "/", len(moves), flush=True)
        trials = []
        for j in ids:
            score = evaluate(lab, a, x[1 : limit + 1], moves[j], first)
            print(
                j,
                round(time.monotonic() - tic, 1),
                score[:, :2].sum(0),
                nominal[j].round(2),
                flush=True,
            )
            trials.append(score)
        if not trials:
            raise RuntimeError("Missing candidate")
        raw = np.stack(trials)

        def merit(v, p):
            return (
                1.15 * v[:, 0].mean()
                + 0.12 * v[:, 1].mean()
                + 0.016 * min(2.0, p[2])
                - 0.006 * abs(p[4] - 91.0)
                - 0.04 * p[6]
                - 0.001 * max(p[10] - 20, 0)
            )

        order = np.argsort([-merit(v, p) for v, p in zip(raw, nominal[ids])])[:6]
        print("shortlist", ids[order], flush=True)
        scores = []
        for i in order:
            j = ids[i]
            score = (
                evaluate(lab, a, x[1 + limit :], moves[j], first)
                if n > limit
                else raw[i]
            )
            print(
                "final",
                j,
                round(time.monotonic() - tic, 1),
                score[:, :2].sum(0),
                flush=True,
            )
            scores.append(score)
        order2 = np.argsort([-merit(v, p) for v, p in zip(scores, nominal[ids[order]])])
        keep = ids[order[order2]]
        results = {**a, "cmd": moves[keep[0]]}
        np.savez_compressed(
            CACHE / f"picked{seed}.npz",
            **results,
            moves=moves[keep],
            indices=keep,
            stats=np.array(scores)[order2],
        )
    finally:
        lab.lab.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", type=Path)
    for k, v in {"jobs": 12, "n": 82, "seed": 901980, "limit": 22}.items():
        ap.add_argument("--" + k, default=v, type=type(v))
    select(**vars(ap.parse_args()))
