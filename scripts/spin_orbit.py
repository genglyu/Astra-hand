"""Derive reusable periodic starting points, then evolve all channels under disturbance."""

import argparse
import time
from pathlib import Path

import numpy as np
from hand import ROOT
from spin import (
    BASIS,
    CACHE,
    FE,
    FWD,
    PERIOD,
    POLE,
    SCALE,
    components,
    cycle,
    placement,
)
from spin_train import START, Lab, score


def bootstrap(g, w):
    # Map the oscillatory *example* from the earlier short demo to all three placements.
    # Its absolute joint indices never mask the optimizer or the final policy.
    _q, b = placement(g)
    p = np.zeros((5, 22))
    p[0] = b
    cols = (FE[g : g + 2, None] + np.arange(3)).ravel()
    if w < 3:
        s0 = np.load(START)["p"][w]
        source = (FE[w : w + 2, None] + np.arange(3)).ravel()
        p[:, cols] = s0[:, source]
        p[0, cols] += b[cols] - placement(w)[1][source]
    else:
        with np.load(ROOT / "outputs/v3/weighted.npz") as src:
            u = src["ctrl"]
        source = (FE[:2, None] + np.arange(3)).ravel()
        t = np.arange(PERIOD // 2) * 2 / PERIOD
        lo, span = [(698, 474), (179, 536), (696, 496)][w - 3]
        sample = u[np.rint(lo + span * t).astype(int)][:, source]
        p[:, cols] = np.linalg.lstsq(BASIS, sample, rcond=None)[0]
        p[0, cols] += b[cols] - placement(0)[1][source]
    return p


def loss(lab, g, x, ctrl, s, r):
    # Short-horizon smooth orbit fit. Avoid relying on the angular winding near a pole.
    nc = ctrl.shape[1] // PERIOD
    a, c, phi, rad = components(s[:, 3::4, 1:30])
    ph0 = components(x[:, 1:30])[2]
    t = np.arange(4, s.shape[1] + 1, 4) / PERIOD
    turns = np.unwrap(phi - ph0[:, None], axis=1) / (2 * np.pi)
    err = np.abs(turns - t)
    low = rad.reshape(len(s), nc, -1).min(2)
    rc = rad.reshape(len(s), nc, -1).mean(2)
    angle = 0.46
    gt = POLE * np.cos(angle) + np.sin(angle) * (
        FWD * np.cos(t[:, None] * 2 * np.pi)
        - [0.0, 1.0, 0.0] * np.sin(t[:, None] * 2 * np.pi)
    )
    anchor = components(placement(g)[0])[1] + np.array([-0.005, 0, -0.005])
    c0 = anchor + [0.010, 0, -0.003] * (1.0 - np.cos(t[:, None] * 2 * np.pi)) * 0.86
    sq = np.sum((a - gt) ** 2 * 24 + ((c - c0) * [120, 185, 154]) ** 2, axis=-1)
    sample = sq[:, PERIOD // 4 - 1 :: PERIOD // 4]
    pos = c[:, PERIOD // 4 - 1 :: PERIOD // 4]
    drift = np.linalg.norm(pos - pos[:, 0:1], axis=2) * 1000
    deep = -1.0e3 * r[:, :, 0].min(1)
    from spin import SPEED

    speed = (np.abs(s[:, :, 30:52]).max(1) / SPEED).max(1)
    touch = (r[:, :, 1] > 0.01).mean(1)
    diff = np.maximum(0.0, -np.diff(turns, axis=1)).sum(1) / nc
    quality = (
        np.log1p(sq).mean(1) * 0.55
        + 0.18 * np.log1p(sample).mean(1)
        + 0.3 * np.log1p((drift / 2.5) ** 2).mean(1)
        + 0.16 * np.log1p((drift[:, -1] / 3.0) ** 2)
        + 1.1 * np.minimum(err, 0.65).mean(1)
        + 0.65 * np.minimum(err[:, -1], 0.75)
        + 0.9 * diff
        + 2.0 * np.maximum(0, 0.27 - low).mean(1)
        + 0.7 * np.maximum(0.0, 0.22 - low.min(1))
        + 1.1 * np.maximum(0.0, 0.37 - rc).mean(1)
        + 2.5 * np.maximum(0, speed - 0.94)
        + 1.2 * np.maximum(0, deep - 0.86)
        + 1.9 * np.maximum(0.0, 0.965 - touch)
    )
    return np.column_stack(
        [
            quality,
            turns[:, -1],
            low.min(1),
            rc.mean(1),
            speed,
            touch,
            deep,
            drift[:, -1],
        ]
    )


def evaluate(lab, g, p, scenes, n):
    x, ms = scenes
    u = cycle(p)
    i, j = np.indices((len(p), len(ms))).reshape(2, -1)
    stats = []
    for pos in range(0, len(j), lab.chunk):
        a, b = i[pos : pos + lab.chunk], j[pos : pos + lab.chunk]
        ctrl = np.tile(u[a], (1, n, 1))
        s, r = lab.pool.rollout([ms[k] for k in b], lab.ds, x[b], ctrl)
        stats.append(loss(lab, g, x[b], ctrl, s, r))
    return np.concatenate(stats).reshape(len(p), len(ms), -1)


def generate(lab, g, w, opt):
    import cma

    seed = opt.seed + g + 10 * w
    tic = time.monotonic()
    p0 = bootstrap(g, w)
    base = SCALE * np.where(np.ptp(p0[1:], 0) > 0.01, 1.0, 0.10)
    es = cma.CMAEvolutionStrategy(
        np.zeros(p0.size), opt.sigma, {"seed": seed, "popsize": opt.pop, "verbose": -9}
    )
    hist = []
    elite = p0
    for it in range(opt.gens):
        z = np.array(es.ask())
        p = p0 + z.reshape((-1, 5, 22)) * base
        allp = np.concatenate((p, elite[None]))
        frac = it / opt.gens
        n, k = (
            (2, 1)
            if frac < 0.23
            else ((3, 2) if frac < 0.50 else ((4, 3) if frac < 0.79 else (6, 4)))
        )
        scenes = lab.start(g, k, seed + it, True)
        data = evaluate(lab, g, allp, scenes, n)
        y = data[:, :, 0]
        # A noisy comparison with the same states inside each generation.
        fit = 0.75 * y.mean(1) + 0.25 * y.max(1)
        order = fit.argsort()
        elite = allp[order[0]].copy()
        hist.append(elite)
        es.tell(z, fit[:-1])
        if it % 20 == 0 or it == opt.gens - 1:
            print(
                "Orbit",
                g,
                w,
                it,
                round(time.monotonic() - tic, 1),
                round(es.sigma, 4),
                data[order[0]].mean(0).round(3),
                flush=True,
            )
            np.savez_compressed(opt.out / f"g{g}w{w}.npz", hist=hist)
    pool = np.unique(np.vstack([hist[::8], hist[-4:], p0[None]]), axis=0)
    stats = lab.batch(g, pool, lab.start(g, 18, seed + 12384), 8)
    order = score(stats, 0.12).argsort()
    print("SUMMARY", g, w, stats[order[0]].mean(0).round(3), flush=True)
    np.savez_compressed(
        opt.out / f"g{g}w{w}.npz",
        hist=hist,
        p=pool[order],
        stats=stats[order],
        seed=seed,
    )


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("--gaps", type=int, nargs="+", default=[1, 2, 0])
    arg.add_argument("--warm", type=int, nargs="+", default=[0, 3, 4])
    arg.add_argument("--jobs", type=int, default=9)
    arg.add_argument("--gens", type=int, default=180)
    arg.add_argument("--pop", type=int, default=18)
    arg.add_argument("--seed", type=int, default=1982)
    arg.add_argument("--sigma", type=float, default=0.255)
    arg.add_argument("--out", type=Path, default=CACHE / "orbit")
    opt = arg.parse_args()
    opt.out.mkdir(parents=True, exist_ok=True)
    lab = Lab(opt.jobs)
    try:
        for w in opt.warm:
            for g in opt.gaps:
                generate(lab, g, w, opt)
    finally:
        lab.pool.close()
