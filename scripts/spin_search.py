"""Matched five-finger policy search. Every joint has five independent Fourier coefficients."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
from hand import ROOT
from spin import CACHE, GROUPS, SCALE, cycle, digits, placement
from spin_train import COL_NAMES, Lab, effort

BANK = ROOT / "controls/spin_bank.npz"


def collect():
    # A common initializer for the two arms. Each grip gets the same number of exemplars.
    data = []
    for g in range(3):
        profiles = []
        for src in [
            f"training/{g}_0.npz",
            f"training/{g}_0.68.npz",
            f"orbit/g{g}w0.npz",
        ]:
            with np.load(CACHE / src) as f:
                profiles.extend(f["p"][:3])
        data.append(profiles)
    np.savez_compressed(BANK, initial=np.array(data), frequency_hz=1000.0 / 480.0)


def prior(g):
    with np.load(BANK) as bank:
        seeds = bank["initial"][g]
    rest = placement(g)[1]
    pool = []
    for p in seeds:
        pool.append(p)
        for sl in GROUPS:
            trial = p.copy()
            trial[0, sl] = rest[sl]
            trial[1:, sl] = 0.0
            pool.append(trial)
        for v in (0.02, 0.055, 0.12):
            trial = p.copy()
            for sl in GROUPS:
                if np.max(np.abs(trial[1:, sl])) <= v:
                    trial[1:, sl] = 0.0
                    trial[0, sl] = rest[sl]
            pool.append(trial)
    return np.array(pool)


def population(g, parents, num, rng, scale):
    out = list(parents)
    rest = placement(g)[1]
    while len(out) < num:
        p = parents[len(out) % len(parents)].copy()
        play = np.where(np.any(p[1:] != 0.0, axis=0))[0]
        u = rng.uniform()
        sl = GROUPS[rng.integers(5)]
        if u < 0.145:
            if rng.random() < 0.5 and len(play):
                sl = rng.choice(play)
            p[1:, sl] = 0.0
            if rng.random() < 0.68:
                p[0, sl] = rest[sl]
        elif u < 0.25:
            # Allow large offsets and reopening of a previously inactive finger.
            std = rng.choice([0.02, 0.12, 0.4, 1.3])
            p[:, sl] += rng.normal(size=p[:, sl].shape) * SCALE[sl] * std
        elif u < 0.33:
            p[1:, sl] *= rng.uniform(0.76, 0.999)
        elif len(play):
            # Active joints get more attempts, all joints retain a nonzero selection probability.
            if rng.uniform() < 0.1:
                play = np.arange(22)
            ids = rng.choice(
                play, size=min(len(play), rng.choice([1, 1, 2, 4, 8])), replace=False
            )
            width = rng.choice([0.008, 0.016, 0.034, 0.065, 0.13, 0.24]) * scale
            v = rng.normal(size=(5, len(ids))) * width * SCALE[ids]
            if rng.random() < 0.23:
                v[1:] = 0
            if rng.random() < 0.38:
                p[1:, ids] *= rng.uniform(0.89, 1.0)
            p[:, ids] += v
        out.append(p)
    return np.array(out)


def loss(s, penalty):
    # Do not credit a low-cost failure. Reward margin from singularity, low slip and smooth rotation.
    task = (
        (1.0 - s[:, :, 1])
        + 0.21 * np.minimum(s[:, :, 0], 3.0)
        + 0.36 * np.maximum(0.16 - s[:, :, 3], 0.0)
    )
    task += 0.6 * np.maximum(0.0, s[:, :, 5] - 0.08) + 0.44 * np.maximum(
        0.0, s[:, :, 7] - 0.89
    )
    e = effort(s)
    cost = np.where(s[:, :, 1] > 0.5, e, np.maximum(e, 1.0))
    obj = task + penalty * cost
    return obj.mean(1) * 0.88 + obj[:, 0] * 0.12


def train(lab, opt, g):
    t0 = monotonic()
    seed = opt.seed + g * 50000
    seeds = prior(g)
    scenes = lab.start(g, 5, seed)
    init = lab.batch(g, seeds, scenes, 4)
    tie = lab.start(g, 15, seed + 4895)
    top = np.unique(
        np.concatenate([np.argsort(loss(init, coef))[:12] for coef in opt.penalties])
    )
    vals = lab.batch(g, seeds[top], tie, 7)
    print(
        "screen", g, round(monotonic() - t0, 1), vals[:, :, 1].sum(1).max(), flush=True
    )
    np.savez_compressed(
        opt.out / f"screen{g}.npz", init=init, p=seeds, top=top, vals=vals
    )
    for coef in opt.penalties:
        rng = np.random.default_rng(seed + 3)
        elite = seeds[top[loss(vals, coef).argsort()[:4]]]
        hall = elite.copy()
        best = [elite[0].copy()]
        log = []
        for k in range(opt.rounds):
            frac = k / opt.rounds
            p = population(g, elite, opt.pop, rng, 1.0 - frac * 0.65)
            scenes = lab.start(g, 5 if frac < 0.56 else 7, seed + k + 200)
            stats = lab.batch(g, p, scenes, 4 if frac < 0.56 else 6)
            order = loss(stats, coef).argsort()
            _, unique = np.unique(p[order], axis=0, return_index=True)
            elite = p[order[np.sort(unique)[:4]]]
            best.append(elite[0].copy())
            log.append(stats[order[0]].mean(0))
            if (k + 1) % 10 == 0:
                pool = np.concatenate([hall, best[-10:]])
                v = lab.batch(g, pool, tie, 7)
                ids = loss(v, coef).argsort()
                _, uq = np.unique(pool[ids], axis=0, return_index=True)
                hall = pool[ids[np.sort(uq)[:4]]]
                elite = hall.copy()
                print(
                    "explore",
                    g,
                    coef,
                    k,
                    round(monotonic() - t0, 1),
                    digits(cycle(hall[0])),
                    v[ids[0]][:, [1, 3, 11, 12]].mean(0).round(3),
                    flush=True,
                )
        final = np.unique(np.concatenate([hall, elite, best[::5]]), axis=0)
        s = lab.batch(g, final, lab.start(g, opt.validation, seed + 12654), 10)
        idx = loss(s, coef).argsort()
        np.savez_compressed(
            opt.out / f"drive{g}_{coef:g}.npz",
            p=final[idx],
            stats=s[idx],
            log=log,
            best=best,
            columns=COL_NAMES,
            coef=coef,
            seed=seed,
            pop=opt.pop,
            n=opt.rounds,
        )
        print(
            "outcome",
            g,
            coef,
            round(monotonic() - t0, 1),
            digits(cycle(final[idx[0]])),
            s[idx[0]].mean(0).round(3),
            flush=True,
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--rounds", type=int, default=50)
    ap.add_argument("--pop", type=int, default=20)
    ap.add_argument("--validation", type=int, default=40)
    ap.add_argument("--seed", type=int, default=37019)
    ap.add_argument("--gaps", type=int, nargs="+", default=[0, 2, 1])
    ap.add_argument("--penalties", type=float, nargs="+", default=[0.90, 0.0])
    ap.add_argument("--out", type=Path, default=CACHE / "compare")
    ap.add_argument("--collect", action="store_true")
    opt = ap.parse_args()
    if opt.collect:
        collect()
    opt.out.mkdir(parents=True, exist_ok=True)
    lab = Lab(opt.jobs)
    try:
        for g in opt.gaps:
            train(lab, opt, g)
    finally:
        lab.pool.close()
