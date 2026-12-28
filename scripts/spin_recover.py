"""Mine many one-cycle perturbations and choose a small set with complementary corrections."""

import argparse
from time import monotonic

import numpy as np
from spin import HIGH, LOW, PERIOD, SCALE
from spin_adapt import FOLDER, Lab, config, grid, step
from spin_bank import state


def candidate(net, count, rng):
    base = net["steer"]
    live = np.flatnonzero(np.ptp(base, axis=(0, 1)) > 1.0e-8)
    x = np.arange(0, PERIOD, 2)
    trials = list(base)
    while len(trials) < count:
        j = rng.choice([0, 0, 0, 1, 3, 6, 9, 9, 12, 13, 13])
        u = base[j].copy()
        if rng.random() < 0.3:
            u = base[0] + (u - base[0]) * rng.uniform(-0.75, 1.0)
        k = rng.choice(
            live, size=min(len(live), rng.choice([1, 1, 2, 2, 3, 5, 9])), replace=False
        )
        mid = rng.uniform(52.0, 421.0)
        w = (
            np.sin(
                np.pi * np.clip(0.5 + (x - mid) / rng.uniform(100.0, 500.0), 0.0, 1.0)
            )
            ** 2
        )
        w *= np.minimum(1.0, np.minimum(x, PERIOD - x) / 35.0)
        magnitude = rng.choice([0.18, 0.38, 0.64, 0.85, 1.0, 1.5])
        u[:, k] += w[:, None] * rng.normal(size=len(k)) * SCALE[k] * magnitude
        trials.append(np.clip(u, LOW, HIGH))
    return np.array(trials)


def labels(lab, z, ids, moves):
    ii, jj = np.indices([len(ids), len(moves)]).reshape(2, -1)
    results = []
    x = z["x"]
    env = z["env"]
    for k in range(0, len(ii), lab.chunk * 5):
        sel = slice(k, k + lab.chunk * 5)
        idx = ids[ii[sel]]
        y, _qs, info = step(lab, x[idx], env[idx], moves[jj[sel]])
        results.append(np.concatenate((info, state(y)), axis=1))
    return np.vstack(results).reshape(len(ids), len(moves), -1)


def costs(r, g, goal=None):
    h = r[..., 9:]
    default = [6.8, 142.65, 0.132] if g == 2 else [7.25, 151.9, 0.08]
    gx, gz, ga = default if goal is None else goal
    terms = np.stack(
        [(h[..., 0] - gx) / 2.0, (h[..., 2] - gz) / 1.2, (h[..., 5] - ga) / 0.11],
        axis=-1,
    )
    metric = np.log1p(np.sum(terms**2, axis=-1))
    return (
        0.95 * metric
        + 3.2 * (1.0 - r[..., 0])
        + 4.2 * np.maximum(0.17 - r[..., 2], 0.0)
        + 1.7 * np.maximum(0.0, r[..., 5] - 0.045)
        + 2.4 * np.maximum(0.0, r[..., 6] - 0.92)
        + 4.0 * np.maximum(0.0, r[..., 7] - 0.92)
    ).clip(0.0, 10.0)


def pick(s, g, num):
    v = costs(s, g)
    keep = [0, 1, 9, 13]
    while len(keep) < num:
        d = v[:, keep].min(1)
        gain = np.mean(np.minimum(2.0, np.maximum(0.0, d[:, None] - v)), axis=0)
        gain[keep] = -1
        keep.append(int(gain.argmax()))
    return keep


def search(lab, net, o):
    tic = monotonic()
    rng = np.random.default_rng(o.seed)
    file = FOLDER / f"pool{o.g}_{o.source}.npz"
    z = dict(np.load(file))
    p = state(z["x"])
    center = 142 if o.g == 2 else 152
    known = (
        (abs(p[:, 0] - 7) < 7.0)
        & (abs(p[:, 2] - center) < 5.0)
        & (abs(p[:, 5] - 0.06) < 0.40)
    )
    mu = z["grid"][z["env"], 1]
    support = np.flatnonzero(known)
    prob = np.where(mu[support] > 0.71, 2.8, 1.0) * (1 + 0.85 * (z["t"][support] < 3))
    ids = rng.choice(
        support, size=o.train + o.sample, p=prob / prob.sum(), replace=False
    )
    cand = candidate(net, o.candidate, rng)
    first = ids[: o.sample]
    s = labels(lab, z, first, cand)
    best = pick(s, o.g, o.keep)
    print("selected", round(monotonic() - tic, 1), best, flush=True)
    c = costs(s, o.g)
    print(
        "quality",
        np.min(c[:, [0, 1, 9, 13]], axis=1).mean(),
        np.min(c[:, best], axis=1).mean(),
        np.min(c, axis=1).mean(),
        flush=True,
    )
    path = FOLDER / f"recovery{o.g}_{o.seed}.npz"
    np.savez_compressed(path, ids=first, moves=cand, stats=s, chosen=best)
    subset = ids[o.sample :]
    rows = []
    for k in range(0, len(subset), 200):
        take = subset[k : k + 200]
        rows.append(labels(lab, z, take, cand[best]))
        print("labels", round(monotonic() - tic, 1), k + len(take), flush=True)
    scores = np.concatenate([s[:, best], *rows])
    np.savez_compressed(
        path.with_name(f"fit{o.g}_{o.seed}.npz"),
        ids=ids,
        moves=cand[best],
        stats=scores,
        chosen=best,
        q=z["q"][ids],
        x=z["x"][ids],
        mu=mu[ids],
        who=z["who"][ids],
        t=z["t"][ids],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k, v in {
        "n": 300,
        "jobs": 12,
        "g": 2,
        "candidate": 208,
        "keep": 16,
        "train": 1800,
        "sample": 144,
        "source": 204738,
        "seed": 261753,
    }.items():
        p.add_argument("--" + k, type=int, default=v)
    o = p.parse_args()
    net = dict(np.load(config(o.g)))
    lab = Lab(o.jobs)
    try:
        grid(lab)
        search(lab, net, o)
    finally:
        lab.pool.close()
