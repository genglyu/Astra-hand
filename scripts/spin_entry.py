"""Choose a common first cycle for all comparisons. No scene-dependent sensing at startup."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
from spin import HIGH, LOW
from spin_bank import candidates, reset
from spin_train import Lab, effort


def screen(lab, g, pool, next_move, n, cycles, seed):
    x, e, _ = reset(lab, g, n, seed)
    ids, env = np.indices((len(pool), n)).reshape(2, -1)
    out = []
    for j in range(0, len(ids), lab.chunk):
        i, b = ids[j : j + lab.chunk], env[j : j + lab.chunk]
        ctrl = np.concatenate(
            [pool[i], np.tile(next_move, (len(i), cycles - 1, 1))], axis=1
        )
        s, r = lab.pool.rollout([lab.env[a] for a in e[b]], lab.ds, x[b], ctrl)
        out.append(lab.metrics(g, x[b], s, r, ctrl))
    return np.vstack(out).reshape(len(pool), n, -1)


def objective(s):
    cost = (
        0.7 * (1.0 - s[:, :, 1])
        + 0.22 * s[:, :, 0]
        + 0.11 * effort(s)
        + 2.8 * np.maximum(0, 0.196 - s[:, :, 3])
    )
    return 0.82 * cost.mean(1) + 0.13 * cost[:, 0] + 0.05 * cost.max(1)


def train(lab, net, folder, action, count, seed):
    t0 = monotonic()
    g = int(net["g"])
    p = net["p"]
    follow = net["steer"][action].repeat(2, 0)
    rng = np.random.default_rng(seed)
    parents = [net["entry"].repeat(2, 0)]
    extra = []
    for k in range(count):
        trials = candidates(g, p, 46, rng)
        baseline = net["entry"].repeat(2, 0)
        for j in range(len(trials)):
            trials[j] = np.clip(
                trials[j] + parents[j % len(parents)] - baseline, LOW, HIGH
            )
        trials[: len(parents)] = parents
        s = screen(lab, g, trials, follow, 8, 2, seed + k * 967)
        order = objective(s).argsort()
        _, ix = np.unique(trials[order], axis=0, return_index=True)
        parents = trials[order[np.sort(ix)[:5]]]
        extra.append(parents[0])
        print(
            k,
            round(monotonic() - t0, 1),
            s[order[0]].mean(0)[[1, 3, 4, 7, 8, 11, 12]].round(3),
            flush=True,
        )
    items = np.unique(np.stack([baseline, *parents, *extra]), axis=0)
    s = screen(lab, g, items, follow, 48, 5, seed + 62893)
    order = objective(s).argsort()
    print(
        "entry",
        round(monotonic() - t0, 1),
        "nominal",
        s[order[:6], 0, 1],
        "passed",
        s[order[:6], :, 1].mean(1),
        flush=True,
    )
    np.savez_compressed(
        folder / "entry.npz",
        entry=items[order, ::2],
        stats=s[order],
        action=action,
        seed=seed,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--action", type=int, required=True)
    ap.add_argument("--count", type=int, default=21)
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--seed", type=int, default=4340)
    opt = ap.parse_args()
    lab = Lab(opt.jobs)
    try:
        train(
            lab,
            dict(np.load(opt.folder / "net.npz")),
            opt.folder,
            opt.action,
            opt.count,
            opt.seed,
        )
    finally:
        lab.pool.close()
