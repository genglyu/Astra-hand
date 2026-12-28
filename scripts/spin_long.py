"""Select a switching rule on predicted pose using the survival of continuous multi-cycle runs."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
from spin import SPEED, components
from spin_bank import LAGS, project, reset
from spin_camera import decide, switch
from spin_train import Lab


def trial(lab, net, rules, n, nc, seed, noise=0.24):
    g = int(net["g"])
    x, env, poses = reset(lab, g, n, seed)
    s, _ = lab.pool.rollout(
        [lab.env[j] for j in env], lab.ds, x, net["entry"].repeat(2, 0)
    )
    ix, case = np.indices((len(rules), n)).reshape(2, -1)
    x = s[case, -1].copy()
    poses = s[case[:, None], -1 - LAGS, 1:30].copy()
    env = env[case]
    hits = np.ones((len(rules), n))
    quality = np.zeros_like(hits)
    draws = np.zeros((len(rules), len(net["steer"])), int)
    rng = np.random.default_rng(seed + 3321)
    for k in range(1, nc):
        if not len(x):
            break
        pix = project(poses)
        pix += (
            rng.normal(size=(n, 3, 1, 2))[case] * noise * 0.7
            + rng.normal(size=(n, 3, 2, 2))[case] * noise
        )
        pix[rng.random((n, 3))[case] < 0.045] = np.nan
        _sel, valid, pose = decide(net, pix)
        action = switch(pose, rules[ix])
        action = np.where(valid.sum(1) >= 2, action, int(net["steerfallback"]))
        np.add.at(draws, (ix, action), 1)
        keep = []
        newx = []
        newq = []
        scores = []
        for j in range(0, len(ix), lab.chunk):
            ids = np.arange(j, min(j + lab.chunk, len(ix)))
            ctrl = net["steer"][action[ids]].repeat(2, 1)
            s, r = lab.pool.rollout(
                [lab.env[a] for a in env[ids]], lab.ds, x[ids], ctrl
            )
            _a, c, phi, rad = components(s[:, 3::4, 1:30])
            turn = np.unwrap(phi, axis=1)[:, -1] / (2 * np.pi)
            depth = -r[:, :, 0].min(1) * 1e3
            speed = (np.max(np.abs(s[:, :, 30:52]), axis=1) / SPEED).max(1)
            touch = (r[:, :, 1] > 0.005).mean(1)
            passed = (
                (abs(turn - 1.0) < 0.125)
                & (rad.min(1) > 0.08)
                & (rad.mean(1) > 0.29)
                & (touch > 0.9)
                & (speed < 1.0)
                & (depth < 1.3)
            )
            comfort = np.clip((rad.min(1) - 0.105) * 10.0, -0.45, 1.0) + 0.25 * np.clip(
                (rad.mean(1) - 0.34) * 7.0, -0.4, 1.0
            )
            com = c[:, -1] * 1000
            health = (
                comfort
                - 0.03 * np.abs(com[:, 0] - 7.0)
                - 0.04 * np.abs(com[:, 2] - (152 if g == 0 else 143))
            )
            scores.append(health.clip(-1.0, 1.2))
            keep.append(passed)
            newx.append(s[:, -1].copy())
            newq.append(s[:, -1 - LAGS, 1:30].copy())
        ok = np.concatenate(keep)
        quality[ix, case] += np.concatenate(scores) / nc
        ix, case = ix[ok], case[ok]
        hits[ix, case] += 1
        env = env[ok]
        x = np.vstack(newx)[ok]
        poses = np.vstack(newq)[ok]
    merit = 0.55 * hits / nc + 0.3 * (hits == nc) + 0.15 * quality
    return merit.mean(1) * 0.89 + merit[:, 0] * 0.11, hits, quality, draws


def seeds(g, rng):
    z = 152 if g == 0 else 143
    if g == 0:
        blend = [
            (a, b, c, 0.17, 0.0, z, 0.0, h, 40.0, 1)
            for a, c, h in [
                (3, 0, 0),
                (3, 9, 0),
                (12, 0, 0),
                (1, 0, 0),
                (5, 0, 0),
                (3, 9, 7),
                (12, 9, 7),
            ]
            for b in [0.045, 0.13]
        ]
    else:
        blend = [
            (a, b, c, 0.19, 0.0, z, 0.0, h, k, 1)
            for a, c, h in [
                (3, 13, 13),
                (9, 13, 13),
                (13, 13, 13),
                (3, 12, 0),
                (3, 4, 0),
                (3, 2, 13),
                (9, 2, 13),
            ]
            for b, k in [(0.0, 9.0), (0.1, 8.0)]
        ]
    return np.array(blend)


def train(lab, net, folder, opt):
    tic = monotonic()
    rng = np.random.default_rng(opt.seed)
    g = int(net["g"])
    pool = seeds(g, rng)
    elite = []
    parents = pool[:4].copy()
    for i in range(opt.rounds):
        if i:
            pool = np.tile(parents, (5, 1))
            for j, p in enumerate(pool[4:]):
                if j < 8 or j >= 12:
                    p[[1, 3, 4, 6, 8]] += (
                        rng.normal(size=5)
                        * np.array([0.06, 0.064, 0.032, 0.046, 1.5])
                        * rng.choice([0.4, 1.0, 1.8])
                    )
                    p[8] = min(p[8], 12.5)
                    if p[3] < p[1]:
                        p[1], p[3] = p[3], p[1]
                if j >= 8:
                    ix = rng.choice([0, 2, 7, 9])
                    p[ix] = (
                        rng.integers(len(net["steer"]))
                        if rng.random() < 0.54
                        else parents[rng.integers(4), rng.choice([0, 2, 7, 9])]
                    )
        nc = min(36, 20 + 2 * i)
        score, hits, q, choices = trial(lab, net, pool, opt.n, nc, opt.seed + i + 1004)
        _, unique = np.unique(pool[score.argsort()[::-1]], axis=0, return_index=True)
        pick = score.argsort()[::-1][np.sort(unique)[:4]]
        parents = pool[pick].copy()
        elite.extend(parents[:2])
        best = pick[0]
        np.savez_compressed(
            folder / "searching.npz",
            elite=elite,
            pool=pool,
            hits=hits,
            score=score,
            choices=choices,
        )
        print(
            i,
            round(monotonic() - tic, 1),
            score[best].round(3),
            hits[best].mean().round(2),
            (hits[best] == nc).sum(),
            hits[best, 0],
            parents[0].round(3),
            choices[best],
            flush=True,
        )
    pool = np.unique([*elite, *parents], axis=0)
    score, hits, q, choices = trial(lab, net, pool, 40, 54, opt.seed + 8034)
    order = score.argsort()[::-1]
    np.savez_compressed(
        folder / "switch.npz",
        rules=pool[order],
        hits=hits[order],
        quality=q[order],
        score=score[order],
        choices=choices[order],
    )
    print(
        "best",
        pool[order[0]],
        "passes",
        (hits[order[:5]] == 54).sum(1),
        "nominal",
        hits[order[:5], 0],
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("path", type=Path)
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--fallback", type=int)
    ap.add_argument("--seed", type=int, default=79421)
    opt = ap.parse_args()
    net = dict(np.load(opt.path))
    if opt.fallback is not None:
        net["steerfallback"] = opt.fallback
    lab = Lab(opt.jobs)
    try:
        train(lab, net, opt.path.parent, opt)
    finally:
        lab.pool.close()
