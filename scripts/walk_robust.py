"""Re-optimize one transfer at a time on a population of perturbed, unreinitialized coins."""

import argparse
from time import monotonic

import numpy as np
from hand import axis
from trick_eval import TRACK
from tricks import CACHE, LOCAL, local
from walk_train import (
    COUNT,
    FE,
    HIGH,
    LOW,
    PATH,
    PRE,
    SPAN,
    SPLAY,
    WEIGHTS,
    Lab,
    quality,
)


def sample(lab, q, u, n, seed):
    p = np.tile(np.r_[0.0, q, np.zeros(28)], (n, 1))
    p[1:, 23:26] += (
        np.random.default_rng(seed).uniform(-0.2, 0.2, (n - 1, 2)) @ LOCAL[:2] * 0.001
    )
    return lab.roll(p, u[:PRE])[0][:, -1].copy()


def test(s, r, x, u, j, goal):
    m = quality(s, r, j, u)
    c = m[:, 2:5]
    a = axis(x[:, 26:30]) @ LOCAL.T
    b = axis(s[:, -1, 26:30]) @ LOCAL.T
    b *= (-1.0) ** (j + 1)
    sign = 1 if j < 3 else -1
    initial = np.arctan2(a[:, 0] * (-1.0) ** j, a[:, 2] * (-1.0) ** j)
    diff = np.abs(m[:, 5] - np.pi - sign * initial)
    end = np.linalg.norm(c - goal, axis=1)
    tilt = np.linalg.norm(b[:, :2], axis=1)
    cross = sign * (c[:, 0] - local(x[:, 23:26])[:, 0] * 1000.0)
    ok = (
        (cross > 11.25)
        & (diff < 0.345)
        & (b[:, 2] > 0.88)
        & (m[:, 6] > 0.79)
        & (m[:, 8] > 0.84)
        & (m[:, 9] < 37)
        & (m[:, 10] < 1.18)
        & (m[:, 11] < 0.97)
        & (m[:, 12] > 0.76)
        & (end < 6.8)
    )
    if j == 5:
        ok &= np.linalg.norm(c - [-33.0, 32.0, 11.73], axis=1) < 4.1
    loss = (
        0.45 * np.log1p((end / 2.2) ** 2)
        + 0.20 * np.log1p((tilt / 0.11) ** 2)
        + 0.23 * np.minimum(7, m[:, 0])
    )
    loss += (
        0.48 * np.log1p(m[:, 7] / 0.4)
        + 0.84 * (~ok)
        + np.maximum(m[:, 9] - 20, 0) * 0.015
        + 0.6 * np.maximum(0.89 - m[:, 6], 0)
    )
    return np.column_stack(
        [np.minimum(loss, 6.0), ok, end, diff, m[:, 7], m[:, 9], m[:, 12], c]
    )


def pool(lab, x, us, j, goal):
    i, k = np.indices([len(us), len(x)]).reshape(2, -1)
    stats = []
    frames = []
    for t in range(0, len(i), len(lab.ds) * 3):
        a = i[t : t + len(lab.ds) * 3]
        b = k[t : t + len(lab.ds) * 3]
        u = us[a]
        x0 = x[b]
        s, r = lab.roll(x0, u)
        stats.append(test(s, r, x0, u, j, goal))
        frames.append(s[:, -1].copy())
    return (np.vstack(v).reshape(len(us), len(x), -1) for v in (stats, frames))


def rank(stat):
    return (
        stat[:, :, 0].mean(1)
        + 0.14 * stat[:, 0, 0]
        + 0.2 * np.percentile(stat[:, :, 0], 80, axis=1)
        + 0.72 * (1 - stat[:, 0, 1])
    )


def subpop(rng, x, n):
    return x[
        np.r_[
            0, rng.choice(np.arange(1, len(x)), min(n - 1, len(x) - 1), replace=False)
        ]
    ]


def train(lab, opt):
    clock = monotonic()
    with np.load(opt.source) as f:
        q = f["q"]
        u = f["ctrl"]
    rng = np.random.default_rng(opt.seed)
    cmd = u[:PRE].copy()
    x = sample(lab, q, u, opt.n, opt.seed)
    states = x[:1]
    units = u[PRE : PRE + SPAN * COUNT].reshape(COUNT, SPAN, 22)
    goals = []
    for unit in units:
        states = lab.roll(states, unit)[0][:, -1].copy()
        goals.append(local(states[0, 23:26]) * 1e3)
    if opt.resume:
        with np.load(opt.resume) as z:
            x = z["x"]
            cmd = z["ctrl"][: PRE + opt.begin * SPAN]
    for j in range(opt.begin, COUNT):
        goal = goals[j].copy()
        if j == 5:
            goal = np.array([-33.0, 32.0, 11.73])
        ids = np.r_[FE[PATH[j : j + 2]], SPLAY[PATH[j : j + 2]]]
        base = units[j].copy()
        base[:70] += (1.0 - np.arange(1, 36) / 35).repeat(2)[:, None] * (
            cmd[-1] - base[0]
        )
        base = np.clip(base, LOW, HIGH)
        parents = [base]
        hall = [base]
        delta = np.array([0.04, 0.06, 0.031, 0.035])
        for k in range(opt.rounds):
            group = list(parents)
            while len(group) < opt.pop:
                child = parents[len(group) % len(parents)].copy()
                scale = rng.choice([0.025, 0.06, 0.11, 0.23, 0.45, 0.75, 1.4, 2.0]) * (
                    1.0 - k / opt.rounds * 0.5
                )
                du = rng.normal(size=(7, 4)) * delta * scale
                du[0] = 0.0
                if rng.uniform() < 0.82:
                    du[-1] = 0.0
                if rng.uniform() < 0.5:
                    keep = rng.choice(6, rng.integers(1, 4), replace=False) + 1
                    du[~np.isin(np.arange(7), keep)] = 0.0
                if rng.uniform() < 0.4:
                    du[:, rng.choice(4, 2, replace=False)] = 0.0
                child[:, ids] += (WEIGHTS @ du).repeat(2, axis=0)
                group.append(np.clip(child, LOW, HIGH))
            population = np.array(group)
            st, _ = pool(
                lab,
                subpop(rng, x, 9 if k < opt.rounds * 0.7 else 14),
                population,
                j,
                goal,
            )
            order = np.argsort(rank(st))
            parents = population[order[:4]]
            hall.append(parents[0])
            if k % 8 == 7 or k == opt.rounds - 1:
                check = np.unique(np.concatenate([parents, hall[-8:]]), axis=0)
                stats, _ = pool(lab, subpop(rng, x, 26), check, j, goal)
                take = rank(stats).argsort()
                parents = list(check[take[:4]])
                print(
                    "gen",
                    j,
                    k,
                    round(monotonic() - clock, 1),
                    np.round(stats[take[0], :, :7].mean(0), 3),
                    flush=True,
                )
                hall.append(parents[0])
        trials = np.unique(np.concatenate([parents, hall[::5], base[None]]), axis=0)
        st, states = pool(lab, x, trials, j, goal)
        cost = rank(st) + 1.5 * (1 - st[:, :, 1].mean(1))
        i = cost.argmin()
        ok = st[i, :, 1] > 0.5
        print(
            "selected",
            j,
            round(monotonic() - clock, 1),
            len(x),
            ok.sum(),
            st[i, 0].round(3),
            st[i].mean(0).round(3),
            flush=True,
        )
        if not ok[0] or ok.sum() < 3:
            break
        cmd = np.vstack([cmd, trials[i]])
        x = states[i, ok]
        if j == COUNT - 1:
            cmd = np.vstack([cmd, np.tile(cmd[-1], (780, 1))])
        np.savez_compressed(
            CACHE / f"roll{opt.seed}_{j}.npz",
            x=x,
            ctrl=cmd,
            q=q,
            stats=st,
            candidates=trials,
            chosen=i,
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--source", type=str, default=TRACK / "stage_walk.npz")
    ap.add_argument("--seed", type=int, default=7314)
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--pop", type=int, default=17)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--begin", type=int, default=0)
    ap.add_argument("--resume", type=str)
    opt = ap.parse_args()
    lab = Lab("walk", opt.jobs)
    try:
        train(lab, opt)
    finally:
        lab.pool.close()
