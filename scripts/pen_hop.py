"""Optional upright-wrist micro-toss before entry. Separate from the main policy."""

import argparse
import time

import numpy as np
import torch
from pen_air import jump
from pen_catch import metrics
from pen_grip import established
from pen_lab import U0, WORK, Batch
from pen_policy import SAMPLE, first_obs, held_obs, motion
from pen_release import seed_actor
from pen_rl import Learner, camera, cycle_score, phase


def init(net):
    u = np.tile(U0, (120, 1))
    t = np.arange(0, 240, 2)
    u[np.ix_(t < 60, [13, 18])] = 0.655
    u[np.ix_((t >= 60) & (t < 100), [13, 18])] = -0.125
    u[(t >= 72) & (t < 110), 14] = -0.034
    u[(t >= 72) & (t < 110), 19] = 0.20
    rows = []
    for mid, width in (
        (15, 28),
        (46, 26),
        (67, 14),
        (83, 15),
        (102, 20),
        (133, 33),
        (178, 48),
    ):
        e = 0.5 + 0.5 * np.cos(np.pi * np.clip((t - mid) / width, -1.0, 1.0))
        for keys, pattern in (
            ([13, 18], [0.55, 0.55]),
            ([13, 18], [0.16, -0.16]),
            ([14, 19], [-0.1, 0.1]),
            ([15, 20], [0.40, 0.40]),
        ):
            v = np.zeros_like(u)
            v[:, keys] = e[:, None] * np.array(pattern)
            rows.append(v)
    net.update(
        grip_base=u,
        grip_basis=np.stack(rows),
        enter_base=net["first_base"],
        enter_basis=net["first_basis"],
    )
    catch = Learner(16, len(rows), 0.0020)
    enter = Learner(35, len(net["enter_basis"]), 0.00135)
    seed_actor(net, enter, "first")
    return catch, enter


def step(lab, net, agents, n, rng, amp, explore, entry):
    z, x, p = established(lab, rng, n, amp)
    memory = np.clip(z[:, 1] + rng.normal(0.0, 0.92, n), -17.8, 17.8)
    unknown = rng.random(n) < 0.47
    memory[unknown] = 0.0

    def enc(q):
        return q + rng.normal(0.0, 0.00052, q.shape)

    first, h = held_obs(net, camera(p, rng), enc(x[:, 1:23]), memory)
    a0 = agents[0].act(h, (0.135 if not entry else 0.075) * explore)
    ids = np.arange(n)
    s, r = lab.rollout(ids, x, motion(net, "grip", a0))
    ready, metrics0 = metrics(s, r, z)
    bonus, ok, caught, stats = jump(s, r, z)
    alive = (stats[:, 0] > 0.08) & (metrics0[:, -3] <= 1.0) & (metrics0[:, -2] < 1.3)
    quality = (
        np.maximum(-4.5, ready)
        + 1.65 * alive
        + 0.65 * np.clip((stats[:, 0] - 0.08) / 0.07, -1.0, 1.0)
    )
    prep = 1.28 * bonus + quality - 0.009 * np.square(a0).sum(1)
    score = prep
    both = ok & alive
    if entry:
        px = camera(s[:, SAMPLE - 1, 1:30], rng, drop=0.04)
        obs = first_obs(net, first, memory, px, enc(s[:, -1, 1:23]))
        f = phase(s[:, -1, 1:30])
        a1 = agents[1].act(obs, 0.144 * explore)
        s, r = lab.rollout(ids, s[:, -1].copy(), motion(net, "enter", a1))
        reward, passed, parts = cycle_score(s, r, z, f)
        err = phase(s[:, -1, 1:30]) - phase(x[:, 1:30])
        both = both & passed & (np.cos(err) > np.cos(np.pi / 4))
        score = (
            reward
            + 1.4 * both
            - 0.13 * np.minimum(parts[:, -1], 5.0)
            - 0.009 * np.square(a1).sum(1)
        )
        if explore:
            agents[1].learn(score)
    if explore:
        agents[0].learn(score + 0.9 * prep if entry else prep)
    return np.r_[
        score.mean(),
        alive.mean(),
        ok.mean(),
        both.mean(),
        both[unknown].mean(),
        both[~unknown].mean(),
        np.median(stats, 0)[:4],
        caught.mean(),
    ]


def train(opt):
    torch.manual_seed(opt.seed)
    rng = np.random.default_rng(opt.seed)
    net = dict(np.load(WORK / "stage1.npz"))
    agents = init(net)
    lab = Batch(opt.jobs)
    begin = time.monotonic()
    best = -np.inf
    hist = []
    try:
        for it in range(opt.iters):
            entry = it >= opt.pre
            if it == opt.pre:
                seed_actor(net, agents[0], "grip")
                agents[0].oa = torch.optim.Adam(
                    agents[0].actor.parameters(), lr=0.00065
                )
                best = -np.inf
            explore = (
                1.0 - 0.62 * it / opt.pre
                if not entry
                else 1.0 - 0.65 * (it - opt.pre) / (opt.iters - opt.pre)
            )
            amp = min(1.06, 0.67 + it / 290.0)
            s = step(lab, net, agents, opt.n, rng, amp, explore, entry)
            if it % 10 == 0 or it == opt.iters - 1 or it == opt.pre - 1:
                v = step(
                    lab,
                    net,
                    agents,
                    288,
                    np.random.default_rng(7515378),
                    1.0,
                    0.0,
                    entry,
                )
                hist.append(np.r_[it, s, v])
                print(
                    it,
                    int(time.monotonic() - begin),
                    "entry",
                    entry,
                    "train",
                    s[:4].round(3),
                    "dev",
                    v.round(3),
                    flush=True,
                )
                merit = v[3] + 0.1 * v[0] + 0.12 * v[4] if entry else v[3] + 0.25 * v[0]
                if merit > best:
                    best = merit
                    agents[0].export(net, "grip")
                    agents[1].export(net, "enter")
                    net["grip_epoch"] = it
                    np.savez_compressed(WORK / (opt.out + ".npz"), **net)
                np.savetxt(WORK / (opt.out + ".txt"), hist)
    finally:
        lab.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="hop")
    ap.add_argument("--n", type=int, default=240)
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--pre", type=int, default=420)
    ap.add_argument("--iters", type=int, default=850)
    ap.add_argument("--seed", type=int, default=9611213)
    train(ap.parse_args())
