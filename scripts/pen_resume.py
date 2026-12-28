"""PPO from real end poses, with no pose interpolation or object reset in simulation.

A smooth target ramp initializes the actor. The hand and pen always move by
dynamics. Both agents are trained to return to a spinning state from rest.
"""

import argparse
import time

import numpy as np
import torch
from pen_again import before_turn, from_stop
from pen_catch import metrics
from pen_judge import EDGE
from pen_lab import U0, WORK, Batch, axis
from pen_policy import SAMPLE, motion
from pen_release import seed_actor
from pen_rl import Learner, camera, cycle_score, phase
from pen_slots import project
from pen_turn import energy
from spin import FWD


def init(net, bank, train):
    m = bank["memory"][train]
    p = project(bank["brake_image"][train]).reshape(len(m), 4)
    c = np.linalg.lstsq(np.column_stack([np.ones(len(m)), m]), p, rcond=None)[0]
    t = np.arange(0, 240, 2)
    a = 0.5 - 0.5 * np.cos(np.pi * np.clip(t / 154, 0.0, 1.0))
    neutral = net["rest"][-1] * (1 - a[:, None]) + a[:, None] * U0
    basis = []
    for j, w in [(25, 50), (73, 52), (119, 65), (166, 55)]:
        window = 0.5 + 0.5 * np.cos(np.pi * np.clip((t - j) / w, -1.0, 1.0))
        for ids, size in (
            ([13, 18], [0.35, 0.35]),
            ([13, 18], [0.13, -0.13]),
            ([14, 19], [0.075, -0.075]),
            ([14, 19], [0.045, 0.045]),
            ([15], [0.38]),
            ([20], [0.32]),
            ([17], [0.056]),
        ):
            v = np.zeros_like(neutral)
            v[:, ids] = window[:, None] * size
            basis.append(v)
    resume = {
        "brake_points": c[0],
        "brake_shift": c[1],
        "brake_q": np.median(bank["brake"][train, 14:23], 0),
        "move_base": neutral,
        "move_basis": np.stack(basis),
        "again_base": net["first_base"],
        "again_basis": net["first_basis"],
        "min_u": net["min_u"],
        "max_u": net["max_u"],
    }
    actors = [
        Learner(15, len(basis), 0.0015),
        Learner(35, len(net["first_basis"]), 0.00078),
    ]
    seed_actor(net, actors[1], "first")
    return resume, actors


def step(lab, net, resume, agent, bank, sel, rng, noise, entry):
    z = bank["z"][sel]
    idx = lab.prepare(z)
    memory = bank["memory"][sel]
    initial = bank["brake"][sel]
    pix = camera(bank["brake_image"][sel], rng, drop=0.028)
    q = initial[:, 1:23] + rng.normal(0, 0.00052, (len(sel), 22))
    x = from_stop(resume, memory, pix, q)
    u = agent[0].act(x, noise * (0.075 if entry else 0.185))
    s, r = lab.rollout(idx, initial, motion(resume, "move", u))
    value, stats = metrics(s, r, z)
    a = axis(s[:, :, 26:30])
    low = np.hypot(a @ FWD, a[:, :, 1]).min(1)
    support = (r[:, :, 1] > 0.005).mean(1)
    ok = (low > 0.08) & (support > 0.90) & (stats[:, -2] < 1.3) & (stats[:, -3] <= 1.0)
    distance = np.linalg.norm(stats[:, :3], axis=1)
    work, travel, heat = energy(s, r)
    prep = (
        value
        + 0.74 * ok
        + 0.5 * support
        + 0.34 * np.clip((low - 0.08) / 0.09, -1, 1)
        - 0.37 * np.minimum(2.0, np.log1p((distance / 7) ** 2))
        - 0.012 * (u * u).sum(1)
    )
    prep -= 0.44 * work + 0.03 * travel + 0.6 * heat
    good = ok & (stats[:, -1] > 0.0)
    reward = prep
    if entry:
        px = camera(s[:, SAMPLE - 1, 1:30], rng, drop=0.041)
        q = s[:, -1, 1:23] + rng.normal(0, 0.00052, (len(sel), 22))
        h = before_turn(net, memory, px, q)
        u1 = agent[1].act(h, noise * 0.116)
        phi0 = phase(initial[:, 1:30])
        start = phase(s[:, -1, 1:30])
        s1, r1 = lab.rollout(idx, s[:, -1].copy(), motion(resume, "again", u1))
        score, valid, _ = cycle_score(s1, r1, z, start)
        good = ok & valid & (np.cos(phase(s1[:, -1, 1:30]) - phi0) > np.cos(np.pi / 4))
        reward = score + 1.5 * good + 0.77 * ok - 0.009 * (u1 * u1).sum(1)
        if noise:
            agent[1].learn(reward)
    if noise:
        agent[0].learn(reward + 0.38 * prep if entry else prep)
    return np.r_[
        reward.mean(),
        ok.mean(),
        good.mean(),
        good[z[:, 1] < -10].mean(),
        good[z[:, 1] > 10].mean(),
        np.median(distance),
        np.median(stats[:, 3]),
        np.median(low),
        support.mean(),
        np.median(stats[:, -2]),
        np.median(stats[:, -3]),
    ]


def train(opt):
    net = dict(np.load(EDGE))
    bank = dict(np.load(WORK / (opt.bank + ".npz")))
    held = np.flatnonzero(bank["held"])
    dev = held[:268]
    train = held[268:]
    torch.manual_seed(opt.seed)
    rng = np.random.default_rng(opt.seed)
    resume, actors = init(net, bank, train)
    lab = Batch(opt.jobs)
    start = time.monotonic()
    log = []
    best = -np.inf
    try:
        for i in range(opt.iters):
            entry = i >= opt.pre
            if i == opt.pre:
                seed_actor(resume, actors[0], "move")
                actors[0].oa = torch.optim.Adam(
                    actors[0].actor.parameters(), lr=0.00053
                )
                best = -np.inf
            noise = (
                1 - 0.62 * i / opt.pre
                if not entry
                else 1 - 0.7 * (i - opt.pre) / (opt.iters - opt.pre)
            )
            t = step(
                lab,
                net,
                resume,
                actors,
                bank,
                rng.choice(train, opt.n, False),
                rng,
                noise,
                entry,
            )
            if i % 10 == 0 or i == opt.iters - 1:
                v = step(
                    lab,
                    net,
                    resume,
                    actors,
                    bank,
                    dev,
                    np.random.default_rng(438596),
                    0.0,
                    entry,
                )
                log.append(np.r_[i, t, v])
                print(
                    i,
                    round(time.monotonic() - start),
                    "entry",
                    entry,
                    "train",
                    t[:3].round(3),
                    "dev",
                    v.round(3),
                    flush=True,
                )
                merit = (
                    v[2] + 0.14 * v[1] + 0.051 * v[0] if entry else v[0] + 0.34 * v[2]
                )
                if merit > best:
                    best = merit
                    for actor, name in zip(actors, ("move", "again"), strict=True):
                        actor.export(resume, name)
                    resume["resume_epoch"] = i
                    np.savez_compressed(WORK / (opt.out + ".npz"), **resume)
                np.savetxt(WORK / (opt.out + ".txt"), log)
    finally:
        lab.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank", default="latebank")
    p.add_argument("--out", default="resume")
    p.add_argument("--jobs", type=int, default=7)
    p.add_argument("--seed", type=int, default=8373144)
    p.add_argument("--n", type=int, default=192)
    p.add_argument("--pre", type=int, default=260)
    p.add_argument("--iters", type=int, default=650)
    train(p.parse_args())
