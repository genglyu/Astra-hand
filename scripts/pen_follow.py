"""Specialize the second turn for the state left by an in-grip reorientation."""

import argparse
import time

import numpy as np
import torch
from pen_grip import established
from pen_lab import WORK, axis
from pen_policy import (
    JOINT_LAGS,
    LAGS,
    SAMPLE,
    first_obs,
    held_obs,
    motion,
    run_net,
    turn_obs,
)
from pen_release import seed_actor
from pen_rl import Learner, camera, cycle_score, phase
from pen_slots import lab_for
from pen_turn import energy
from spin import FWD


def previous(lab, net, rng, n):
    z, x, look = established(lab, rng, n, rng.uniform(0.82, 1.12))
    mem = np.clip(z[:, 1] + rng.normal(0.0, 1.25, n), -17.8, 17.8)
    mem[rng.random(n) < 0.38] = 0.0
    # Simulated observation error during training only.
    new = np.clip(z[:, 1] + rng.normal(0.0, 1.08, n), -17.8, 17.8)

    def enc(q):
        return q + rng.normal(0.0, 0.00053, q.shape)

    init, h = held_obs(net, camera(look, rng, net=net), enc(x[:, 1:23]), mem)
    ids = np.arange(n)
    a = run_net(net, "grip", h)
    s, r = lab.rollout(ids, x, motion(net, "grip", a))
    d = axis(s[:, :, 26:30])
    eligible = np.hypot(d @ FWD, d[:, :, 1]).min(1) > 0.08
    h = first_obs(
        net,
        init,
        mem,
        camera(s[:, SAMPLE - 1, 1:30], rng, drop=0.04, net=net),
        enc(s[:, -1, 1:23]),
    )
    phi = phase(s[:, -1, 1:30])
    u = motion(net, "enter", run_net(net, "enter", h))
    s, r = lab.rollout(ids, s[:, -1].copy(), u)
    _, good, _ = cycle_score(s, r, z, phi)
    phi0 = phase(x[:, 1:30])
    valid = eligible & good & (np.cos(phase(s[:, -1, 1:30]) - phi0) > np.cos(np.pi / 4))
    return tuple(
        a[valid]
        for a in (
            z,
            new,
            phi0,
            s[:, -1],
            s[:, -1 - LAGS, 1:30],
            s[:, -1 - JOINT_LAGS, 1:23],
        )
    )


def collect(lab, sources, rng, n):
    bank = []
    for i in range(n):
        bank.append(previous(lab, sources[i % len(sources)], rng, 160))
    return tuple(np.concatenate(col) for col in zip(*bank, strict=True))


def step(lab, net, agent, data, rng, amp):
    z, memory, phi0, x, px, joint = data
    ids = lab.prepare(z)
    obs = turn_obs(
        net,
        memory,
        camera(px, rng, drop=0.15, net=net),
        joint + rng.normal(0.0, 0.0005, joint.shape),
        1,
    )
    a = agent.act(obs, 0.091 * amp)
    s, r = lab.rollout(ids, x, motion(net, "turn", a))
    reward, ok, _ = cycle_score(s, r, z, phase(x[:, 1:30]))
    ok &= np.cos(phase(s[:, -1, 1:30]) - phi0) > np.cos(np.pi / 4)
    w, travel, heat = energy(s, r)
    reward += (
        0.8 * ok - 1.65 * w - 0.02 * travel - 0.65 * heat - 0.012 * np.square(a).sum(1)
    )
    obs = turn_obs(
        net,
        memory,
        camera(s[:, -1 - LAGS, 1:30], rng, drop=0.15, net=net),
        s[:, -1 - JOINT_LAGS, 1:23] + rng.normal(0.0, 0.0005, joint.shape),
        2,
    )
    u = motion(net, "turn", run_net(net, "turn", obs))
    prev = phase(s[:, -1, 1:30])
    s, r = lab.rollout(ids, s[:, -1].copy(), u)
    r3, good, _ = cycle_score(s, r, z, prev)
    good &= ok & (np.cos(phase(s[:, -1, 1:30]) - phi0) > np.cos(np.pi / 4))
    total = reward + 0.85 * ok * r3 + 1.7 * good
    if amp:
        agent.learn(total)
    return np.r_[
        total.mean(),
        ok.mean(),
        good.mean(),
        good[z[:, 1] < -10].mean(),
        good[z[:, 1] > 10].mean(),
        w.mean(),
    ]


def train(opt):
    torch.manual_seed(opt.seed)
    rng = np.random.default_rng(opt.seed)
    net = dict(np.load(WORK / (opt.init + ".npz")))
    sources = [dict(np.load(WORK / (name + ".npz"))) for name in opt.source]
    agent = Learner(42, len(net["turn_basis"]), 0.00078)
    seed_actor(net, agent, "turn")
    tic = time.monotonic()
    lab = lab_for(net, opt.jobs)
    log = []
    best = -np.inf
    try:
        dev = collect(lab, sources, np.random.default_rng(4872793), 2)
        bank = collect(lab, sources, rng, opt.batches)
        print(
            "examples",
            len(bank[0]),
            "epochs",
            [n["grip_epoch"] for n in sources],
            flush=True,
        )
        for it in range(opt.iters):
            ids = rng.choice(len(bank[0]), size=opt.n, replace=False)
            sub = tuple(v[ids] for v in bank)
            if it % 10 == 0 or it == opt.iters - 1:
                v = step(lab, net, agent, dev, np.random.default_rng(891143), 0.0)
                log.append(np.r_[it, v])
                print(it, int(time.monotonic() - tic), "dev", v.round(3), flush=True)
                merit = v[2] + 0.07 * v[0] + 0.02 * min(v[3], v[4])
                if merit > best:
                    best = merit
                    export = {}
                    agent.export(export, "follow")
                    export["follow_epoch"] = it
                    np.savez_compressed(WORK / (opt.out + ".npz"), **export)
                np.savetxt(WORK / (opt.out + ".txt"), log)
            step(lab, net, agent, sub, rng, 1.0 - 0.64 * it / opt.iters)
    finally:
        lab.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--init", default="turn")
    ap.add_argument("--source", nargs="+", default=["regrasp"])
    ap.add_argument("--out", default="follow")
    ap.add_argument("--seed", type=int, default=8004472)
    ap.add_argument("--batches", type=int, default=64)
    ap.add_argument("--jobs", type=int, default=9)
    ap.add_argument("--n", type=int, default=192)
    ap.add_argument("--iters", type=int, default=290)
    train(ap.parse_args())
