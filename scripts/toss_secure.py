"""Learn after-contact stabilization, especially rolling toward the wrist on a slope."""

import argparse
import time

import numpy as np
import torch
from hand import ROOT
from pen_lab import WORK, axis
from pen_rl import Learner
from spin import SPEED
from toss_anchor import compensate, shift
from toss_hold import FOLLOW, TOUCH, apply, cue
from toss_lab import PalmBatch, grasp, project, return_errors
from toss_policy import FINGERS, GATE, LEN, PRE, READY, policy
from toss_robust import deliver, draw, prepare

INITIAL = ROOT / "models/pen_toss_robust.npz"


def add(net):
    # Pulses vanish before returning to READY. No spring, fixture or extra contact.
    for name, start, schedule in [
        ("touch", TOUCH, [(184, 49), (231, 58), (284, 72), (351, 94)]),
        ("settle", FOLLOW, [(364, 80), (472, 98), (576, 116), (681, 67)]),
    ]:
        t = np.arange(start, LEN, 2)
        rows = []
        for mid, width in schedule:
            w = 0.5 + 0.5 * np.cos(np.pi * np.clip((t - mid) / width, -1, 1))
            w *= np.clip((t - start) / 12, 0, 1)
            for js, scales in [
                (FINGERS, [0.30] * 4),
                (FINGERS, [0.16, 0.07, -0.07, -0.16]),
                (FINGERS + 2, [0.31] * 4),
                (FINGERS + 2, [0.15, 0.08, -0.08, -0.15]),
                (FINGERS + 1, [0.032] * 4),
            ]:
                v = np.zeros((len(t), 22))
                v[:, js] = w[:, None] * np.array(scales)
                rows.append(v)
        net[name + "_basis"] = np.stack(rows)


def picture(q, z, rng, missing=0.045):
    off = z[:, None, None, 9:11]
    p = project(q) + off
    p += rng.normal(0, 0.19, p.shape)
    p[rng.random(p.shape[:2]) < missing] = np.nan
    return p


def sense(q, rng):
    return q + rng.normal(0.0, 0.00052, q.shape)


def samples(lab, net, rng, n):
    z = draw(rng, n)
    # Sample both sides of the wrist. Give the direction where a cylinder
    # tends to roll back against the proximal joints more training exposure.
    tilted = rng.random(n) < 0.72
    z[tilted, 5] = np.deg2rad(rng.uniform(3.0, 6.4, tilted.sum()))
    down = tilted & (rng.random(n) < 0.42)
    z[down, 6] = rng.uniform(1.1 * np.pi, 1.9 * np.pi, down.sum())
    x = grasp(rng, n, 1.28)
    idx = prepare(lab, z)
    s, _ = lab.rollout(idx, x, np.tile(READY, (PRE // 2, 1)))
    start = s[:, -1, 1:30].copy()
    p = picture(s[:, [-21], 1:30], z, rng, 0.013)
    enc = sense(s[:, -1, 1:23], rng)
    initial = start.copy()
    delta = (
        rng.uniform(-1, 1, (n, 2))
        * np.array([0.0015, 0.002])
        * (rng.random(n) < 0.4)[:, None]
    )
    initial[:, 23:25] += delta
    ref = p[:, 0] + project(initial) - project(start)
    lateral = shift(net, ref, p[:, 0], enc)
    u0 = compensate(net, policy(net, p, enc, "lift"), lateral, "lift")
    lag = z[:, 8].astype(int)
    u = deliver(u0, None, lag)
    s0, _ = lab.rollout(idx, s[:, -1].copy(), u)
    px = np.concatenate([p, picture(s0[:, [19, 59], 1:30], z, rng)], 1)
    u1 = compensate(
        net, policy(net, px, sense(s0[:, -1, 1:23], rng), "receive"), lateral, "receive"
    )
    prefix = (TOUCH - GATE) // 2
    issued = u1[:, :prefix]
    s1, _ = lab.rollout(idx, s0[:, -1].copy(), deliver(issued, u0, lag))
    return {
        "z": z,
        "initial": initial,
        "ref": ref,
        "current": p[:, 0],
        "touch": s1[:, -1].copy(),
        "history": s1[:, [19, 59], 1:30].copy(),
        "tail": u1[:, prefix - 4 :].copy(),
    }


def generate(lab, net, rng, n):
    items = [samples(lab, net, rng, min(n - i, 168)) for i in range(0, n, 168)]
    return {k: np.concatenate([b[k] for b in items]) for k in items[0]}


def step(lab, net, agents, bank, ids, rng, noise):
    z = bank["z"][ids]
    start = bank["initial"][ids]
    ref = bank["ref"][ids]
    current = bank["current"][ids]
    x = bank["touch"][ids]
    planned = bank["tail"][ids]
    lag = z[:, 8].astype(int)
    k = prepare(lab, z)
    p = picture(bank["history"][ids], z, rng)
    h = cue(net, ref, current, p, sense(x[:, 1:23], rng))
    a = agents[0].act(h, noise * 0.116)
    u = apply(net, planned[:, 4:], a, "touch")
    j = (FOLLOW - TOUCH) // 2
    cmd = deliver(u[:, :j], planned[:, :4], lag)
    s0, r0 = lab.rollout(k, x, cmd)
    p = picture(s0[:, [-61, -21], 1:30], z, rng)
    h = cue(net, ref, current, p, sense(s0[:, -1, 1:23], rng))
    b = agents[1].act(h, noise * 0.102)
    w = apply(net, u[:, j:], b, "settle")
    cmd = deliver(w, u[:, :j], lag)
    s1, r1 = lab.rollout(k, s0[:, -1].copy(), cmd)
    s = np.concatenate([s0, s1], 1)
    r = np.concatenate([r0, r1], 1)
    d, angle = return_errors(start, s[:, -1, 1:30])
    dm, _ = return_errors(start, s0[:, -1, 1:30])
    dm2, _ = return_errors(start, s1[:, 179, 1:30])
    c = 1.0e3 * s[:, -201:, 23:26] + axis(s[:, -201:, 26:30]) * z[:, None, 1:2]
    drift = np.linalg.norm(np.ptp(c, 1), axis=1)
    support = (r[:, -200:, 1] > 0.005).mean(1)
    speed = (abs(s[:, :, 30:52]) / SPEED).max((1, 2))
    depth = -r[:, :, 0].min(1) * 1.0e3
    still = (support > 0.90) & (drift < 4) & (speed <= 1) & (depth < 1.3)
    close = still & (d < 12.0) & (angle < 12.0)
    bottom = 1.0e3 * (s0[:, -1, 25] - start[:, 24])
    d3 = 1.0e3 * (s1[:, 180, 25] - start[:, 24])

    def cost(v, w):
        return np.minimum(5, np.log1p((v / w) ** 2))

    reward = (
        1.8 * close
        + 0.68 * still
        + 0.38 * support
        - 0.82 * cost(d, 3.0)
        - 0.34 * cost(angle, 4.0)
        - 0.53 * cost(drift, 1.1)
        - 0.18 * cost(dm2, 4.0)
        - 0.09 * cost(d3, 7.0)
        - 0.4 * np.clip(10 * (speed - 0.91), 0, 2)
        - 0.9 * np.clip((depth - 0.94) * 4, 0, 2)
        - 0.082 * (a * a).sum(1)
        - 0.092 * (b * b).sum(1)
    )
    prep = (
        -0.42 * cost(dm, 5)
        - 0.18 * cost(bottom, 6)
        + 0.4 * (dm < 9.0)
        + 0.25 * (dm < 6.0)
    )
    if noise:
        agents[0].learn(reward + prep)
        agents[1].learn(reward)
    hazard = np.sin(z[:, 6]) * np.sin(z[:, 5]) < -0.055
    return np.r_[
        close.mean(),
        close[hazard].mean(),
        close[~hazard].mean(),
        np.median(d),
        np.percentile(d, 90),
        np.median(drift),
        np.median(dm[hazard]),
        np.mean(still),
        reward.mean(),
    ]


def train(opt):
    torch.manual_seed(opt.seed)
    rng = np.random.default_rng(opt.seed)
    lab = PalmBatch(opt.jobs)
    net = dict(np.load(INITIAL))
    add(net)
    agents = [Learner(30, len(net[k + "_basis"]), 0.00124) for k in ("touch", "settle")]
    start = time.monotonic()
    log = []
    best = -np.inf
    try:
        dev = generate(lab, net, np.random.default_rng(1235427), 344)
        bank = generate(lab, net, rng, opt.bank)
        for i in range(opt.iters + 1):
            if i % 10 == 0 or i == opt.iters:
                v = step(
                    lab,
                    net,
                    agents,
                    dev,
                    np.arange(len(dev["z"])),
                    np.random.default_rng(671),
                    0.0,
                )
                merit = v[0] + 0.28 * v[1] + 0.31 * v[2] - 0.009 * v[4] + 0.023 * v[-1]
                print(i, round(time.monotonic() - start), "dev", v.round(3), flush=True)
                log.append(np.r_[i, v])
                if merit > best:
                    best = merit
                    for key, a in zip(("touch", "settle"), agents, strict=True):
                        a.export(net, key)
                    net["touch_epoch"] = i
                    np.savez_compressed(WORK / (opt.out + ".npz"), **net)
                np.savetxt(WORK / (opt.out + ".txt"), log)
            if i == opt.iters:
                break
            step(
                lab,
                net,
                agents,
                bank,
                rng.choice(opt.bank, opt.n, False),
                rng,
                1.0 - 0.68 * i / opt.iters,
            )
    finally:
        lab.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--n", type=int, default=176)
    p.add_argument("--seed", type=int, default=7140703)
    p.add_argument("--bank", type=int, default=6048)
    p.add_argument("--iters", type=int, default=520)
    p.add_argument("--out", default="land")
    train(p.parse_args())
