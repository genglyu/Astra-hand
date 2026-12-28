"""Fine-tune both launch and reception on unknown inertia and hardware.

The supervision is a physical return near the first pose. The center of mass,
device parameters and timing faults are used to simulate the transition and
reward. Observation is the same projected marker pair and encoders as before.
"""

import argparse
import time
from copy import copy

import numpy as np
import torch
from hand import ROOT
from pen_lab import WORK, configure
from pen_policy import motion, run_net
from pen_release import seed_actor
from pen_rl import Learner
from toss_anchor import compensate, shift
from toss_lab import PalmBatch, grasp, project, return_errors, score
from toss_policy import GATE, OBS, PRE, READY, observe

INIT = ROOT / "models/pen_toss_anchor.npz"


def draw(rng, n):
    s = rng.random(n)
    mass = rng.uniform(8.5, 21.0, n)
    com = rng.uniform(0.0, 17.2, n)
    tail = rng.random(n) < 0.45
    com[tail] = rng.uniform(12.0, 17.0, tail.sum())
    com *= rng.choice([-1.0, 1.0], n)
    mu = rng.uniform(0.38, 1.03, n)
    split = s < 0.41
    f = np.where(s < 0.73, rng.uniform(0.43, 0.63, n), rng.uniform(0.285, 0.36, n))
    f = np.maximum(f, abs(com) / 56)
    ends = np.where(split, rng.uniform(45.0, 56.0, n), 0.0)
    tilt = np.deg2rad(rng.uniform(-5.0, 5.0, n)) * (rng.random(n) < 0.55)
    az = rng.uniform(-np.pi, np.pi, n)
    drive = rng.uniform(0.92, 1.08, (n, 22))
    drive[rng.random(n) < 0.28] = 1.0
    tau = np.where(rng.random(n) < 0.55, 0.003, rng.uniform(0.0027, 0.0043, n))
    lag = rng.integers(0, 5, n) * (rng.random(n) < 0.56)
    offset = rng.uniform(-1.6, 1.6, (n, 2)) * (rng.random(n)[:, None] < 0.58)
    return np.column_stack([mass, com, mu, f, ends, tilt, az, tau, lag, offset, drive])


def prepare(lab, domains):
    while len(lab.models) < len(domains):
        lab.models.append(copy(lab.base))
    for m, z in zip(lab.models, domains):
        configure(m, *z[:4], z[4] or None, d=lab.const)
        tilt, az = z[5:7]
        m.opt.gravity[:] = 9.81 * np.array(
            [-np.cos(tilt), np.sin(tilt) * np.cos(az), np.sin(tilt) * np.sin(az)]
        )
        m.geom("barrel").solref[0] = z[7]
        m.actuator_gainprm[:, 0] = lab.base.actuator_gainprm[:, 0] * z[11:]
        m.actuator_biasprm[:, 1] = lab.base.actuator_biasprm[:, 1] * z[11:]
    return np.arange(len(domains))


def generate(lab, rng, n):
    z = draw(rng, n)
    x = grasp(rng, n, 1.29)
    rows = []
    for k in range(0, n, 176):
        sl = slice(k, k + 176)
        s, r = lab.rollout(prepare(lab, z[sl]), x[sl], np.tile(READY, (PRE // 2, 1)))
        assert (r[:, 0, 0] >= -1e-7).all()
        rows.append(s[:, [-21, -1]].copy())
    return np.concatenate(rows), z


def deliver(u, prior, delay):
    if prior is None:
        prior = np.broadcast_to(READY, (len(u), 4, 22))
    stream = np.concatenate([prior[:, -4:], u], 1)
    return stream[
        np.arange(len(u))[:, None], 4 + np.arange(u.shape[1]) - delay[:, None]
    ]


def step(lab, net, agents, z, initial, prev, ref, rng, noise):
    idx = prepare(lab, z)
    n = len(idx)
    lag = z[:, 8].astype(int)
    bias = z[:, None, None, 9:11]

    def pixel(q):
        p = project(q) + bias
        p += rng.normal(0, 0.2, p.shape)
        p[rng.random(p.shape[:2]) < 0.045] = np.nan
        return p

    def enc(q):
        return q + rng.normal(0, 0.00055, q.shape)

    p = pixel(prev[:, 0:1, 1:30])
    q = enc(prev[:, -1, 1:23])
    correction = shift(net, ref, p[:, 0], q)
    h = observe(net, p, q, "lift")
    a0 = agents[0].act(h, 0.035 * noise)
    prior0 = run_net(net, "lift", h)
    u0 = compensate(net, motion(net, "lift", a0), correction, "lift")
    s0, r0 = lab.rollout(idx, prev[:, -1], deliver(u0, None, lag))
    p = np.concatenate([p, pixel(s0[:, OBS[1:] - 1, 1:30])], 1)
    p[rng.random(n) < 0.07, 2] = np.nan
    h = observe(net, p, enc(s0[:, -1, 1:23]), "receive")
    a1 = agents[1].act(h, 0.056 * noise)
    prior1 = run_net(net, "receive", h)
    u1 = compensate(net, motion(net, "receive", a1), correction, "receive")
    s1, r1 = lab.rollout(idx, s0[:, -1].copy(), deliver(u1, u0, lag))
    s = np.concatenate([s0, s1], 1)
    r = np.concatenate([r0, r1], 1)
    assert s0.shape[1] == GATE
    _, v = score(s, r, z)
    d, angle = return_errors(initial[:, -1, 1:30], s[:, -1, 1:30])
    dist, _ = return_errors(initial[:, -1, 1:30], s[:, 269, 1:30])
    ok = (v[:, 1] > 0) & (d < 12.0) & (angle < 12.0)
    regularizer = ((a0 - prior0) ** 2).sum(1) + ((a1 - prior1) ** 2).sum(1)
    reward = (
        1.95 * ok
        + 1.15 * v[:, 1]
        + 0.84 * v[:, 2]
        + 0.43 * v[:, 3]
        + 0.44 * v[:, 4]
        + 0.6 * np.clip((v[:, 5] - 55) / 48, -1, 1)
        + 0.35 * np.clip((v[:, 7] - 2) / 8, -1, 1)
        + 0.35 * np.clip((v[:, 8] - 2) / 8, -1, 1)
        - 0.84 * np.minimum(4, np.log1p((d / 2) ** 2))
        - 0.65 * np.minimum(2.6, np.log1p((angle / 4) ** 2))
        - 0.35 * np.minimum(3, np.log1p((dist / 6.0) ** 2))
        - 0.48 * np.minimum(3, np.log1p((v[:, 9] / 1.1) ** 2))
        - 0.62 * np.clip((v[:, 15] - 0.88) * 13, 0, 2)
        - 0.48 * np.clip((v[:, 16] - 0.93) * 4, 0, 2)
        - 0.37 * regularizer
    )
    if noise:
        for a in agents:
            a.learn(reward)
    return (
        s[:, [-21, -1]].copy(),
        ok,
        np.array(
            [
                ok.mean(),
                v[:, 1].mean(),
                np.median(d),
                np.percentile(d, 90),
                np.median(angle),
                np.median(v[:, 7]),
                np.median(v[:, 6]),
                reward.mean(),
                regularizer.mean(),
            ]
        ),
    )


def validate(lab, net, agents, init, z):
    rng = np.random.default_rng(245530)
    prev = init
    active = np.ones(len(z), bool)
    values = []
    ref = (
        project(init[:, 0, 1:30])
        + z[:, None, 9:11]
        + rng.normal(0, 0.17, (len(z), 2, 2))
    )
    for _ in range(4):
        prev, ok, stats = step(lab, net, agents, z, init, prev, ref, rng, 0)
        active &= ok
        values.append(stats)
    return np.r_[active.mean(), active[z[:, 4] > 0].mean(), np.mean(values, axis=0)]


def train(opt):
    rng = np.random.default_rng(opt.seed)
    torch.manual_seed(opt.seed)
    net = dict(np.load(INIT))
    agents = [
        Learner(13, len(net["lift_basis"]), 0.00032),
        Learner(23, len(net["receive_basis"]), 0.00045),
    ]
    for k, a in zip(("lift", "receive"), agents, strict=True):
        seed_actor(net, a, k)
    lab = PalmBatch(opt.jobs)
    tic = time.monotonic()
    logs = []
    best = -np.inf
    try:
        dev = generate(lab, np.random.default_rng(1338928), 224)
        init, z = generate(lab, rng, opt.bank)
        last = init.copy()
        ref = (
            project(init[:, 0, 1:30])
            + z[:, None, 9:11]
            + rng.normal(0, 0.16, (len(z), 2, 2))
        )
        for e in range(opt.iters + 1):
            if e % 12 == 0 or e == opt.iters:
                val = validate(lab, net, agents, *dev)
                logs.append(np.r_[e, val])
                merit = (
                    val[0]
                    + 0.32 * val[1]
                    + 0.05 * val[2]
                    + 0.027 * val[-2]
                    - 0.012 * val[5]
                )
                print(e, round(time.monotonic() - tic), "dev", val.round(3), flush=True)
                if merit > best:
                    best = merit
                    result = net.copy()
                    for k, a in zip(("lift", "receive"), agents, strict=True):
                        a.export(result, k)
                    result["robust_epoch"] = e
                    np.savez_compressed(WORK / (opt.out + ".npz"), **result)
                np.savetxt(WORK / (opt.out + ".txt"), logs)
            if e == opt.iters:
                break
            idx = rng.choice(len(z), opt.n, False)
            s, ok, _ = step(
                lab,
                net,
                agents,
                z[idx],
                init[idx],
                last[idx],
                ref[idx],
                rng,
                1 - 0.68 * e / opt.iters,
            )
            keep = ok & (rng.random(opt.n) < 0.73)
            last[idx] = np.where(keep[:, None, None], s, init[idx])
    finally:
        lab.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--seed", type=int, default=38199058)
    ap.add_argument("--n", type=int, default=144)
    ap.add_argument("--iters", type=int, default=420)
    ap.add_argument("--bank", type=int, default=5184)
    ap.add_argument("--out", default="toss_robust")
    train(ap.parse_args())
