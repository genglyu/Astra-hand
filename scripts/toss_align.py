"""Reduce cumulative drift using PPO. All returns are measured against the first image."""

import argparse
import time

import numpy as np
import torch
from hand import ROOT
from pen_lab import WORK
from pen_rl import Learner
from toss_anchor import compensate, vector
from toss_lab import PalmBatch, project, return_errors, score
from toss_policy import FINGERS, GATE, LEN, OBS, policy
from toss_train import generate


def bases(net):
    t = np.arange(0, LEN, 2)
    rows = []
    for mid, width in [(12, 26), (39, 28), (98, 45), (154, 66), (235, 103)]:
        scale = 0.5 + 0.5 * np.cos(np.pi * np.clip((t - mid) / width, -1.0, 1.0))
        for lateral in [[0.032] * 4, [0.025, 0.014, -0.014, -0.025]]:
            a = np.zeros((len(t), 22))
            a[:, FINGERS + 1] = scale[:, None] * np.array(lateral)
            rows.append(a)
    net["lift_lateral"] = np.stack(rows)[:, : GATE // 2]
    net["receive_lateral"] = np.stack(rows)[:, GATE // 2 :]
    return len(rows)


def step(lab, net, agent, data, previous, ref, rng, amp):
    initial, z = data
    ids = lab.prepare(z)

    def rgb(q):
        p = project(q)
        p += rng.normal(0.0, 0.17, p.shape)
        if amp:
            p[rng.random(p.shape[:-2]) < 0.022] = np.nan
        return p

    def enc(q):
        return q + rng.normal(0.0, 0.0005, q.shape)

    p0 = rgb(previous[:, 0, 1:30])
    enc0 = enc(previous[:, 1, 1:23])
    observation = vector(net, ref, p0, enc0)
    residual = agent.act(observation, 0.18 * amp)
    command = policy(net, p0[:, None], enc0, "lift")
    u0 = compensate(net, command, residual, "lift")
    s0, r0 = lab.rollout(ids, previous[:, 1], u0)
    points = np.concatenate([p0[:, None], rgb(s0[:, OBS[1:] - 1, 1:30])], 1)
    command = policy(net, points, enc(s0[:, -1, 1:23]), "receive")
    u1 = compensate(net, command, residual, "receive")
    s1, r1 = lab.rollout(ids, s0[:, -1].copy(), u1)
    s = np.concatenate([s0, s1], 1)
    r = np.concatenate([r0, r1], 1)
    _, detail = score(s, r, z)
    dist, angle = return_errors(initial[:, 1, 1:30], s[:, -1, 1:30])
    dy = (s[:, -1, 24] - initial[:, 1, 24]) * 1e3
    ok = (detail[:, 1] > 0) & (dist < 12.0) & (angle < 12.0)
    reward = (
        1.85 * ok
        + 0.38 * detail[:, 2]
        - np.minimum(2.0, np.log1p((dy / 0.65) ** 2) * 0.68)
        - 0.72 * np.minimum(3.0, np.log1p((dist / 1.25) ** 2))
        - 0.28 * np.minimum(2.0, np.log1p((angle / 3.5) ** 2))
        - 0.018 * np.square(residual).sum(1)
        - 0.21 * np.minimum(3.0, np.maximum(detail[:, 15] - 0.90, 0) * 18)
    )
    if amp:
        agent.learn(reward)
    return (
        s[:, [-21, -1]].copy(),
        ok,
        np.array(
            [
                ok.mean(),
                np.median(dist),
                np.percentile(dist, 90),
                dy.mean(),
                np.median(abs(dy)),
                np.median(angle),
                reward.mean(),
            ]
        ),
    )


def validate(lab, net, agent, data):
    rng = np.random.default_rng(570352)
    initial, _ = data
    last = initial
    ref = project(initial[:, 0, 1:30]) + rng.normal(0, 0.15, (len(initial), 2, 2))
    alive = np.ones(len(initial), bool)
    vals = []
    for _ in range(5):
        last, ok, v = step(lab, net, agent, data, last, ref, rng, 0.0)
        alive &= ok
        vals.append(v)
    return np.r_[alive.mean(), np.mean(vals, 0), v[1:3]]


def train(opt):
    rng = np.random.default_rng(opt.seed)
    torch.manual_seed(opt.seed)
    net = dict(np.load(ROOT / "models/pen_toss_home.npz"))
    agent = Learner(21, bases(net), 0.00195)
    lab = PalmBatch(opt.jobs)
    tic = time.monotonic()
    log = []
    best = -np.inf
    try:
        dev = generate(lab, np.random.default_rng(63938), 116)
        start, domain = generate(lab, rng, opt.bank)
        current = start.copy()
        ref = project(start[:, 0, 1:30]) + rng.normal(0, 0.17, (opt.bank, 2, 2))
        # Simulated reference displacement exposes both signs of the tracking error.
        # The physical pen and hand are never moved to inject this perturbation.
        for i in range(opt.iters):
            idx = rng.choice(len(start), opt.n, False)
            sl = start[idx]
            prev = current[idx]
            offset = rng.uniform(-2.8, 2.8, len(idx)) * rng.binomial(1, 0.42, len(idx))
            target = sl.copy()
            target[:, :, 24] += offset[:, None] * 0.001
            px = ref[idx] + project(target[:, 0, 1:30]) - project(sl[:, 0, 1:30])
            last, active, stats = step(
                lab,
                net,
                agent,
                (target, domain[idx]),
                prev,
                px,
                rng,
                1 - 0.65 * i / opt.iters,
            )
            resume = active & (rng.random(opt.n) > 0.19)
            current[idx] = np.where(resume[:, None, None], last, sl)
            if i % 12 == 0 or i == opt.iters - 1:
                v = validate(lab, net, agent, dev)
                merit = 3.2 * v[0] + v[7] * 0.32 - 0.2 * v[-1] - 0.14 * v[-2]
                print(
                    i,
                    int(time.monotonic() - tic),
                    "train",
                    stats.round(3),
                    "dev",
                    v.round(3),
                    flush=True,
                )
                log.append(np.r_[i, stats, v])
                np.savetxt(WORK / (opt.out + ".txt"), log)
                if merit > best:
                    best = merit
                    agent.export(net, "anchor")
                    net["anchor_epoch"] = i
                    np.savez_compressed(WORK / (opt.out + ".npz"), **net)
    finally:
        lab.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="anchor")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--n", type=int, default=160)
    ap.add_argument("--bank", type=int, default=4096)
    ap.add_argument("--iters", type=int, default=360)
    ap.add_argument("--seed", type=int, default=561251)
    train(ap.parse_args())
