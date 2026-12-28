"""Learn faster airborne rotation and recovery with a less restricted finger basis.

Use a nominal horizontal palm and a placement-independent trial distribution.
A stable catch remains separate from the stricter test of returning to the
initial grip. The comparison score is fixed at 40 degrees airborne.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from hand import ROOT
from pen_lab import WORK
from pen_policy import motion, run_net
from pen_release import seed_actor
from pen_rl import Learner
from toss_lab import PalmBatch, project, return_errors, score
from toss_policy import FINGERS, GATE, LEN, OBS, observe
from toss_train import generate


def finer(net):
    # Independent MCP pulses and differential PIP motion. Permit PPO to
    # rotate the object without setting a release state, force or desired axis.
    for key, duration, centers in [
        ("lift", GATE, [(7, 14), (18, 12), (26, 10), (34, 14), (52, 26)]),
        (
            "receive",
            LEN - GATE,
            [(18, 33), (56, 46), (103, 56), (192, 112), (313, 159)],
        ),
    ]:
        t = np.arange(0, duration, 2)
        rows = [*net[key + "_basis"]]
        for mid, width in centers:
            w = (1 + np.cos(np.pi * np.clip((t - mid) / width, -1, 1))) * 0.5
            for j in FINGERS:
                v = np.zeros((len(t), 22))
                v[:, j] = w * 0.38
                rows.append(v)
            for a in ([0.33, 0.14, -0.14, -0.33], [0.22, -0.22, -0.22, 0.22]):
                v = np.zeros((len(t), 22))
                v[:, FINGERS + 2] = w[:, None] * np.array(a)
                rows.append(v)
        net[key + "_basis"] = np.stack(rows)
    net["independent_mcp"] = True


def rollout(lab, net, actors, data, rng, eps, opt):
    ss, z = data
    idx = lab.prepare(z)
    losses = {}

    def predict(name, p, q):
        h = observe(net, p, q + rng.normal(0, 0.00053, q.shape), name)
        learner, scale = actors[name]
        u = learner.act(h, eps * scale)
        losses[name] = np.sum((run_net(net, name, h) - u) ** 2, axis=1)
        return motion(net, name, u)

    def camera(q):
        px = project(q)
        px += rng.normal(0, 0.17, px.shape)
        px[rng.random(px.shape[:2]) < 0.035] = np.nan
        return px

    before = camera(ss[:, 0:1, 1:30])
    lift = predict("lift", before, ss[:, -1, 1:23])
    start = ss[:, -1]
    s0, r0 = lab.rollout(idx, start, lift)
    air = camera(s0[:, OBS[1:] - 1, 1:30])
    p = np.concatenate([before, air], axis=1)
    recv = predict("receive", p, s0[:, -1, 1:23])
    s1, r1 = lab.rollout(idx, s0[:, -1].copy(), recv)
    s = np.concatenate([s0, s1], 1)
    r = np.concatenate([r0, r1], 1)
    _, v = score(s, r, z)
    dist, angle = return_errors(start[:, 1:30], s[:, -1, 1:30])
    good = (v[:, 1] > 0) & (dist < 12) & (angle < 12)
    eligible = v[:, 2] * v[:, 4]

    def hinge(x):
        return np.clip(x, 0, 2)

    span = v[:, 6]
    sweep = np.clip((span - 20) / (opt.angle - 20), -0.6, 1.10)
    gains = (
        1.48 * v[:, 1]
        + 0.85 * v[:, 3]
        + 2.62 * v[:, 0]
        - 0.72 * np.minimum(np.log1p(v[:, 9] / 2), 3)
        - 0.51 * hinge(v[:, 10] * 8)
        - 0.56 * hinge((np.abs(v[:, 13]) - 13) / 13)
        - 0.48 * hinge((v[:, 15] - 0.936) * 12)
        - 0.50 * hinge((v[:, 16] - 1.03) * 5)
        - 0.036
        * np.minimum(3, 0.001 * np.maximum(0, s[:, :, 30:52] * r[:, :, 4:]).sum((1, 2)))
        + 0.54 * eligible
    )
    bonus = (opt.weight * sweep + 0.57 * np.clip((v[:, 5] - 78) / 61, -1, 1)) * eligible
    bonus += 0.55 * np.clip((v[:, 8] - 3) / 9, -1, 1) + 0.45 * np.clip(
        (v[:, 7] - 4) / 12, -1, 1
    )
    if opt.home:
        gains += opt.home * (
            1.25 * good - 0.63 * np.log1p(dist / 7) - 0.47 * np.log1p(angle / 8)
        )
    if eps:
        actors["lift"][0].learn(gains + bonus - 0.093 * losses["lift"])
        actors["receive"][0].learn(gains + 0.23 * bonus - 0.061 * losses["receive"])
    return np.r_[
        v[:, 0].mean(),
        v[:, 1].mean(),
        good.mean(),
        eligible.mean(),
        np.percentile(v[:, 6], [10, 50, 90]),
        np.median(v[:, [5, 7, 8, 9, 15, 16]], axis=0),
        np.median(dist),
        np.median(angle),
        np.mean(gains + bonus),
    ]


def train(opt):
    net = dict(np.load(opt.start))
    if "independent_mcp" not in net:
        finer(net)
    torch.manual_seed(opt.seed)
    rng = np.random.default_rng(opt.seed)
    actors = {}
    for key, lr, scale in [("lift", 0.00062, 0.061), ("receive", 0.00084, 0.094)]:
        a = Learner(net[key + "_w0"].shape[0], len(net[key + "_basis"]), lr * opt.rate)
        seed_actor(net, a, key)
        a.export(net, key)
        actors[key] = (a, scale * opt.rate**0.65)
    best = -np.inf
    lab = PalmBatch(opt.jobs)
    t0 = time.monotonic()
    history = []
    try:
        dev = generate(lab, np.random.default_rng(663191), 248)
        bank = generate(lab, rng, opt.bank)
        for i in range(opt.iters + 1):
            if i % 15 == 0 or i == opt.iters:
                v = rollout(lab, net, actors, dev, np.random.default_rng(23714), 0, opt)
                print(i, round(time.monotonic() - t0), "dev", v.round(3), flush=True)
                history.append(np.r_[i, v])
                np.savetxt(WORK / (opt.out + ".txt"), history)
                merit = (
                    1.5 * v[0]
                    + 0.15 * v[1]
                    + 0.65 * min(1.05, v[5] / opt.angle)
                    + 0.06 * v[-1]
                )
                if opt.home:
                    merit += 1.65 * v[2] - 0.006 * (v[-2] + v[-3])
                if merit > best:
                    best = merit
                    target = net.copy()
                    for key, (a, _) in actors.items():
                        a.export(target, key)
                    target["epoch"] = i
                    target["rotation_goal_deg"] = opt.angle
                    np.savez_compressed(WORK / (opt.out + ".npz"), **target)
            if i == opt.iters:
                break
            idx = rng.choice(len(bank[0]), opt.n, False)
            rollout(
                lab,
                net,
                actors,
                tuple(x[idx] for x in bank),
                rng,
                1 - 0.71 * i / opt.iters,
                opt,
            )
    finally:
        lab.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--start", type=Path, default=ROOT / "models/pen_toss_high.npz")
    p.add_argument("--weight", type=float, default=10.5)
    p.add_argument("--home", type=float, default=0.0)
    p.add_argument("--angle", type=float, default=45.0)
    p.add_argument("--bank", type=int, default=3968)
    p.add_argument("--n", type=int, default=160)
    p.add_argument("--iters", type=int, default=870)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--rate", type=float, default=1.0)
    p.add_argument("--out", default="toss_rotate")
    p.add_argument("--seed", type=int, default=8217953)
    train(p.parse_args())
