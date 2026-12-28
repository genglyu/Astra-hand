"""PPO with continuous free flight and no prescribed endpoint or release state."""

import argparse
import time

import numpy as np
import torch
from pen_lab import WORK
from pen_policy import motion
from pen_rl import Learner, random_pens
from spin import HIGH, LOW
from toss_lab import PalmBatch, grasp, project, return_errors, score
from toss_policy import FINGERS as F
from toss_policy import GATE, LEN, OBS, PRE, READY, observe


def bases():
    # One coarse flexion pulse. PPO learns differential flexion and the return.
    net = {"min_u": LOW, "max_u": HIGH}
    center = grasp(np.random.default_rng(0), 1, 0.0)[0, 1:30]
    center[22] = 0.017
    net["center"] = project(center).reshape(4)
    for part, duration in [("lift", GATE), ("receive", LEN - GATE)]:
        t = np.arange(0, duration, 2)
        base = np.tile(READY, (len(t), 1))
        rows = []
        if part == "lift":
            base[t < 32, 5] = 0.95
            base[t < 32, 9] = 0.82
            base[t < 32, 13] = 0.64
            base[t < 32, 18] = 0.43
            windows = [(9, 20), (26, 18), (46, 19), (68, 26)]
        else:
            windows = [(14, 36), (55, 52), (123, 84), (236, 144), (460, 280)]
        for mid, width in windows:
            e = 0.5 + 0.5 * np.cos(np.pi * np.clip((t - mid) / width, -1.0, 1.0))
            for joints, p in (
                (F, [0.55] * 4),
                (F, [0.46, 0.18, -0.18, -0.46]),
                (F, [0.2, -0.2, -0.2, 0.2]),
                (F + 2, [0.38] * 4),
            ):
                v = np.zeros_like(base)
                v[:, joints] = e[:, None] * np.array(p)
                rows.append(v)
        net[part + "_basis"] = np.stack(rows)
        net[part + "_base"] = base
    return net


def generate(lab, rng, n):
    x = grasp(rng, n)
    z = random_pens(rng, n)
    ss = []
    for k in range(0, n, 192):
        xx = x[k : k + 192]
        s, r = lab.rollout(
            lab.prepare(z[k : k + 192]), xx, np.tile(READY, (PRE // 2, 1))
        )
        assert np.all(r[:, 0, 0] >= -1.0e-7)
        ss.append(s[:, [-21, -1], :].copy())
    return np.concatenate(ss), z


def step(lab, net, agents, data, rng, amp, rotation):
    ss, z = data
    idx = lab.prepare(z)

    def pix(q):
        p = project(q)
        p += rng.normal(0.0, 0.22, p.shape)
        p[rng.random(p.shape[:-2]) < 0.06] = np.nan
        return p

    def enc(q):
        return q + rng.normal(0.0, 0.00052, q.shape)

    p = pix(ss[:, 0:1, 1:30])
    h = observe(net, p, enc(ss[:, -1, 1:23]), "lift")
    u0 = agents[0].act(h, 0.153 * amp)
    commands = motion(net, "lift", u0)
    s0, r0 = lab.rollout(idx, ss[:, -1], commands)
    p = np.concatenate([p, pix(s0[:, OBS[1:] - 1, 1:30])], axis=1)
    h = observe(net, p, enc(s0[:, -1, 1:23]), "receive")
    u1 = agents[1].act(h, 0.18 * amp)
    commands = motion(net, "receive", u1)
    s1, r1 = lab.rollout(idx, s0[:, -1].copy(), commands)
    s = np.concatenate([s0, s1], axis=1)
    r = np.concatenate([r0, r1], axis=1)
    reward, detail = score(s, r, z, rotation=rotation)
    if net.get("spin_weight", 0.0) > 0:
        # Expose the tradeoff between recovery and observable free-flight curvature.
        extra = net["spin_weight"] * np.clip(detail[:, 6] / rotation, 0.0, 1.15)
        reward += extra * detail[:, 2] * detail[:, 4]
    home_stats = []
    if net.get("return_home", False):
        # This is label/reward information, unavailable to the controllers.
        dist, angle = return_errors(ss[:, -1, 1:30], s[:, -1, 1:30])
        mid, _ = return_errors(ss[:, -1, 1:30], s[:, 279, 1:30])
        caught = detail[:, 1]
        good = caught * (dist < 12) * (angle < 12)
        close = np.clip(1.0 - dist / 46, -0.5, 1.0)
        pose = np.clip(1.0 - angle / 33, -0.5, 1.0)
        turn = np.clip(detail[:, 6] / 14, 0, 1)
        # Shift weight from large rotations to a repeatable recovery position.
        reward -= 2.0 * detail[:, 0] + 1.8 * np.minimum(1.2, detail[:, 6] / rotation)
        reward += 0.84 * turn * caught
        reward += (0.35 + 0.65 * caught) * (4.8 * close + 2.2 * pose)
        reward += 2 * good + 1.4 * (dist < 7) * good
        reward -= 1.0 * np.minimum(mid / 32, 1.8)
        reward += 1.1 * np.minimum(1.0, detail[:, 5] / 100) * caught
        home_stats = [good.mean(), np.median(dist), np.median(angle)]
    reward -= 0.015 * ((u0 * u0).sum(1) + (u1 * u1).sum(1))
    if amp:
        for learner in agents:
            learner.learn(reward)
    return np.r_[
        reward.mean(),
        detail[:, :5].mean(0),
        np.median(detail[:, [5, 6, 7, 8, 9, 14, 15, 16]], axis=0),
        home_stats,
    ]


def train(opt):
    lab = PalmBatch(opt.jobs)
    rng = np.random.default_rng(opt.seed)
    torch.manual_seed(opt.seed)
    net = bases()
    net["spin_weight"] = opt.spin_weight
    agents = [
        Learner(13, len(net["lift_basis"]), 0.002),
        Learner(23, len(net["receive_basis"]), 0.0018),
    ]
    if opt.home:
        from pen_release import seed_actor

        source = dict(np.load(WORK / (opt.home + ".npz")))
        net["return_home"] = True
        for name, agent in zip(("lift", "receive"), agents, strict=True):
            seed_actor(source, agent, name)
            agent.oa.param_groups[0]["lr"] = 0.00113
    start = time.monotonic()
    best = -np.inf
    logs = []
    try:
        dev = generate(lab, np.random.default_rng(78327), 240)
        data = generate(lab, rng, opt.bank)
        for it in range(opt.iters):
            ids = rng.choice(len(data[0]), size=opt.n, replace=False)
            subset = (data[0][ids], data[1][ids])
            e = 1.0 - 0.7 * it / opt.iters
            r = step(
                lab,
                net,
                agents,
                subset,
                rng,
                e * (0.78 if opt.home else 1.0),
                opt.angle,
            )
            if it % 10 == 0 or it == opt.iters - 1:
                v = step(
                    lab, net, agents, dev, np.random.default_rng(1243), 0.0, opt.angle
                )
                logs.append(np.r_[it, r, v])
                print(
                    it,
                    int(time.monotonic() - start),
                    "train",
                    r[:4].round(3),
                    "dev",
                    v.round(3),
                    flush=True,
                )
                merit = v[1] + 0.4 * v[2] + 0.03 * v[0]
                if opt.home:
                    merit = v[-3] + 0.31 * v[2] + 0.041 * v[0] - 0.006 * (v[-1] + v[-2])
                if merit > best:
                    best = merit
                    for name, agent in zip(("lift", "receive"), agents, strict=True):
                        agent.export(net, name)
                    net["epoch"] = it
                    net["angle"] = opt.angle
                    np.savez_compressed(WORK / (opt.out + ".npz"), **net)
                if it == opt.snapshot:
                    np.savez_compressed(WORK / f"{opt.out}_{it}.npz", **net)
                np.savetxt(WORK / (opt.out + ".txt"), logs)
    finally:
        lab.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="toss")
    ap.add_argument(
        "--snapshot",
        type=int,
        default=-1,
        help="Also save the best model available at this logged epoch",
    )
    ap.add_argument(
        "--home",
        help="Initialize from this policy and reward return to the same fingers",
    )
    ap.add_argument("--n", type=int, default=184)
    ap.add_argument("--iters", type=int, default=360)
    ap.add_argument("--jobs", type=int, default=9)
    ap.add_argument("--seed", type=int, default=452744)
    ap.add_argument("--bank", type=int, default=6912)
    ap.add_argument("--angle", type=float, default=40.0)
    ap.add_argument("--spin-weight", type=float, default=0.0)
    train(ap.parse_args())
