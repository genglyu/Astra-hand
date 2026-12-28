"""PPO transfer from an open aperture to grasps already closed before takeover."""

import argparse
import time

import numpy as np
import torch
from pen_catch import B, metrics
from pen_lab import U0, WORK, Batch, axis, grasp
from pen_policy import SAMPLE, first_obs, held_obs, motion
from pen_rl import Learner, camera, cycle_score, phase, random_pens
from spin import FWD


def established(lab, rng, n, scale=1.0):
    z = random_pens(rng, n, scale)
    x = grasp(rng, n, scale)
    ticks = rng.integers(31, 54, n) * 2
    s, r = lab.rollout(lab.prepare(z), x, np.tile(U0, (53, 1)))
    # Training only. In the index/middle slot the same aperture perturbation
    # occasionally initializes the barrel inside a hull. Resample the start
    # pose before any policy action, retaining that pen and duration. No test
    # scene is filtered and any such case fails its scored attempt.
    if getattr(lab, "upper", False):
        for _ in range(8):
            bad = r[:, 0, 0] < -1.0e-7
            if not bad.any():
                break
            idx = np.flatnonzero(bad)
            trial = grasp(rng, len(idx), scale)
            s[idx], r[idx] = lab.rollout(idx, trial, np.tile(U0, (53, 1)))
    j = np.arange(n)
    assert (r[:, 0, 0] >= -1.0e-7).all()
    return z, s[j, ticks - 1].copy(), s[j, ticks - 21, 1:30].copy()


def initialize(net):
    dim = 16
    rows = np.zeros((6, 120, 22))
    for i, (start, end) in enumerate([(0, 20), (20, 46), (46, 77)]):
        rows[2 * i, start:end, 15] = 0.2
        rows[2 * i, start:end, 20] = -0.2
        rows[2 * i + 1, start:end, 13] = 0.12
        rows[2 * i + 1, start:end, 18] = -0.12
    net["grip_basis"] = np.concatenate([B, rows])
    net["grip_base"] = net["catch_base"]
    net["enter_basis"] = net["first_basis"]
    net["enter_base"] = net["first_base"]
    catch = Learner(dim, len(net["grip_basis"]), 0.00155)
    first = Learner(35, len(net["enter_basis"]), 0.00093)
    with torch.no_grad():
        layers = [v for v in first.actor if isinstance(v, torch.nn.Linear)]
        for i, layer in enumerate(layers):
            layer.weight.copy_(torch.FloatTensor(net[f"first_w{i}"].T))
            layer.bias.copy_(torch.FloatTensor(net[f"first_b{i}"]))
    return catch, first


def step(lab, net, agents, n, rng, amp, explore):
    z, x, look = established(lab, rng, n, amp)
    memory = np.clip(z[:, 1] + rng.normal(0.0, 1.05, n), -17.8, 17.8)
    cold = rng.random(n) < 0.21
    memory[cold] = 0.0

    def sensed(q):
        return q + rng.normal(0.0, 0.00052, q.shape)

    initial, h = held_obs(net, camera(look, rng), sensed(x[:, 1:23]), memory)
    p0 = agents[0].act(h, 0.151 * explore)
    u0 = motion(net, "grip", p0)
    ids = np.arange(n)
    s, r = lab.rollout(ids, x, u0)
    a = axis(s[:, :, 26:30])
    low = np.hypot(a @ FWD, a[:, :, 1]).min(1)
    ready, t = metrics(s, r, z)
    alive = (low > 0.08) & (t[:, -3] <= 1.0) & (t[:, -2] < 1.3)
    pix = camera(s[:, SAMPLE - 1, 1:30], rng, drop=0.04)
    h = first_obs(net, initial, memory, pix, sensed(s[:, -1, 1:23]))
    f = phase(s[:, -1, 1:30])
    p1 = agents[1].act(h, 0.127 * explore)
    u1 = motion(net, "enter", p1)
    s, r = lab.rollout(ids, s[:, -1].copy(), u1)
    reward, good, parts = cycle_score(s, r, z, f)
    err = phase(s[:, -1, 1:30]) - phase(x[:, 1:30])
    ok = alive & good & (np.cos(err) > np.cos(np.pi / 4))
    base = reward + 1.2 * ok + 0.72 * alive - 0.008 * np.square(p1).sum(1)
    if explore:
        agents[0].learn(
            base
            + 0.86 * np.maximum(ready, -4.0)
            + 0.45 * np.clip((low - 0.08) / 0.08, -1.0, 1.0)
            - 0.012 * np.square(p0).sum(1)
        )
        agents[1].learn(base)
    return np.r_[
        base.mean(),
        alive.mean(),
        good.mean(),
        ok.mean(),
        ok[~cold].mean(),
        *(ok[(~cold) & (sg * z[:, 1] > 10.0)].mean() for sg in (-1, 1)),
        ok[cold].mean(),
        np.median(parts, 0)[[1, 3, 6]],
    ]


def train(opt):
    torch.manual_seed(opt.seed)
    rng = np.random.default_rng(opt.seed)
    net = dict(np.load(WORK / "stage1.npz"))
    agents = initialize(net)
    lab = Batch(opt.jobs)
    best = -np.inf
    log = []
    tic = time.monotonic()
    try:
        for it in range(opt.iters):
            s = step(
                lab,
                net,
                agents,
                opt.n,
                rng,
                min(1.1, 0.62 + it / 300),
                1.0 - 0.72 * it / opt.iters,
            )
            if it % 10 == 0 or it == opt.iters - 1:
                v = step(
                    lab, net, agents, 320, np.random.default_rng(6473723), 1.0, 0.0
                )
                log.append(np.r_[it, s, v])
                print(
                    it,
                    int(time.monotonic() - tic),
                    "train",
                    s[:4].round(3),
                    "dev",
                    v.round(3),
                    flush=True,
                )
                merit = v[4] + 0.08 * v[0] + 0.06 * v[7]
                if merit > best:
                    best = merit
                    agents[0].export(net, "grip")
                    agents[1].export(net, "enter")
                    net["grip_epoch"] = it
                    np.savez_compressed(WORK / (opt.out + ".npz"), **net)
                np.savetxt(WORK / (opt.out + ".txt"), log)
    finally:
        lab.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=4993013)
    ap.add_argument("--out", default="closed")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--iters", type=int, default=540)
    ap.add_argument("--jobs", type=int, default=9)
    train(ap.parse_args())
