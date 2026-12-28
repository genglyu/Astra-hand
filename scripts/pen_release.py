"""Learn controlled release and regrasp under load, then transfer to the first turn."""

import argparse
import time

import numpy as np
import torch
from pen_catch import metrics
from pen_grip import established, initialize
from pen_lab import WORK, axis
from pen_policy import SAMPLE, first_obs, held_obs, motion
from pen_rl import Learner, camera, cycle_score, phase
from pen_slots import lab_for
from spin import FWD


def seed_actor(source, agent, name):
    layers = [m for m in agent.actor if isinstance(m, torch.nn.Linear)]
    with torch.no_grad():
        for i, layer in enumerate(layers):
            w = torch.FloatTensor(source[f"{name}_w{i}"].T)
            b = torch.FloatTensor(source[f"{name}_b{i}"])
            layer.weight.zero_()
            layer.bias.zero_()
            layer.weight[: w.shape[0], : w.shape[1]].copy_(w)
            layer.bias[: b.shape[0]].copy_(b)


def initialize_release(net):
    _, enter = initialize(net)
    # Allow momentary unloading via the lateral joints, including a short
    # interval before the large MCP translation of the pre-trained catch.
    aa = np.zeros((8, 120, 22))
    for i, (a, b) in enumerate(((0, 8), (8, 17), (17, 28), (28, 38))):
        aa[2 * i, a:b, 14] = -0.115
        aa[2 * i, a:b, 19] = 0.115
        aa[2 * i + 1, a:b, [13, 18]] = 0.38
    net["grip_basis"] = np.concatenate([net["grip_basis"], aa])
    net["grip_base"] = net["catch_base"].copy()
    net["grip_base"][:10, 14] -= 0.052
    net["grip_base"][:10, 19] += 0.061
    grasp = Learner(16, len(net["grip_basis"]), 0.00125)
    seed_actor(net, grasp, "catch")
    return grasp, enter


def step(lab, net, agents, n, rng, amp, explore, entry):
    z, x, look = established(lab, rng, n, amp)
    memory = np.clip(z[:, 1] + rng.normal(0.0, 0.95, n), -17.8, 17.8)
    cold = rng.random(n) < 0.14
    memory[cold] = 0.0

    def enc(q):
        return q + rng.normal(0.0, 0.00052, q.shape)

    initial, h = held_obs(net, camera(look, rng, net=net), enc(x[:, 1:23]), memory)
    p0 = agents[0].act(h, (0.117 if not entry else 0.069) * explore)
    ids = np.arange(n)
    s, r = lab.rollout(ids, x, motion(net, "grip", p0))
    a = axis(s[:, :, 26:30])
    low = np.hypot(a @ FWD, a[:, :, 1]).min(1)
    ready, t = metrics(s, r, z)
    alive = (low > 0.08) & (t[:, -3] <= 1.0) & (t[:, -2] < 1.3)
    release = (r[:, :100, 1] < 1.0e-6).sum(1)
    success = (t[:, -1] > 0) & alive
    position = np.linalg.norm(t[:, :3], axis=1)
    prep_score = (
        ready
        + 0.78 * alive
        + 0.6 * np.clip((low - 0.08) / 0.08, -1.0, 1.0)
        - 0.2 * np.minimum(3.0, abs(t[:, 0]) / 4.0)
        - 0.008 * np.square(p0).sum(1)
    )
    score = prep_score
    if entry:
        px = camera(s[:, SAMPLE - 1, 1:30], rng, drop=0.04, net=net)
        obs = first_obs(net, initial, memory, px, enc(s[:, -1, 1:23]))
        f = phase(s[:, -1, 1:30])
        p1 = agents[1].act(obs, 0.119 * explore)
        s, r = lab.rollout(ids, s[:, -1].copy(), motion(net, "enter", p1))
        reward, good, parts = cycle_score(s, r, z, f)
        err = phase(s[:, -1, 1:30]) - phase(x[:, 1:30])
        success = alive & good & (np.cos(err) > np.cos(np.pi / 4))
        score = reward + 1.2 * success + 0.72 * alive - 0.008 * np.square(p1).sum(1)
        score -= 0.27 * np.minimum(parts[:, -1], 3.0)
        if explore:
            agents[1].learn(score)
    if explore:
        agents[0].learn(score + 0.48 * prep_score if entry else score)
    return np.r_[
        score.mean(),
        alive.mean(),
        success.mean(),
        success[~cold].mean(),
        *(success[(~cold) & (sg * z[:, 1] > 10.0)].mean() for sg in (-1, 1)),
        success[cold].mean(),
        np.median(position[~cold]),
        np.median(t[~cold, 3]),
        np.median(release),
        np.median(low),
    ]


def train(opt):
    torch.manual_seed(opt.seed)
    rng = np.random.default_rng(opt.seed)
    net = dict(np.load(WORK / (opt.init + ".npz")))
    agents = initialize_release(net)
    lab = lab_for(net, opt.jobs)
    begin = time.monotonic()
    best = -np.inf
    hist = []
    try:
        for it in range(opt.iters):
            entry = it >= opt.pre
            if it == opt.pre:
                seed_actor(net, agents[0], "grip")
                agents[0].oa = torch.optim.Adam(
                    agents[0].actor.parameters(), lr=0.00058
                )
                best = -np.inf
            explore = (
                1.0 - 0.62 * it / opt.pre
                if not entry
                else 1.0 - 0.68 * (it - opt.pre) / (opt.iters - opt.pre)
            )
            amp = min(1.06, 0.62 + it / 260.0)
            t = step(lab, net, agents, opt.n, rng, amp, explore, entry)
            if it % 10 == 0 or it == opt.iters - 1 or it == opt.pre - 1:
                v = step(
                    lab,
                    net,
                    agents,
                    288,
                    np.random.default_rng(942371),
                    1.0,
                    0.0,
                    entry,
                )
                hist.append(np.r_[it, t, v])
                print(
                    it,
                    int(time.monotonic() - begin),
                    "entry",
                    entry,
                    "train",
                    t[:4].round(3),
                    "dev",
                    v.round(3),
                    flush=True,
                )
                merit = v[3] + 0.13 * v[0] + 0.04 * v[6] if entry else v[3] + 0.5 * v[0]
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
    ap.add_argument("--init", default="stage1")
    ap.add_argument("--out", default="regrasp")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--jobs", type=int, default=9)
    ap.add_argument("--pre", type=int, default=300)
    ap.add_argument("--iters", type=int, default=810)
    ap.add_argument("--seed", type=int, default=53362331)
    train(ap.parse_args())
