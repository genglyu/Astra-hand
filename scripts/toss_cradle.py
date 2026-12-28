"""Learn the return of a rotating pen, first with all launch weights frozen.

Constrain rotation with the measured contact-free displacement, never a
release impulse. A held object at the wrong location is recorded separately.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from hand import ROOT
from pen_lab import WORK, axis
from pen_release import seed_actor
from pen_rl import Learner, random_pens
from toss_align import bases
from toss_chain import step
from toss_hold import FOLLOW, TOUCH
from toss_lab import PalmBatch, grasp, project, return_errors
from toss_policy import FINGERS, GATE, LEN, PRE, READY
from toss_robust import draw, prepare
from toss_secure import add


def extend(net):
    # New degrees of freedom around first impact and while settling.
    bases(net)
    add(net)
    for name, first, schedule in [
        ("receive", GATE, [(104, 44), (155, 54), (212, 68), (295, 118)]),
        ("touch", TOUCH, [(185, 42), (228, 65), (309, 106), (436, 162)]),
        ("settle", FOLLOW, [(359, 74), (460, 132), (582, 154)]),
    ]:
        t = np.arange(first, LEN, 2)
        rows = [*net[name + "_basis"]]
        for mid, width in schedule:
            w = (1 + np.cos(np.pi * np.clip((t - mid) / width, -1, 1))) * 0.5
            w *= np.clip((t - first) / 8, 0, 1)
            # Palm arch, flexion and lateral support on both sides. Coefficients
            # may have either sign, subject to the same firmware limits.
            for js, scales in [
                ([17], [0.23]),
                ([0, 2, 4], [0.43, 0.23, 0.24]),
                (FINGERS + 1, [0.092] * 4),
                (FINGERS + 1, [-0.079, -0.034, 0.034, 0.079]),
                ([7, 8], [0.4, 0.26]),
                ([15, 16], [0.31, 0.17]),
                ([20, 21], [0.43, 0.26]),
                ([5], [0.29]),
                ([18], [0.34]),
            ]:
                v = np.zeros((len(t), 22))
                v[:, js] = w[:, None] * scales
                rows.append(v)
        net[name + "_basis"] = np.stack(rows)
    net["cradle"] = True


def generate(lab, rng, n, shift):
    z = draw(rng, n)
    base = random_pens(rng, n)
    z[:, :4] = base
    z[:, 4:11] = 0
    z[:, 7] = 0.003
    z[:, 11:] = 1
    if shift:
        other = draw(rng, n)
        changed = rng.random(n) < shift
        z[changed] = other[changed]
    x = grasp(rng, n, 1.15)
    start = []
    for i in range(0, n, 144):
        part = slice(i, i + 144)
        s, r = lab.rollout(
            prepare(lab, z[part]), x[part], np.tile(READY, (PRE // 2, 1))
        )
        assert np.all(r[:, 0, 0] >= -1e-7)
        start.append(s[:, [-21, -1]].copy())
    q = np.concatenate(start)
    ref = project(q[:, 0, 1:30]) + rng.normal(0, 0.16, (n, 2, 2)) + z[:, None, 9:11]
    ref[rng.random(n) < 0.012] = np.nan
    return q, z, ref


class Feedback:
    def __init__(self, opt):
        self.opt = opt

    def __call__(self, actors, losses, eps, start, s, r, v):
        # Positive points reward a catch with a large angular excursion.
        # Smooth terms still give credit on runs that fail a strict criterion.
        def cost(x, scale, cap=4.0):
            return np.minimum(np.log1p((x / scale) ** 2), cap)

        dist, angle = return_errors(start, s[:, -1, 1:30])
        good = (v[:, 1] > 0) & (dist < 12.0) & (angle < 12.0)
        a = axis(s[:, [205, 288, 443, 759], 26:30])
        y = np.abs(s[:, [205, 288, 443, 759], 24]) * 1e3
        pos = s[:, [205, 288, 443, 759], 25] * 1e3
        safe = v[:, 2] * v[:, 4]
        quality = (
            1.65 * v[:, 1]
            + 2.8 * v[:, 0]
            + 1.1 * v[:, 3]
            + 1.2 * v[:, 11]
            - 0.66 * cost(v[:, 9], 1.7)
            - 0.31 * cost(v[:, 10], 0.08)
            - 0.80 * cost(angle, 20.0)
            - 0.45 * cost(dist, 25.0)
            - 0.3 * cost(v[:, 13], 14.0)
            - 0.39 * cost(v[:, 14] - 123.0, 22.0)
            - 0.84 * np.clip((v[:, 15] - 0.966) * 14, 0.0, 2.0)
            - 0.64 * np.clip((v[:, 16] - 1.05) * 6, 0.0, 2.0)
            + 0.41 * safe
        )
        if self.opt.home:
            quality += self.opt.home * (
                2.5 * good - 0.85 * cost(dist, 6.0) - 0.5 * cost(angle, 7.0)
            )
        intercept = (
            -0.42 * cost(y[:, :3], 18).mean(1)
            - 0.48 * cost(pos[:, :3] - 124.0, 22.0).mean(1)
            + 1.4 * np.clip((a[:, :3, 1].mean(1) - 0.6) / 0.4, -1.7, 1)
        )
        rotation = (
            np.clip((v[:, 6] - 24.0) / 19.0, -1.0, 1.0) * (safe * 2.65 + v[:, 1] * 2.42)
            + 0.84 * (v[:, 6] >= 40) * safe
            + 0.27 * np.clip((v[:, 5] - 82) / 47, -1, 1) * safe
        )
        if eps:
            for k, (agent, _) in actors.items():
                if k == "anchor" or (k == "lift" and not self.opt.joint):
                    continue
                extra = 0.0 if k == "settle" else intercept
                if k in ("lift", "receive"):
                    extra += rotation
                agent.learn(quality + extra - 0.048 * losses[k])
        return (
            s[:, [-21, -1]].copy(),
            good,
            np.r_[
                v[:, :5].mean(0),
                good.mean(),
                np.median(v[:, [5, 6, 7, 8, 9, 15, 16]], axis=0),
                np.median(dist),
                np.median(angle),
                np.mean(quality + rotation + intercept),
            ],
        )


def init(opt):
    net = dict(np.load(opt.start))
    if "cradle" not in net:
        extend(net)
    actors = {}
    for name, std, lr in [
        ("anchor", 0.0, 0.0),
        ("lift", 0.022 if opt.joint else 0.0, 0.00019),
        ("receive", 0.067, 0.00069),
        ("touch", 0.12, 0.00114),
        ("settle", 0.106, 0.00114),
    ]:
        key = "lift_lateral" if name == "anchor" else name + "_basis"
        d = {"anchor": 21, "lift": 13, "receive": 23, "touch": 30, "settle": 30}[name]
        a = Learner(d, len(net[key]), lr * opt.rate)
        if name + "_layers" in net:
            seed_actor(net, a, name)
        else:
            with torch.no_grad():
                a.actor[-1].weight.zero_()
                a.actor[-1].bias.zero_()
        a.export(net, name)
        actors[name] = (a, std * opt.rate**0.55)
    return net, actors


def train(opt):
    torch.manual_seed(opt.seed)
    rng = np.random.default_rng(opt.seed)
    net, actors = init(opt)
    lab = PalmBatch(opt.jobs)
    goal = Feedback(opt)
    history = []
    tic = time.monotonic()
    best = -np.inf
    try:
        dev = generate(lab, np.random.default_rng(142591), 240, opt.shift)
        start, z, ref = generate(lab, rng, opt.bank, opt.shift)
        for i in range(opt.iters + 1):
            if i % 15 == 0 or i == opt.iters:
                _, _, v = step(
                    lab,
                    net,
                    actors,
                    *dev,
                    dev[0],
                    np.random.default_rng(468661),
                    0.0,
                    goal,
                )
                history.append(np.r_[i, v])
                print(i, round(time.monotonic() - tic), "dev", v.round(3), flush=True)
                np.savetxt(WORK / (opt.out + ".txt"), history)
                merit = (
                    v[0]
                    + 0.61 * v[1]
                    + 0.023 * v[-1]
                    + opt.home * (v[5] - 0.002 * (v[-2] + v[-3]))
                )
                if merit > best:
                    best = merit
                    target = net.copy()
                    for key, (a, _) in actors.items():
                        a.export(target, key)
                    target["cradle_epoch"] = i
                    np.savez_compressed(WORK / (opt.out + ".npz"), **target)
            if i == opt.iters:
                break
            k = rng.choice(len(z), opt.n, False)
            step(
                lab,
                net,
                actors,
                start[k],
                z[k],
                ref[k],
                start[k],
                rng,
                1 - 0.76 * i / opt.iters,
                goal,
            )
    finally:
        lab.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--start", type=Path, default=ROOT / "models/pen_toss_rotate.npz")
    p.add_argument("--joint", action="store_true")
    p.add_argument("--home", type=float, default=0.0)
    p.add_argument("--shift", type=float, default=0.0)
    p.add_argument("--rate", type=float, default=1.0)
    p.add_argument("--out", default="toss_cradle")
    p.add_argument("--jobs", type=int, default=5)
    p.add_argument("--iters", type=int, default=870)
    p.add_argument("--bank", type=int, default=3600)
    p.add_argument("--n", type=int, default=160)
    p.add_argument("--seed", type=int, default=15326809)
    train(p.parse_args())
