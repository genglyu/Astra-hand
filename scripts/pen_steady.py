"""PPO for later revolutions, initialized from the 5-turn policy.

Training begins at the fifth boundary of a natural roll-out. Reinforce angular
coverage, center control and feedback without increasing the motion budget.
"""

import argparse
import time

import numpy as np
import torch
from pen_judge import EDGE
from pen_lab import WORK, Batch, axis
from pen_policy import JOINT_LAGS, LAGS, motion, run_net, turn_obs
from pen_release import seed_actor
from pen_rl import Learner, camera, cycle_score, phase
from pen_turn import energy, finish, learn


def play(engine, net, actor, bank, ind, rng, noise, cycles):
    z = bank["z"][ind]
    phi0 = bank["zero"][ind]
    x = bank["last"][ind]
    p = bank["turn_images"][ind]
    q = bank["turn_angles"][ind]
    mem = bank["memory"][ind]
    ids = engine.prepare(z)
    alive = np.ones(len(ind), bool)
    offset = rng.normal(0, 0.13, (len(ind), 1, 1, 2))
    drift = rng.normal(0, 0.00025, (len(ind), 1, 22))
    items = []
    stats = []
    for i in range(cycles):
        pixels = camera(p, rng, drop=0.122) + offset
        joint = q + drift + rng.normal(0.0, 0.00046, q.shape)
        h = turn_obs(net, mem, pixels, joint, 4)
        action = actor.act(h, 0.070 * noise)
        prior = run_net(net, "turn", h)
        start = phase(x[:, 1:30])
        s, r = engine.rollout(ids, x, motion(net, "turn", action))
        val, ok, part = cycle_score(s, r, z, start)
        ok &= np.cos(phase(s[:, -1, 1:30]) - phi0) > np.cos(np.pi / 4)
        w, j, t = energy(s, r)
        # Maintain a generous projection margin, also when the pen drifts.
        a = axis(s[:, -1, 26:30])
        c = s[:, -1, 23:26] * 1e3 + a * z[:, 1:2]
        off = np.minimum(
            3.0, np.log1p(((c[:, 0] - 7.9) / 2.9) ** 2 + ((c[:, 2] - 142.0) / 2.5) ** 2)
        )
        reward = (
            val
            + 0.68 * ok
            + 0.52 * np.clip((part[:, 1] - 0.11) / 0.095, -1.0, 1.0)
            - 0.19 * off
            - 1.65 * w
            - 0.021 * j
            - 0.68 * t
            - 0.23 * np.square(action - prior).sum(1)
        )
        items.append((h, actor.u, actor.mu, reward, alive, ok, alive & ok))
        if alive.any():
            stats.append(np.column_stack([reward, part[:, 1], off, w, j, t])[alive])
        alive = alive & ok
        x = s[:, -1].copy()
        p = s[:, -1 - LAGS, 1:30].copy()
        q = s[:, -1 - JOINT_LAGS, 1:23].copy()
    if not noise:
        s, r = engine.rollout(ids, x, net["rest"])
        stop = finish(s, r, z, phi0)
    else:
        stop = alive
        learn(actor, items, stop)
    ok = alive & stop
    return (
        np.r_[
            ok.mean(),
            alive.mean(),
            ok[z[:, 1] < -10].mean(),
            ok[z[:, 1] > 10].mean(),
            np.vstack(stats).mean(0),
        ],
        alive,
        x,
        p,
        q,
    )


def train(opt):
    start = time.monotonic()
    torch.manual_seed(opt.seed)
    rng = np.random.default_rng(opt.seed)
    bank = dict(np.load(WORK / (opt.bank + ".npz")))
    valid = np.flatnonzero(bank["valid"])
    dev = valid[: opt.dev]
    train = valid[opt.dev :]
    keys = ("last", "turn_images", "turn_angles")
    fixed = {k: bank[k].copy() for k in keys}
    net = dict(np.load(EDGE))
    actor = Learner(42, len(net["turn_basis"]), 0.00055)
    seed_actor(net, actor, "turn")
    lab = Batch(opt.jobs)
    log = []
    best = -np.inf
    try:
        for i in range(opt.iters + 1):
            if i % 20 == 0 or i == opt.iters:
                v = play(
                    lab, net, actor, bank, dev, np.random.default_rng(284162), 0, 15
                )[0]
                log.append(np.r_[i, v])
                merit = v[0] + 0.09 * min(v[2], v[3]) + 0.032 * v[4] + 0.15 * v[5]
                print(i, round(time.monotonic() - start), "dev", v.round(3), flush=True)
                if merit > best:
                    out = {}
                    actor.export(out, "steady")
                    out["steady_epoch"] = i
                    best = merit
                    np.savez_compressed(WORK / (opt.out + ".npz"), **out)
                if i == opt.snapshot:
                    np.savez_compressed(WORK / f"{opt.out}_{i}.npz", **out)
                np.savetxt(WORK / (opt.out + ".txt"), log)
            if i == opt.iters:
                break
            idx = rng.choice(train, opt.n, False)
            _stats, ok, *updated = play(
                lab, net, actor, bank, idx, rng, 1 - 0.72 * i / opt.iters, 3
            )
            for name, value in zip(keys, updated, strict=True):
                bank[name][idx[ok]] = value[ok]
                bank[name][idx[~ok]] = fixed[name][idx[~ok]]
            back = idx[rng.random(len(idx)) < 0.21]
            for name in keys:
                bank[name][back] = fixed[name][back]
    finally:
        lab.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank", default="latebank")
    p.add_argument("--out", default="steady")
    p.add_argument("--snapshot", type=int, default=-1)
    p.add_argument("--seed", type=int, default=30952892)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--dev", type=int, default=184)
    p.add_argument("--n", type=int, default=104)
    p.add_argument("--iters", type=int, default=360)
    train(p.parse_args())
