"""PPO on unknown passive pens. The two residual actors are small CPU networks."""

import argparse
import time
from pathlib import Path

import mujoco as mj
import numpy as np
from hand import ROOT
from pen_lab import WORK
from pick_lab import Jig, path
from pick_learn import HIST, MODEL, draw, labels
from pick_shape import load, yaw
from pinch_policy import FORCE, GATES, blend, correction, policy, sense

OUT = ROOT / "models/pinch.npz"


def authority(bench, g):
    # Convert virtual fingertip forces into physically available target increments.
    m, d = bench.m, bench.const
    d.qpos[:23] = np.r_[0.1, g.close]
    mj.mj_forward(m, d)
    lift = np.zeros((7, 22))
    lift[0] = g.load * 0.39
    center = g.xyz.copy()
    center[2] = 0.106 - center[2] * 0.001
    center[:2] *= 0.001
    J = np.zeros((3, m.nv))
    n, u, _ = yaw(g.yaw).T
    for k, (key, s, b, a) in enumerate(
        zip(("thumb", "index", "middle"), [-1.0, 1.0, 1.0], [0, 5, 9], [5, 9, 13])
    ):
        p = center + 0.001 * (u * g.line[k] + s * 6 * n)
        mj.mj_jac(m, d, J, None, p, m.body("right_" + key + "_DP").id)
        lift[1 + k, b:a] = 0.17 * g.load[b:a]
        lift[4 + k, b:a] = -0.26 * J[2, b + 1 : a + 1] / bench.gain[b:a]
    return lift


def bases(net, lab, grips):
    for a, g in grips.items():
        net["basis_" + str(int(a))] = authority(lab, g)


def score(st, r, x, settings, u, basis_cost):
    flags, tip = labels(st, r, x)
    ok = flags[:, 0]
    # Denser rewards during capture support credit assignment before lifting.
    support = (tip[:, :, 0] & (tip[:, :, 1] | tip[:, :, 2])).astype(float)
    likelihood = support[:, 440:670].mean(1)
    three = tip[:, 485:655].all(-1).mean(1)
    center = (st[:, -1, 24:27] - x[:, 24:27]) * 1e3 - [0, 0, 85.0]
    err = np.linalg.norm(center, axis=1)
    angle = flags[:, 6]
    depth = flags[:, 4]
    energy = (r[:, 410:, -3:].sum(-1).clip(0.0, 7.0) ** 2).mean(-1)
    velocity = np.square(np.diff(u[:, 335:, :13], axis=1) * 1.0e3).sum(-1).mean(-1)
    bad = np.clip((depth - 0.50) * 1.4, 0.0, 2.0)
    reward = (
        2.7 * ok
        + 1.2 * np.clip((flags[:, 2] - 6.0) / 85.0, 0, 1)
        + 0.95 * likelihood
        + 0.24 * three
        + 0.54 * support[:, -180:].mean(1)
        - 0.14 * np.minimum(4.0, np.log1p(err))
        - 0.25 * np.minimum(2.0, angle / 0.065)
        - bad
        - 0.025 * energy
        - 0.055 * velocity
        - 0.048 * basis_cost
    )
    return reward, np.column_stack(
        [
            ok,
            flags[:, 1],
            likelihood,
            three,
            err,
            angle,
            depth,
            energy,
            velocity,
            flags[:, 3],
        ]
    )


def step(
    net,
    actors,
    bench,
    grips,
    rng,
    n,
    std,
    baseline=False,
    miss=0.035,
    stress=0.37,
    touch=None,
    log=False,
    *,
    force=FORCE,
    freeze_signals=False,
):
    ms, x, c, bias = draw(rng, n, bench, grips, miss, stress)
    gs = [grips[a] for a in c[:, 0]]
    defaults = np.stack([g.close for g in gs])
    profile = np.stack([path(g, bench.weight, h, force) for g, h in zip(gs, c[:, 4])])
    base = np.stack([net["basis_" + str(int(a))] for a in c[:, 0]])
    delay = c[:, 9].astype(int)
    switches = rng.random(n) < (0.44 if touch is None else float(touch))
    data = []
    t0 = 0
    cur = x
    command = profile.copy()
    prior = np.zeros((n, 7))
    cost = np.zeros(n)
    for gate, t in enumerate([*GATES, len(profile[0])]):
        target = command[:, t0:t].copy()
        j = np.maximum(0, np.arange(t0, t) - delay[:, None])
        target[:, :, :22] = command[np.arange(n)[:, None], j, :22]
        st, r = bench.run(ms, cur, target)
        data.append((st, r))
        cur = st[:, -1]
        if gate == len(GATES):
            break
        history = (
            st[:, -1 - HIST, 2:15]
            + bias[:, None, :]
            + rng.normal(0.0, 0.0004, (n, 4, 13))
        )
        bits = np.where(
            switches[:, None],
            np.logical_xor(r[:, -1, -3:] > 0.095, rng.random((n, 3)) < 0.014),
            -1.0,
        )
        obs = sense(net, gate, c[:, 0], defaults, history, bits, prior)
        if freeze_signals:
            # Fixed within each shape. Means are estimated only on the training split.
            obs = np.stack([net[f"average_{int(gate)}_{int(a)}"] for a in c[:, 0]])
        if baseline:
            action = np.zeros_like(prior)
        elif actors is None:
            action = policy(net, gate, obs)
        else:
            action = np.tanh(actors[gate].act(obs, std))
        # A short ramp protects the drive velocity limits.
        blend_1 = blend(np.arange(t, len(command[0])), gate)
        change = correction(action - prior, base)
        command[:, t:, :22] += blend_1[None, :, None] * change[:, None]
        command[:, t:, :22] = command[:, t:, :22].clip(*bench.limits.T)
        cost += np.square(action).mean(1)
        prior = action
        t0 = t
    st = np.concatenate([b[0] for b in data], 1)
    r = np.concatenate([b[1] for b in data], 1)
    ret, info = score(st, r, x, c, command, cost)
    if std:
        for a in actors:
            a.learn(ret)
    if log:
        return c, st, r, command, info, switches
    return np.r_[
        ret.mean(), info[:, :4].mean(0), np.median(info[:, 4:7], 0), info[:, 7:].mean(0)
    ]


def train(opt):
    import torch
    from pen_rl import Learner

    torch.manual_seed(opt.seed)
    torch.set_num_threads(1)
    rng = np.random.default_rng(opt.seed)
    lab = Jig(opt.jobs)
    net = dict(np.load(MODEL))
    grips = load()
    bases(net, lab, grips)
    actors = [Learner(net["mean"].size + 4 + 7, 7, 0.0019) for _ in GATES]
    best = -np.inf
    tic = time.monotonic()
    try:
        for i in range(opt.epochs + 1):
            if i % 15 == 0 or i == opt.epochs:
                v = step(
                    net,
                    actors,
                    lab,
                    grips,
                    np.random.default_rng(842301),
                    opt.dev,
                    0,
                    baseline=i == 0,
                )
                print(i, round(time.monotonic() - tic), v.round(4), flush=True)
                score = v[1] + 0.18 * v[2] + 0.015 * v[0]
                if score > best:
                    best = score
                    for j, a in enumerate(actors):
                        a.export(net, "stage" + str(j))
                    net["ppo_epoch"] = i
                    np.savez_compressed(opt.save, **net)
            if i < opt.epochs:
                scale = 0.32 + 0.06 * np.cos(np.pi * i / opt.epochs)
                step(net, actors, lab, grips, rng, opt.n, scale)
    finally:
        lab.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=144)
    ap.add_argument("--dev", type=int, default=320)
    ap.add_argument("--seed", type=int, default=48789141)
    ap.add_argument("--jobs", type=int, default=9)
    ap.add_argument("--epochs", type=int, default=720)
    ap.add_argument("--save", type=Path, default=WORK / "pinch.npz")
    train(ap.parse_args())
