"""Learn to stabilize a carry from actual pickup states under changing loads."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from hand import ROOT, axis
from pen_catch import ppo
from pen_lab import WORK
from pen_rl import Learner
from pick_lab import Jig
from pick_shape import load
from pinch_train import step


def collect(opt):
    lab = Jig(opt.jobs)
    rng = np.random.default_rng(opt.seed)
    net = dict(np.load(opt.pick))
    grips = load()
    blocks = []
    start = monotonic()
    try:
        for i in range(0, opt.count, 96):
            n = min(96, opt.count - i)
            c, s, r, u, y, _ = step(
                net,
                None,
                lab,
                grips,
                rng,
                n,
                0.0,
                miss=0.0,
                stress=0.12,
                touch=False,
                log=True,
            )
            take = np.flatnonzero(y[:, 0])
            mats = lab.bodies[:n]
            a = np.stack([m.actuator_gainprm[:22, 0] for m in mats])
            time = np.array([m.geom("barrel").solref[0] for m in mats])
            row = {
                "x": s[:, -1],
                "base": u[:, -1],
                "config": c,
                "gains": a,
                "soft": time,
                "history": s[:, -41::20, 2:15],
                "initial": r[:, -40:, -3:].mean(1),
            }
            blocks.append({k: v[take] for k, v in row.items()})
            if i % 960 == 0:
                print(i, len(take), round(monotonic() - start, 1), flush=True)
    finally:
        lab.close()
    data = {k: np.concatenate([x[k] for x in blocks]) for k in blocks[0]}
    np.savez_compressed(opt.data, **data)
    print("accepted starts", len(data["x"]), opt.count, flush=True)


def experiment(lab, net, actor, bank, rng, std=0.0, length=16, baseline=False):
    from hold_policy import RAMP, STEP, signals
    from pinch_policy import correction

    c = bank["config"]
    n = len(c)
    ms = lab.prepare(np.c_[c[:, 1:4], np.full(n, 0.325)])
    for m, a, s in zip(ms, bank["gains"], bank["soft"]):
        m.actuator_gainprm[:22, 0] = a
        m.actuator_biasprm[:22, 1] = -a
        m.geom("barrel").solref[0] = s
    yaw = c[:, 0]
    base = bank["base"]
    gs = load()
    close = np.stack([gs[k].close[:13] for k in yaw])
    basis = np.stack([net["basis_" + str(int(k))] for k in yaw])
    x = bank["x"]
    anchor = x[:, 24:27].copy()
    old_axis = axis(x[:, 27:31])
    pressure = np.zeros((n, 7))
    offset = np.zeros((n, 22))
    prior = np.tile(base[:, None, :22], (1, 7, 1))
    lag = c[:, 9].astype(int)
    late = 7 + np.arange(STEP) - lag[:, None]
    bias = rng.normal(0.0, 0.00029, (n, 13))
    first = x[:, 2:15] + bias + rng.normal(0.0, 0.00037, (n, 13))
    pair = np.stack([first, first], axis=1)
    # Endpoints are sampled on the original jig. A changing gravity vector
    # in its wrist frame approximates arm accelerations and wrist rotation.
    peak = rng.uniform([-0.9, -1.0, -0.6], [0.9, 1.0, 0.6], (n, 3))
    freq = rng.uniform(1.0, 3.5, (n, 1))
    traction = rng.uniform([-5.9, -1.0, 0.2], [-2.0, 3.5, 1.7], (n, 3))
    traction *= np.isin(yaw, [0, -15])[:, None] * rng.uniform(0.0, 1.05, (n, 1))
    records = []
    rewards = []
    survived = np.ones(n, dtype=bool)
    drifts = []
    for t in range(length):
        if baseline:
            action = pressure
        else:
            obs = signals(yaw, close, base[:, :13], first, pair, pressure)
            action = np.tanh(actor.act(obs, std))
            if std:
                records.append((obs, actor.u, actor.mu, survived.copy()))
        pressure = action
        nxt = correction(action, basis)
        u = np.tile(base[:, None, :], (1, STEP, 1))
        u[:, :, :22] += offset[:, None] + RAMP[None, :, None] * (nxt - offset)[:, None]
        u[:, :, :22] = u[:, :, :22].clip(*lab.limits.T)
        penalty = (nxt - offset) ** 2
        offset = nxt
        ramp = 0.5 - 0.5 * np.cos(np.pi * min(1.0, (t + 0.5) / 14))
        gravity = (
            peak * np.sin(freq * (t + 0.5) * 0.29) + traction * ramp - [0, 0, 9.81]
        )
        for m, g in zip(ms, gravity):
            m.opt.gravity[:] = g
        buf = np.concatenate([prior, u[:, :, :22]], axis=1)
        prior = buf[:, -7:]
        u[:, :, :22] = buf[np.arange(n)[:, None], late]
        s, r = lab.run(ms, x, u)
        x = s[:, -1].copy()
        pair = (
            s[:, [-21, -1], 2:15] + bias[:, None] + rng.normal(0.0, 0.00037, (n, 2, 13))
        )
        drift = np.linalg.norm((x[:, 24:27] - anchor) * 1.0e3, axis=1)
        angle = np.linalg.norm(axis(x[:, 27:31]) - old_axis, axis=1)
        touches = r[:, :, -3:] > 0.055
        coverage = (touches[:, :, 0] & np.any(touches[:, :, 1:], axis=2)).mean(1)
        force = r[:, :, -3:].sum(2)
        dep = -r[:, :, 0].min(1) * 1e3
        good = (coverage > 0.87) & (drift < 4.0) & (angle < 0.16) & (dep < 1.3)
        survived &= good
        reward = (
            1.45 * good
            + 0.55 * coverage
            + survived
            - 0.48 * np.minimum(2.0, np.log1p(drift / 0.65))
            - 0.32 * np.clip(angle / 0.048, 0, 2)
            - 0.016 * np.minimum(40.0, np.square(force).mean(1))
            - 0.31 * np.maximum(0.0, np.minimum(dep - 0.5, 1.5))
            - 0.071 * np.square(action).sum(1)
            - 18.0 * penalty.sum(1)
        )
        rewards.append(reward)
        drifts.append(drift)
    if std:
        traces = np.stack(rewards)
        for k in range(length - 2, -1, -1):
            traces[k] += 0.82 * traces[k + 1]
        h, u, mu, valid = zip(*records)
        ix = np.hstack(valid)
        ppo(
            actor.actor,
            actor.critic,
            actor.oa,
            actor.oc,
            np.vstack(h)[ix],
            torch.cat(u)[ix],
            traces.ravel()[ix],
            torch.cat(mu)[ix],
            std,
            epochs=5,
        )
    return np.column_stack(
        [
            survived,
            np.mean(rewards, 0),
            np.median(drifts, 0),
            np.max(drifts, 0),
            force.mean(1),
        ]
    )


def train(opt):
    torch.manual_seed(opt.seed)
    rng = np.random.default_rng(opt.seed)
    lab = Jig(opt.jobs)
    net = dict(np.load(opt.pick))
    data = dict(np.load(opt.data))
    val = np.arange(len(data["x"])) % 7 == 0
    ix = np.flatnonzero(~val)
    valid = np.flatnonzero(val)[:256]

    def cases(j):
        return {k: v[j] for k, v in data.items()}

    weight = 1.0 + 1.7 * np.isin(data["config"][ix, 0], [45, 30, 15, -60])
    weight /= weight.sum()
    actor = Learner(61, 7, 0.00114)

    def test(off):
        a = experiment(
            lab,
            net,
            actor,
            cases(valid),
            np.random.default_rng(8445),
            length=31,
            baseline=off,
        )
        g = data["config"][valid, 0]
        return np.r_[
            a[:, 0].mean(),
            a[:, 1].mean(),
            np.median(a[:, 2]),
            a[:, 4].mean(),
            [a[g == k, 0].mean() for k in sorted(set(g))],
        ]

    start = monotonic()
    best = -np.inf
    try:
        print("hold raw", test(True).round(3), flush=True)
        for i in range(1, opt.epochs + 1):
            batch = cases(rng.choice(ix, opt.n, p=weight))
            perf = experiment(
                lab,
                net,
                actor,
                batch,
                rng,
                std=0.20 - 0.13 * i / opt.epochs,
                length=14 if i < 200 else 21,
            )
            if i == 1 or i % 30 == 0 or i == opt.epochs:
                score = test(False)
                print(
                    "hold",
                    i,
                    round(monotonic() - start, 1),
                    np.round([perf[:, 0].mean(), perf[:, 1].mean()], 3),
                    score.round(3),
                    flush=True,
                )
                quality = (
                    score[0] + score[-1] * 0.16 + score[1] * 0.065 - score[2] * 0.033
                )
                if quality > best:
                    best = quality
                    actor.export(net, "carry")
                    net["carry_epoch"] = i
                    np.savez_compressed(opt.out, **net)
    finally:
        lab.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=880427)
    p.add_argument("--jobs", type=int, default=14)
    p.add_argument("--count", type=int, default=6720)
    p.add_argument("--data", type=Path, default=WORK / "hold_bank.npz")
    p.add_argument("--out", type=Path, default=WORK / "hold.npz")
    p.add_argument("--pick", type=Path, default=ROOT / "models/pinch.npz")
    p.add_argument("--collect", action="store_true")
    p.add_argument("--epochs", type=int, default=640)
    p.add_argument("--n", type=int, default=96)
    opts = p.parse_args()
    torch.set_num_threads(1)
    if opts.collect:
        collect(opts)
    else:
        train(opts)


if __name__ == "__main__":
    main()
