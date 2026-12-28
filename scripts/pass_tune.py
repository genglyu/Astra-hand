"""On-policy PPO for delayed visual/encoder feedback during steady turns."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from hand import axis
from pass_cycle import FLEX, STEP, blend, state
from pass_lab import Wrist, held_out
from pass_train import dataset, rollout, select
from pen_catch import ppo
from pen_condition import augment, turn
from pen_lab import WORK
from pen_policy import motion, run_net, turn_obs
from pen_rl import Learner, camera, cycle_score, phase
from pen_turn import energy, finish
from spin import FWD
from spin_bank import project


def stack(rows):
    return {k: np.concatenate([a[k] for a in rows]) for k in rows[0]}


def start(net, bank, lab, rng):
    scores, _, data = rollout(lab, net, None, bank, rng, nturn=1, trace=True)
    s = data[-1]
    s["started"] = scores[1]
    s["index"] = np.ones(len(scores[1]), dtype=int)
    return s


def base(net, arr):
    d, p, q, k = arr["d"], arr["pixels"], arr["enc"], arr["index"]
    h = augment(turn_obs(net, d[:, 1], p, q, k), d)
    primary = run_net(net, "turn", h)
    first = k == 1
    if first.any():
        primary[first] = run_net(net, "follow", h[first])
    return motion(net, "turn", primary)


def reset(lab, arr):
    lab.begin(arr)
    lab.fifo[:] = arr["fifo"]


def labels(net, lab, arr):
    # A phase template from the training partition. Only image and encoder
    # deviations from these samples are used by the on-device controller.
    reset(lab, arr)
    s, _r = lab.segment(base(net, arr))
    pc = project(s[:, :, 1:30])
    pix = np.concatenate([arr["pixels"][:, -2:], pc[:, 19::40]], 1).reshape(
        len(pc), 14, 4
    )
    enc = np.concatenate([arr["history"], s[:, 19::20, 1:23]], 1)
    t = np.arange(12)[:, None] + np.arange(2)
    net["loop_px"] = np.nanmedian(pix[:, t], 0)
    net["loop_q"] = np.median(
        enc[:, 2 * np.arange(12)[:, None] + np.arange(2), :][:, :, :, FLEX], 0
    )


def sensors(s, d, rng, bias):
    p = camera(s[:, 19::40, 1:30], rng, sigma=0.19, drop=0.0)
    a = axis(s[:, 19::40, 26:30])
    miss = 0.12 + 0.27 * (a[..., 2] < -0.11) + 0.29 * (abs(a[..., 1]) > 0.60)
    p[rng.random(miss.shape) < miss] = np.nan
    b = s[:, 19::20, 1:23]
    q = b + bias + rng.normal(0.0, 0.00043, b.shape)
    return p, q


def one(net, agent, lab, arr, rng, std=0.0, disabled=False):
    reset(lab, arr)
    target = base(net, arr)
    views = arr["pixels"][:, -2:]
    pairs = arr["history"]
    n = len(target)
    old = np.zeros((n, len(FLEX)))
    records = []
    steps = []
    for t in range(0, 480, STEP):
        if t < 440 and not disabled:
            h = state(net, t, arr["d"], views, pairs, old)
            mu = agent.act(h, std) if agent is not None else run_net(net, "loop", h)
            action = np.tanh(mu)
            if std:
                records.append((h, agent.u, agent.mu))
        else:
            action = np.zeros_like(old)
        window = target[:, t // 2 : t // 2 + STEP // 2]
        u = blend(net, window, old, action)
        old = action
        s, r = lab.segment(u)
        p, pairs = sensors(s, arr["d"], rng, arr["bias"])
        views = np.concatenate([views[:, -1:], p], axis=1)
        steps.append((s, r, p, pairs))
    s, r, p, q = (np.concatenate([a[j] for a in steps], axis=1) for j in range(4))
    phi = phase(arr["x"][:, 1:30])
    score, ok, parts = cycle_score(s, r, arr["z"], phi)
    angle = np.unwrap(np.column_stack([phi, phase(s[:, :, 1:30])]), axis=1)
    total = arr["total"] + (angle[:, -1] - angle[:, 0]) / (2 * np.pi)
    delta = abs(total - (arr["index"] + 1))
    w, m, b = energy(s, r)
    # Reinforce a large, observable loop and a repeatable condition for the
    # next turn. Penalize mechanical work, joint speed integral and torque.
    radius = parts[:, 1]
    low = np.hypot(axis(s[:, -1, 26:30]) @ FWD, axis(s[:, -1, 26:30])[:, 1])
    reward = (
        score
        + 1.04 * ok
        + 1.35 * np.clip((radius - 0.125) / 0.099, -1.0, 1.0)
        + 0.38 * np.clip((low - 0.19) / 0.12, -1.0, 1.0)
        - 1.85 * w
        - 0.022 * m
        - 0.79 * b
        - 0.57 * np.minimum(delta * 11, 2.0)
    )
    if std:
        h, u, mu = zip(*records)
        ppo(
            agent.actor,
            agent.critic,
            agent.oa,
            agent.oc,
            np.vstack(h),
            torch.cat(u),
            np.tile(reward, len(h)),
            torch.cat(mu),
            std,
            epochs=5,
        )
    next = dict(
        arr,
        x=lab.x.copy(),
        history=q[:, -2:],
        pixels=p[:, -4:],
        enc=q[:, [-4, -1]],
        command=lab.last.copy(),
        fifo=lab.fifo.copy(),
        index=arr["index"] + 1,
        total=total,
        started=arr["started"] & ok & (delta < 0.125),
    )
    return next, np.r_[
        ok.mean(), next["started"].mean(), reward.mean(), np.median(radius)
    ]


def loop(net, agent, lab, a, rng, disabled=False):
    stages = []
    report = []
    for _ in range(4):
        stages.append(a)
        a, measure = one(net, agent, lab, a, rng, disabled=disabled)
        report.append(measure)
    reset(lab, a)
    h = turn(net, a["d"], a["pixels"], a["enc"], 5)
    cmd = motion(net, "brake", run_net(net, "brake", h))
    s, r = lab.segment(cmd)
    final = finish(s, r, a["z"], a["origin"])
    end = np.unwrap(
        np.column_stack([phase(a["x"][:, 1:30]), phase(s[:, :, 1:30])]), axis=1
    )
    ok = final & (abs(a["total"] + (end[:, -1] - end[:, 0]) / (2 * np.pi) - 5) < 0.06)
    b = np.array(report)
    return stack(stages), np.r_[
        stages[0]["started"].mean(),
        b[:, 1],
        (a["started"] & ok).mean(),
        b[:, 0].mean(),
        b[:, 2:].mean(0),
    ]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=834287)
    p.add_argument("--data", type=Path, default=WORK / "passed.npz")
    p.add_argument("--initial", type=Path, default=WORK / "fast.npz")
    p.add_argument("--out", type=Path, default=WORK / "tuned.npz")
    p.add_argument("--jobs", type=int, default=14)
    p.add_argument("--epochs", type=int, default=840)
    p.add_argument("--n", type=int, default=128)
    args = p.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    bank = dataset(args.data)
    train = select(bank, ~held_out(bank))
    val = select(bank, held_out(bank))
    net = dict(np.load(args.initial))
    lab = Wrist(args.jobs)
    agent = Learner(33, len(FLEX), 0.00115)
    best = -np.inf
    clock = monotonic()
    try:
        tr = start(net, train, lab, rng)
        labels(net, lab, tr)
        vt = start(net, val, lab, np.random.default_rng(824781))

        def test(off=False):
            return loop(net, agent, lab, vt, np.random.default_rng(8721), off)[1]

        print("base", len(tr["id"]), len(vt["id"]), test(True).round(3), flush=True)
        for epoch in range(1, args.epochs + 1):
            if (epoch - 1) % 80 == 0:
                if epoch > 1:
                    tr = start(net, train, lab, rng)
                pool, _ = loop(net, agent, lab, tr, rng)
                available = np.flatnonzero(abs(pool["total"] - pool["index"]) < 0.2)
            ex = select(pool, rng.choice(available, args.n))
            sigma = 0.153 - 0.110 * (epoch / args.epochs)
            _, perf = one(net, agent, lab, ex, rng, sigma)
            if epoch == 1 or epoch % 25 == 0 or epoch == args.epochs:
                score = test()
                print(
                    "loop",
                    epoch,
                    round(monotonic() - clock, 1),
                    perf.round(3),
                    score.round(3),
                    flush=True,
                )
                quality = score[5] + 0.50 * score[6] + score[7] * 0.065 + score[8] * 0.4
                if quality > best:
                    best = quality
                    agent.export(net, "loop")
                    net["loop_epoch"] = epoch
                    np.savez_compressed(args.out, **net)
    finally:
        lab.close()


if __name__ == "__main__":
    main()
