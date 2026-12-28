"""Local proprioceptive PPO. Update a single 20 ms window at a time."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from hand import ROOT
from pass_cycle import blend, state
from pass_fast import apply, features
from pass_lab import held_out
from pen_catch import ppo
from pen_lab import WORK
from pen_policy import run_net
from pen_rl import Learner, cycle_score, phase
from pen_turn import energy
from pulse_bank import build, select
from pulse_lab import Fixture, angles, batch, domain, photo, start, summary
from pulse_policy import STEP, adjust, observe


def train_step(lab, net, arr, rng, agent, sigma):
    lab.begin(arr)
    target = arr["base"]
    n = len(target)
    first = arr["index"] == 0
    live = first & ~arr["repeat"]
    d = arr["d"]
    last = arr["fast"].copy()
    view = arr["images"]
    pair = arr["previous"]
    q1, q = pair[:, 0], pair[:, 1]
    old = np.zeros((n, 6))
    records = []
    samples = []
    rewards = []
    for t in range(0, 480, STEP):
        if t % 40 == 0:
            j = t // 2
            block = target[:, j : j + 20]
            at = ~first
            if at.any():
                h = state(net, t, d[at], view[at], pair[at], last[at])
                nxt = (
                    np.tanh(run_net(net, "loop", h))
                    if t < 440
                    else np.zeros_like(last[at])
                )
                block[at] = blend(net, block[at], last[at], nxt)
                last[at] = nxt
            if t <= 80 and live.any():
                h = features(net, t + 240, d[live], view[live], pair[live], last[live])
                nxt = (
                    np.tanh(run_net(net, "fast", h))
                    if t < 80
                    else np.zeros_like(last[live])
                )
                block[live] = apply(net, block[live], last[live], nxt)
                last[live] = nxt
        u = target[:, t // 2 : t // 2 + 10]
        if t < 460:
            x = observe(t + 480 * arr["index"], d, q1, q, u, old)
            act = np.tanh(agent.act(x, sigma))
            records.append((x, agent.u, agent.mu))
        else:
            act = np.zeros_like(old)
        u = adjust(net, u, old, act)
        s, r = lab.segment(u)
        q1, q = q, angles(s[:, -1, 1:23], rng, arr["bias"])
        pair = np.stack([q1, q], 1)
        if t % 40 == 0:
            view = np.stack([view[:, -1], photo(s[:, -1, 1:30], rng)], 1)
        dep = -1.0e3 * r[:, :, 0].min(1)
        load = (r[:, :, 1] > 0.005).mean(1)
        w, v, b = energy(s, r)
        local = (
            -0.32 * np.clip((dep - 0.92) / 0.36, 0.0, 1.90)
            - 0.17 * np.clip((dep - 1.16) / 0.15, 0.0, 1.0)
            - 0.11 * (1.0 - load)
            - 0.012 * np.square(act).sum(1)
            - 0.024 * np.square(act - old).sum(1)
            - 1.55 * w
            - 0.027 * v
            - 0.91 * b
        )
        rewards.append(local)
        old = act
        samples.append((s, r))
    s, r = [np.concatenate([x[j] for x in samples], 1) for j in range(2)]
    phi = phase(arr["x"][:, 1:30])
    score, ok, parts = cycle_score(s, r, arr["z"], phi)
    ang = np.unwrap(np.column_stack([phi, phase(s[:, :, 1:30])]), axis=1)
    angle = arr["total"] + (ang[:, -1] - ang[:, 0]) / (2.0 * np.pi)
    err = abs(angle - arr["index"] - 1)
    low, avg, depth = parts[:, 1], parts[:, 2], parts[:, 3]
    success = ok & (err < 0.125)
    objective = (
        score
        + 1.5 * success
        + 0.9 * np.clip((low - 0.113) / 0.072, -1.0, 1.0)
        - 0.47 * np.clip(err * 12.0, 0.0, 2.0)
        - 0.63 * np.minimum(1.5, np.maximum(depth - 1.0, 0.0) / 0.24)
        + 0.48 * np.clip((avg - 0.30) / 0.055, -1.0, 1.0)
    )
    ret = np.stack(rewards)
    ret[-1] += objective
    for k in range(len(ret) - 2, -1, -1):
        ret[k] += 0.926 * ret[k + 1]
    x, u, mu = zip(*records)
    ppo(
        agent.actor,
        agent.critic,
        agent.oa,
        agent.oc,
        np.vstack(x),
        torch.cat(u),
        ret[:-1].ravel(),
        torch.cat(mu),
        sigma,
        epochs=4,
    )
    return np.r_[
        success.mean(),
        np.mean(depth > 1.3),
        objective.mean(),
        np.median(depth),
        np.median(low),
    ]


def main(o):
    torch.set_num_threads(1)
    torch.manual_seed(o.seed)
    rng = np.random.default_rng(o.seed)
    net = dict(np.load(o.net))
    net["pulse_scale"] = np.array([0.026, 0.026, 0.042, 0.042, 0.046, 0.046])
    pool = dict(np.load(o.bank))
    data = dict(np.load(o.data))
    train = select(data, ~held_out(data))
    val = select(data, held_out(data))
    lab = Fixture(o.jobs)
    agent = Learner(38, 6, 0.0009)
    best = -np.inf
    tic = monotonic()
    try:

        def test():
            metrics = []
            for kind in ["plain", "stress"]:
                seed = np.random.default_rng(182934)
                a = domain(val, seed, kind)
                if kind == "stress":
                    a["soft"][:] = 0.00428
                _, r, _ = batch(lab, net, start(a, net), seed)
                score = summary(r)
                metrics.append(
                    np.r_[score[1], score[6], score[7], score[8], score[10], score[-1]]
                )
            return np.stack(metrics)

        print("raw", test().ravel(), flush=True)
        fresh = pool
        for i in range(1, o.epochs + 1):
            if i >= 200 and (i - 50) % 150 == 0:
                agent.export(net, "pulse")
                fresh = build(
                    lab,
                    net,
                    select(train, rng.integers(len(train["id"]), size=140)),
                    rng,
                )
            source = fresh if i > 200 and i % 4 else pool
            ix = rng.integers(len(source["x"]), size=o.n)
            sigma = 0.129 - 0.090 * i / o.epochs
            measure = train_step(lab, net, select(source, ix), rng, agent, sigma)
            if i == 1 or i % o.check == 0 or i == o.epochs:
                agent.export(net, "pulse")
                a = test()
                quality = (
                    a[:, 1].mean()
                    + 0.26 * a[:, 2].mean()
                    + 0.27 * a[:, 3].mean()
                    + 0.08 * a[:, 0].mean()
                    - 0.017 * a[:, 5].mean()
                    - 0.09 * a[:, 4].mean()
                )
                print(
                    "pulse",
                    i,
                    round(monotonic() - tic, 1),
                    measure.round(3),
                    a.ravel(),
                    round(quality, 3),
                    flush=True,
                )
                if quality > best:
                    best = quality
                    net["pulse_epoch"] = i
                    np.savez_compressed(o.out, **net)
    finally:
        lab.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=WORK / "passed.npz")
    p.add_argument("--bank", type=Path, default=WORK / "pulse_bank.npz")
    p.add_argument("--net", type=Path, default=ROOT / "models/desk_spin.npz")
    p.add_argument("--out", type=Path, default=WORK / "pulse.npz")
    p.add_argument("--seed", type=int, default=483491)
    p.add_argument("--epochs", type=int, default=1560)
    p.add_argument("--check", type=int, default=60)
    p.add_argument("--jobs", type=int, default=14)
    p.add_argument("--n", type=int, default=108)
    main(p.parse_args())
