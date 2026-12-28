"""Residual PPO with 40 ms decisions on real handover starts."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from hand import ROOT, axis
from pass_fast import FLEX, HOP, UNTIL, apply, features
from pass_lab import Wrist, held_out
from pen_catch import ppo
from pen_condition import begin, entry, init, revise, turn
from pen_lab import WORK
from pen_policy import JOINT_LAGS, LAGS, SAMPLE, motion, run_net
from pen_response import FRAMES, SAMPLES
from pen_rl import Learner, camera, cycle_score, phase
from pen_turn import energy, finish
from spin import FWD, SPEED

EDGE = ROOT / "models/pen_complete.npz"


def select(bank, idx):
    return {k: v[idx] for k, v in bank.items()}


def rollout(
    lab, net, agent, data, rng, sigma=0.0, nturn=1, *, disable=False, trace=False
):
    ids = data["id"]
    n = len(ids)
    lab.begin(data)
    z = data["z"]
    bias = rng.normal(0.0, 0.00025, (n, 1, 22))

    def see(q):
        p = camera(q, rng, sigma=0.18, drop=0.0)
        # Occlusions vary with the approach and the spin phase. Train also on
        # delayed runs of missing exposures, not just missing single frames.
        a = axis(q[..., 25:29])
        drop = 0.12 + 0.27 * (a[..., 2] < -0.11) + 0.29 * (abs(a[..., 1]) > 0.6)
        p[rng.random(drop.shape) < drop] = np.nan
        return p

    def enc(q):
        return q[:, :, :22] + bias + rng.normal(0.0, 0.00043, (*q.shape[:2], 22))

    p, e = data["frames"].copy(), data["enc"].copy()
    if sigma:
        p += rng.normal(0.0, 0.14, p.shape)
        p[rng.random(p.shape[:2]) < 0.06] = np.nan
        e += rng.normal(0.0, 0.00028, e.shape)
    d = begin(net, p, e)
    first, h = init(net, d, p[:, -1], e[:, -1], False)
    u0 = motion(net, "grip", run_net(net, "grip", h))
    q0 = data["x"]
    phi = phase(q0[:, 1:30])
    initial_angle = phi.copy()
    last = np.zeros((n, len(FLEX)))
    pre = enc(q0[:, None, 1:23])[:, 0]
    views = [*p.transpose(1, 0, 2, 3)]
    joints = [pre]
    pairs = np.stack([e[:, 7:9].mean(1), e[:, -1]], axis=1)
    records = []
    cache = []
    chunks = []
    for t in range(0, UNTIL + HOP, HOP):
        if t == 240:
            state = np.stack([views[(j + 20) // HOP + 2] for j in SAMPLE], 1)
            h = entry(net, d, first, state, joints[-1], False)
            u1 = motion(net, "enter", run_net(net, "enter", h))
        if t < UNTIL and not disable:
            h = features(net, t, d, np.stack(views[-2:], axis=1), pairs, last)
            if agent is None:
                raw = run_net(net, "fast", h)
            else:
                raw = agent.act(h, sigma)
            nxt = np.tanh(raw)
            if sigma:
                records.append((h, agent.u, agent.mu))
        else:
            nxt = np.zeros_like(last)
        j = (t if t < 240 else t - 240) // 2
        u = (u0 if t < 240 else u1)[:, j : j + HOP // 2]
        u[:] = apply(net, u, last, nxt)
        last = nxt
        s, r = lab.segment(u)
        chunks.append((s, r))
        pairs = enc(s[:, [19, 39], 1:23])
        joints.extend([pairs[:, 0], pairs[:, 1]])
        views.append(see(s[:, 19:20, 1:30])[:, 0])
    chunks.append(lab.segment(u1[:, (UNTIL + HOP - 240) // 2 :]))
    s, r = (np.concatenate([p[i] for p in chunks], axis=1) for i in (0, 1))
    g, rg, s, r = s[:, :240], r[:, :240], s[:, 240:], r[:, 240:]
    a = axis(g[:, :, 26:30])
    mag = np.hypot(a @ FWD, a[:, :, 1])
    support = (rg[:, :, 1] > 0.005).mean(1)
    speed = (abs(g[:, :, 30:52]).max(1) / SPEED).max(1)
    depth = -rg[:, :, 0].min(1) * 1e3
    good = (mag.min(1) > 0.08) & (speed < 1.0) & (depth < 1.3) & (support > 0.9)
    head = np.unwrap(np.column_stack([phi, phase(g[:, :, 1:30])]), axis=1)
    total = (head[:, -1] - head[:, 0]) / (2 * np.pi)
    phi = phase(g[:, -1, 1:30])
    w, m, b = energy(g, rg)
    reward = (
        1.2 * good
        + 0.9 * np.clip((mag.min(1) - 0.095) / 0.09, -1.2, 1.0)
        - 0.38 * np.minimum(1.5, abs(total) * 10)
        + 0.3 * support
        - 0.18 * np.clip((depth - 1.0) * 3, 0.0, 2.0)
        - 1.85 * w
        - 0.022 * m
        - 0.79 * b
    )
    if trace:
        cache.append((q0, g, rg, s, r))
    if nturn > 1 or trace:
        u = np.concatenate([u0, u1], 1)
        px = np.stack([*views[2:3], *views[4:]], 1)
        new = see(s[:, FRAMES[FRAMES > UNTIL + HOP] - 241, 1:30])
        px = np.concatenate([px, new], 1)
        joints = np.concatenate(
            [
                np.stack(joints, 1),
                enc(s[:, SAMPLES[SAMPLES > UNTIL + HOP] - 241, 1:23]),
            ],
            1,
        )
        assert px.shape[1] == len(FRAMES) and joints.shape[1] == len(SAMPLES)
        d = revise(net, px, joints, u, d)
        pv = px[:, -4:]
        jv = joints[:, [-4, -1]]
        if trace:
            cache.append(
                {
                    "x": lab.x.copy(),
                    "z": z,
                    "d": d,
                    "pixels": pv,
                    "enc": jv,
                    "command": lab.last.copy(),
                    "fifo": lab.fifo.copy(),
                    "history": joints[:, [-2, -1]],
                    "total": total.copy(),
                    "origin": initial_angle,
                    "pre": good,
                    "hardware": data["hardware"],
                    "id": data["id"],
                    "bias": bias,
                }
            )
    ok = good.copy()
    scores = [ok]
    for k in range(1, nturn + 1):
        val, passed, v = cycle_score(s, r, z, phi)
        theta = np.unwrap(np.column_stack([phi, phase(s[:, :, 1:30])]), axis=1)
        total = total + (theta[:, -1] - theta[:, 0]) / (2 * np.pi)
        passed &= abs(total - k) < 0.125
        ok = ok & passed
        scores.append(ok)
        phi = phase(s[:, -1, 1:30])
        if k == 1:
            if trace:
                cache[-1]["total"] = total.copy()
            w, m, b = energy(s, r)
            reward += (
                val
                + 1.64 * ok
                + 0.64 * np.clip((v[:, 1] - 0.102) / 0.08, -1.0, 1.0)
                - 1.85 * w
                - 0.022 * m
                - 0.79 * b
            )
        if k == nturn and k < 5:
            break
        if k > 1:
            pv = see(s[:, -1 - LAGS, 1:30])
            jv = enc(s[:, -1 - JOINT_LAGS, 1:23])
        h = turn(net, d, pv, jv, k)
        part = "brake" if k == 5 else "turn"
        key = "follow" if k == 1 else part
        u = motion(net, part, run_net(net, key, h))
        s, r = lab.segment(u)
    if nturn == 5:
        stop = finish(s, r, z, initial_angle)
        theta = np.unwrap(np.column_stack([phi, phase(s[:, :, 1:30])]), axis=1)
        total += (theta[:, -1] - theta[:, 0]) / (2 * np.pi)
        scores.append(ok & stop & (abs(total - 5.0) < 0.06))
    if sigma:
        x, u, mu = zip(*records)
        ppo(
            agent.actor,
            agent.critic,
            agent.oa,
            agent.oc,
            np.vstack(x),
            torch.cat(u),
            np.tile(reward, len(records)),
            torch.cat(mu),
            sigma,
            epochs=6,
        )
    return np.array(scores), reward, cache


def dataset(path):
    if path.is_file():
        return dict(np.load(path))
    work = sorted(path.parent.glob(path.stem + "_*.npz"))
    items = [dict(np.load(f)) for f in work]
    return {k: np.concatenate([a[k] for a in items]) for k in items[0]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=32175)
    p.add_argument("--data", type=Path, default=WORK / "passed.npz")
    p.add_argument("--initial", type=Path, default=EDGE)
    p.add_argument("--out", type=Path, default=WORK / "fast.npz")
    p.add_argument("--jobs", type=int, default=14)
    p.add_argument("--epochs", type=int, default=680)
    p.add_argument("--n", type=int, default=112)
    args = p.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    bank = dataset(args.data)
    train = np.flatnonzero(~held_out(bank))
    val = select(bank, held_out(bank))
    net = dict(np.load(args.initial))
    lab = Wrist(args.jobs)
    agent = Learner(34, len(FLEX), 0.00135)
    best = -np.inf
    start = monotonic()
    try:

        def evaluate(off):
            ok, reward, _ = rollout(
                lab,
                net,
                agent,
                val,
                np.random.default_rng(8465721),
                nturn=5,
                disable=off,
            )
            return np.r_[ok.mean(1), reward.mean()]

        print(
            "bank",
            len(train),
            len(val["id"]),
            "raw",
            evaluate(True).round(3),
            flush=True,
        )
        for step in range(1, args.epochs + 1):
            idx = rng.choice(train, args.n)
            data = select(bank, idx)
            sigma = 0.141 - 0.094 * (step / args.epochs)
            ok, rew, _ = rollout(lab, net, agent, data, rng, sigma=sigma)
            if step == 1 or step % 20 == 0 or step == args.epochs:
                test = evaluate(False)
                print(
                    "ppo",
                    step,
                    round(monotonic() - start, 1),
                    np.round([*ok.mean(1), rew.mean()], 3),
                    "test",
                    test.round(3),
                    flush=True,
                )
                quality = test[1] + test[-1] * 0.08 + 0.18 * test[-2]
                if quality > best:
                    best = quality
                    agent.export(net, "fast")
                    net["fast_epoch"] = step
                    np.savez_compressed(args.out, **net)
    finally:
        lab.close()


if __name__ == "__main__":
    main()
