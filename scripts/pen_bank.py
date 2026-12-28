"""Collect natural post-turn and post-brake states from the trained policy for PPO curricula.

These are training rollouts with imperfect projected observations. Test episodes
do not read this bank. Every scored episode starts at an independently sampled
grasp and is driven in one continuous simulation.
"""

import argparse
import time

import numpy as np
from pen_balance import EXPOSURES, READS, SPAN, estimate
from pen_lab import U0, WORK, Batch, axis, grasp
from pen_policy import (
    HISTORY,
    JOINT_LAGS,
    LAGS,
    SAMPLE,
    first_obs,
    held_obs,
    motion,
    remember,
    run_net,
    turn_obs,
)
from pen_rl import camera, cycle_score, phase, random_pens
from pen_short import BAL, EDGE
from spin import FWD, SPEED


def collect(lab, net, probe, rng, n):
    amp = rng.uniform(0.84, 1.11)
    z = random_pens(rng, n, amp)
    ids = lab.prepare(z)
    x = grasp(rng, n, amp)
    pre = 2 * rng.integers(32, 53, n) * (rng.random(n) < 0.33)
    s, r = lab.rollout(ids, x, np.tile(U0, (92, 1)))
    grid = np.arange(n)[:, None]
    hist = np.concatenate([x[:, None, 1:30], s[:, :, 1:30]], 1)
    shift = rng.normal(0, 0.00025, (n, 1, 22))
    pixel = rng.normal(0, 0.12, (n, 1, 1, 2))

    def see(q, drop=0.03):
        return camera(q, rng, sigma=0.16, drop=drop) + pixel

    def enc(q):
        return q[:, :, :22] + shift + rng.normal(0, 0.00045, (*q.shape[:2], 22))

    p = see(hist[grid, np.maximum(pre[:, None] + EXPOSURES, 0)], 0.008)
    e = enc(hist[grid, pre[:, None] + READS])
    mem = estimate(probe, p, e)
    curr = s[np.arange(n), pre + SPAN - 1]
    initial, h = held_obs(net, p[:, -1:], e[:, -1], mem)
    u = motion(net, "grip", run_net(net, "grip", h))
    s, r = lab.rollout(ids, curr, u)
    valid = (r[:, :, 0].min(1) > -0.0013) & (
        (abs(s[:, :, 30:52]) / SPEED).max((1, 2)) <= 1
    )
    val = axis(s[:, :, 26:30])
    valid &= np.hypot(val @ FWD, val[:, :, 1]).min(1) > 0.08
    ts = HISTORY[(HISTORY > 0) & (HISTORY < 240)]
    p0 = see(s[:, ts - 1, 1:30])
    e0 = enc(s[:, ts - 1, 1:30])
    h = first_obs(
        net,
        initial,
        mem,
        p0[:, np.searchsorted(ts, SAMPLE)],
        enc(s[:, -1:, 1:30])[:, -1],
    )
    entry = motion(net, "enter", run_net(net, "enter", h))
    start = phase(s[:, -1, 1:30])
    zero = phase(curr[:, 1:30])
    s, r = lab.rollout(ids, s[:, -1].copy(), entry)
    ts = HISTORY[HISTORY > 240] - 240
    p1 = see(s[:, ts - 1, 1:30], 0.08)
    e1 = enc(s[:, ts - 1, 1:30])
    memory = remember(
        net,
        np.concatenate([p[:, -1:], p0, p1], 1),
        np.concatenate([e[:, -1:], e0, e1], 1),
        np.concatenate([u, entry], 1),
        mem,
        False,
        True,
    )
    _, ok, _ = cycle_score(s, r, z, start)
    valid &= ok & (np.cos(phase(s[:, -1, 1:30]) - zero) > np.cos(np.pi / 4))
    for k in range(1, 5):
        p0 = see(s[:, -1 - LAGS, 1:30], 0.11)
        e0 = enc(s[:, -1 - JOINT_LAGS, 1:30])
        obs = turn_obs(net, memory, p0, e0, k)
        action = run_net(net, "follow" if k == 1 else "turn", obs)
        start = phase(s[:, -1, 1:30])
        s, r = lab.rollout(ids, s[:, -1].copy(), motion(net, "turn", action))
        _, ok, _ = cycle_score(s, r, z, start)
        valid &= ok & (np.cos(phase(s[:, -1, 1:30]) - zero) > np.cos(np.pi / 4))
    last = s[:, -1].copy()
    end_images = s[:, -1 - LAGS, 1:30].copy()
    end_angles = s[:, -1 - JOINT_LAGS, 1:23].copy()
    s, r = lab.rollout(ids, last, net["rest"])
    held = ((r[:, -200:, 1] > 0.005).mean(1) > 0.93) & (s[:, -1, 25] > 0.075)
    return {
        "z": z,
        "memory": memory,
        "zero": zero,
        "valid": valid,
        "held": held,
        "last": last,
        "turn_images": end_images,
        "turn_angles": end_angles,
        "brake": s[:, -1].copy(),
        "brake_image": s[:, -21, 1:30].copy(),
    }


def train(opt):
    rng = np.random.default_rng(opt.seed)
    net = dict(np.load(EDGE))
    probe = dict(np.load(BAL))
    lab = Batch(opt.jobs)
    tic = time.monotonic()
    records = []
    try:
        for k in range(opt.batches):
            d = collect(lab, net, probe, rng, opt.size)
            records.append(d)
            if k % 4 == 0 or k == opt.batches - 1:
                print(
                    k,
                    round(time.monotonic() - tic),
                    d["valid"].mean(),
                    d["held"].mean(),
                    flush=True,
                )
    finally:
        lab.close()
    out = {name: np.concatenate([r[name] for r in records]) for name in records[0]}
    np.savez(WORK / (opt.out + ".npz"), **out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size", type=int, default=144)
    p.add_argument("--batches", type=int, default=56)
    p.add_argument("--jobs", type=int, default=5)
    p.add_argument("--seed", type=int, default=8897036)
    p.add_argument("--out", default="latebank")
    train(p.parse_args())
