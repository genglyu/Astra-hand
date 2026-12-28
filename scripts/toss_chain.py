"""PPO on successive throws on a slope. Fine-tune the complete four-gate catch.

A bank entry is the last physical state plus the original image for one pen.
Retain useful non-central returns for the next launch. Each reference is
immutable over consecutive launches. No hidden parameters enter the actors.
"""

import argparse
import time

import numpy as np
import torch
from hand import ROOT
from pen_lab import WORK
from pen_policy import motion, run_net
from pen_release import seed_actor
from pen_rl import Learner
from toss_anchor import compensate, vector
from toss_hold import FOLLOW, TOUCH, apply, cue
from toss_lab import PalmBatch, grasp, project, return_errors, score
from toss_policy import GATE, PRE, READY, observe
from toss_robust import deliver, draw, prepare
from toss_secure import picture, sense

INIT = ROOT / "models/pen_toss_land.npz"
KEYS = ("anchor", "lift", "receive", "touch", "settle")
SIGMAS = (0.089, 0.022, 0.039, 0.054, 0.053)
RATES = (0.00087, 0.000195, 0.00037, 0.00047, 0.00048)


def generate(lab, rng, n):
    z = draw(rng, n)
    x = grasp(rng, n, 1.25)
    # Start slightly higher for clearance in the tails of the placement noise.
    x[:, 23] += 0.0015
    tilted = rng.random(n) < 0.77
    z[tilted, 5] = np.deg2rad(rng.uniform(3.7, 6.3, tilted.sum()))
    hazard = tilted & (rng.random(n) < 0.27)
    z[hazard, 6] = rng.uniform(1.15 * np.pi, 1.85 * np.pi, hazard.sum())
    hard = rng.random(n) < 0.58
    z[hard, 7] = rng.uniform(0.00335, 0.0043, hard.sum())
    z[hard, 8] = rng.integers(2, 5, hard.sum())
    z[hard, 9:11] = rng.uniform(-1.8, 1.8, (hard.sum(), 2))
    states = []
    for i in range(0, n, 160):
        sl = slice(i, i + 160)
        s, r = lab.rollout(prepare(lab, z[sl]), x[sl], np.tile(READY, (PRE // 2, 1)))
        assert np.all(r[:, 0, 0] >= -1e-7)
        states.append(s[:, [-21, -1]].copy())
    start = np.concatenate(states)
    ref = project(start[:, 0, 1:30]) + z[:, None, 9:11] + rng.normal(0, 0.16, (n, 2, 2))
    return start, z, ref


def step(lab, net, agents, init, z, ref, last, rng, eps, goal=None):
    idx = prepare(lab, z)
    lag = z[:, 8].astype(int)
    losses = {}

    def act(name, h):
        agent, sigma = agents[name]
        a = agent.act(h, sigma * eps)
        losses[name] = np.sum((run_net(net, name, h) - a) ** 2, axis=1)
        return a

    p0 = picture(last[:, [0], 1:30], z, rng, 0.016)
    first = last[:, 1, 0] == init[:, 1, 0]
    p0[first, 0] = ref[first]
    old = p0[:, 0]
    q = sense(last[:, 1, 1:23], rng)
    offset = act("anchor", vector(net, ref, old, q))
    u = act("lift", observe(net, p0, q, "lift"))
    launch = compensate(net, motion(net, "lift", u), offset, "lift")
    s0, r0 = lab.rollout(idx, last[:, 1], deliver(launch, None, lag))
    p = np.concatenate([p0, picture(s0[:, [19, 59], 1:30], z, rng, 0.047)], 1)
    q = sense(s0[:, -1, 1:23], rng)
    u = act("receive", observe(net, p, q, "receive"))
    block = compensate(net, motion(net, "receive", u), offset, "receive")
    k = (TOUCH - GATE) // 2
    recv = block[:, :k]
    s1, r1 = lab.rollout(idx, s0[:, -1].copy(), deliver(recv, launch, lag))

    def correct(name, s, tail):
        p = picture(s[:, [-61, -21], 1:30], z, rng, 0.039)
        q = sense(s[:, -1, 1:23], rng)
        u = act(name, cue(net, ref, old, p, q))
        return apply(net, tail, u, name)

    b = correct("touch", s1, block[:, k:])
    j = (FOLLOW - TOUCH) // 2
    s2, r2 = lab.rollout(idx, s1[:, -1].copy(), deliver(b[:, :j], recv, lag))
    e = correct("settle", s2, b[:, j:])
    s3, r3 = lab.rollout(idx, s2[:, -1].copy(), deliver(e, b[:, :j], lag))
    s = np.concatenate([s0, s1, s2, s3], 1)
    r = np.concatenate([r0, r1, r2, r3], 1)
    _, v = score(s, r, z)
    start = init[:, 1, 1:30]
    if goal is not None:
        return goal(agents, losses, eps, start, s, r, v)
    d, a = return_errors(start, s[:, -1, 1:30])
    y = 1e3 * abs(s[:, -1, 24] - start[:, 23])
    dx = 1e3 * abs(s[:, -1, 25] - start[:, 24])
    dm, _ = return_errors(start, s[:, 309, 1:30])
    at = 1e3 * (s[:, 149, 25] - start[:, 24])
    ok = (v[:, 1] > 0) & (d < 12) & (a < 12)
    energy = 0.001 * (np.maximum(0.0, s[:, :, 30:52] * r[:, :, 4:]).sum((1, 2)))

    def cost(x, b=1.0, cap=4.0):
        return np.minimum(cap, np.log1p((x / b) ** 2))

    stable = (
        1.64 * ok
        + 0.84 * v[:, 1]
        + 0.34 * v[:, 3]
        + 0.53 * v[:, 4]
        - 0.71 * cost(d, 1.9)
        - 0.46 * cost(y, 1.25)
        - 0.45 * cost(a, 3.8)
        - 0.56 * cost(v[:, 9], 1.0)
        - 0.12 * cost(dx, 2.0)
        - 0.59 * np.clip(11 * (v[:, 15] - 0.91), 0, 2)
        - 0.57 * np.clip(4 * (v[:, 16] - 0.965), 0, 2)
        - 0.044 * np.minimum(3.0, energy)
    )
    center = -0.26 * cost(dm, 5) - 0.006 * sum(losses.values())
    air = (
        0.88 * v[:, 2]
        + 0.54 * np.clip((v[:, 5] - 56) / 40, -1, 1)
        + 0.28 * np.clip((v[:, 7] - 2) / 7, -1, 1)
        + 0.28 * np.clip((v[:, 8] - 2) / 8, -1, 1)
        - 0.26 * cost(at, 9.0)
        - 0.17 * np.maximum(0.0, np.minimum(3.0, (-at - 15.0) / 3))
    )
    if "reward_angle" in net:
        # Reward an actual airborne sweep. Most of the bonus also requires a return.
        f = np.minimum(1.12, v[:, 6] / float(net["reward_angle"]))
        air += 4.3 * f * (0.42 * v[:, 2] * v[:, 4] + 0.58 * ok)
    if "sweep" in net:
        # Keep the robust return, then add angular excitation.
        f = np.clip(v[:, 6] / float(net["sweep"]), 0.0, 1.1)
        air += f * (2.8 * v[:, 2] * v[:, 4] + 3.3 * ok)
    if "arc" in net:
        # A new curriculum increases the angular range only when the departure
        # meets the true airborne and safety requirements. Score all stays
        # relative to the FIRST pose, even when retraining from the previous toss.
        target = float(net["arc"])
        f = np.clip(v[:, 6] / target, 0, 1.06)
        valid = v[:, 2] * v[:, 4]
        air += (7.0 * valid + 2.6 * ok) * f
        air += 0.54 * valid * np.clip((v[:, 5] - 70.0) / 31.0, -1, 1)
        stable += 0.76 * ok
    if "tail" in net:
        # Prevent a large excursion and rollback in the third of a second
        # following impact, including trajectories that would end near home.
        excursion = np.abs((s[:, 299:551:25, 25] - start[:, None, 24]) * 1e3)
        roll = np.clip((excursion.max(1) - 5.1) / 8.5, 0, 1.5)
        stable += 2.25 * ok + 1.3 * v[:, 1] - 1.3 * roll
        stable -= 0.48 * np.clip((d - 4) / 6, 0, 1.5)
        air += 0.58 * v[:, 2] + 0.22 * np.clip(v[:, 6] / 6.0, 0, 1.0) * ok
    if eps:
        for name, (agent, _) in agents.items():
            bonus = 0 if name == "settle" else center
            if name in ("lift", "receive", "anchor"):
                bonus = bonus + air
            if name == "anchor":
                bonus = bonus - 0.74 * cost(y, 0.94)
            agent.learn(stable + bonus - 0.29 * losses[name])
    return (
        s[:, [-21, -1]].copy(),
        ok,
        np.array(
            [
                ok.mean(),
                v[:, 1].mean(),
                np.median(d),
                np.percentile(d, 90),
                np.median(y),
                np.median(a),
                np.median(v[:, 7]),
                np.median(v[:, 6]),
                np.median(v[:, 5]),
                np.mean(stable + center + air),
            ]
        ),
    )


def validate(lab, net, agents, init, z, ref):
    rng = np.random.default_rng(327972)
    alive = np.ones(len(z), bool)
    last = init
    values = []
    for _ in range(5):
        last, ok, v = step(lab, net, agents, init, z, ref, last, rng, 0.0)
        alive &= ok
        values.append(v)
    return np.r_[
        alive.mean(),
        alive[np.sin(z[:, 5]) * np.sin(z[:, 6]) < -0.055].mean(),
        alive[z[:, 4] > 0].mean(),
        np.mean(values, 0),
    ]


def train(opt):
    rng = np.random.default_rng(opt.seed)
    torch.manual_seed(opt.seed)
    net = dict(np.load(opt.start))
    if opt.sweep > 0:
        net["sweep"] = opt.sweep
    if opt.angle > 0:
        source = dict(np.load(opt.swing))
        for key in ("lift", "receive"):
            for k, value in source.items():
                if k.startswith(key + "_"):
                    net[k] = value
        # Preserve the exact launch and return of the nominal probe at step zero.
        for k in ("anchor", "touch", "settle"):
            j = int(net[k + "_layers"]) - 1
            for key in (f"{k}_w{j}", f"{k}_b{j}"):
                net[key].fill(0.0)
        net["reward_angle"] = opt.angle
    if opt.arc or opt.tail:
        net.pop("sweep", None)
        net.pop("reward_angle", None)
        if opt.tail:
            net["tail"] = True
        if opt.arc:
            net["arc"] = opt.arc
    agents = {}
    for key, sig, lr in zip(KEYS, SIGMAS, RATES, strict=True):
        dim = net[f"{key}_w0"].shape[0]
        out = net["lift_lateral" if key == "anchor" else key + "_basis"].shape[0]
        if opt.tail:
            sig *= 0.68 if key != "lift" else 0.48
            lr *= 0.72 if key != "lift" else 0.53
        a = Learner(dim, out, lr)
        seed_actor(net, a, key)
        agents[key] = (a, sig)
    lab = PalmBatch(opt.jobs)
    tic = time.monotonic()
    records = []
    best = -np.inf
    try:
        dev = generate(lab, np.random.default_rng(556122), 232)
        init, z, ref = generate(lab, rng, opt.bank)
        last = init.copy()
        priority = np.ones(len(z))
        for i in range(opt.iters + 1):
            if i % 15 == 0 or i == opt.iters:
                val = validate(lab, net, agents, *dev)
                records.append(np.r_[i, val])
                print(i, round(time.monotonic() - tic), "dev", val.round(3), flush=True)
                merit = (
                    val[0]
                    + 0.24 * val[1]
                    + 0.22 * val[2]
                    + 0.25 * val[3]
                    - 0.008 * val[6]
                    + 0.027 * val[-1]
                )
                if opt.angle > 0:
                    merit += 0.66 * min(val[10] / opt.angle, 1.0)
                if opt.sweep > 0:
                    merit += 0.79 * min(val[10] / opt.sweep, 1.0)
                if opt.arc:
                    merit += 1.4 * min(val[10] / opt.arc, 1.0)
                if opt.tail:
                    merit += 0.66 * val[0] - 0.025 * min(val[6], 16)
                if merit > best:
                    best = merit
                    target = net.copy()
                    for k, (a, _) in agents.items():
                        a.export(target, k)
                    target["chain_epoch"] = i
                    np.savez_compressed(WORK / (opt.out + ".npz"), **target)
                np.savetxt(WORK / (opt.out + ".txt"), records)
            if i == opt.iters:
                break
            chance = priority / priority.sum() if opt.tail else None
            k = rng.choice(len(z), opt.n, False, p=chance)
            state, ok, _ = step(
                lab,
                net,
                agents,
                init[k],
                z[k],
                ref[k],
                last[k],
                rng,
                1.0 - 0.74 * i / opt.iters,
            )
            if opt.tail:
                # Keep a mix of uniformly sampled starts and hard cases.
                priority[k] = np.maximum(1.0, priority[k] * 0.72 + 2.6 * (~ok))
            retained = ok & (rng.random(opt.n) < 0.83)
            last[k] = np.where(retained[:, None, None], state, init[k])
    finally:
        lab.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--start", default=INIT)
    p.add_argument("--angle", type=float, default=0)
    p.add_argument("--arc", type=float, default=0)
    p.add_argument("--tail", action="store_true")
    p.add_argument("--sweep", type=float, default=0)
    p.add_argument("--swing", default=ROOT / "models/pen_toss_probe.npz")
    p.add_argument("--jobs", type=int, default=7)
    p.add_argument("--seed", type=int, default=3713394)
    p.add_argument("--bank", type=int, default=5616)
    p.add_argument("--n", type=int, default=160)
    p.add_argument("--iters", type=int, default=690)
    p.add_argument("--out", default="toss_chain")
    train(p.parse_args())
