"""Recurrent-by-observation shared PPO residual for turns two through five."""

import argparse
import time

import numpy as np
import torch
from pen_catch import ppo
from pen_lab import Q0, WORK, axis, grasp
from pen_policy import (
    JOINT_LAGS,
    LAGS,
    SAMPLE,
    USED,
    first_obs,
    initial_obs,
    motion,
    run_net,
    turn_obs,
)
from pen_rl import Learner, basis, camera, cycle_score, phase, random_pens
from pen_slots import lab_for, project
from pen_slots import reference as motor_prior
from spin import FWD, SPEED


def reference(lab):
    # Fixed pixel and joint normalization from the prior skill, generated once.
    upper = getattr(lab, "upper", False)
    prior = motor_prior(upper)
    x = np.r_[0.0, Q0, np.zeros(28)][None]
    u = np.vstack([prior["pre"], prior["entry"], *([prior["steer"][0]] * 3)])
    s, _ = lab.rollout(lab.prepare([[14.0, 14.0, 0.70, 2.0 / 7.0]]), x, u)
    q = s[0, -1 - LAGS, 1:30]
    pixels = []
    for c in [0.0, 1.0]:
        trial = q.copy()
        trial[:, 22:25] += (14.0 - c) * 0.001 * axis(q[:, 25:29])
        pixels.append(project(trial, upper).reshape(len(LAGS), 4))
    return {
        "cy_center": pixels[0],
        "cy_shift": pixels[1] - pixels[0],
        "cy_q": s[0, -1 - JOINT_LAGS, 1:23][:, USED],
    }


def energy(s, r):
    torque = r[:, :, 4:26]
    v = s[:, :, 30:52]
    work = np.maximum(torque * v, 0.0).sum((1, 2)) * 0.001
    travel = np.abs(v).sum((1, 2)) * 0.001
    heat = np.square(torque).sum((1, 2)) * 0.001
    return work, travel, heat


def finish(s, r, z, phi0):
    a = axis(s[:, :, 26:30])
    end = phase(s[:, -1, 1:30]) - phi0
    err = abs(np.arctan2(np.sin(end), np.cos(end))) / (2 * np.pi)
    rad = np.hypot(a @ FWD, a[:, :, 1])
    c = s[:, -501:, 23:26] * 1000.0 + a[:, -501:] * z[:, None, 1:2]
    span = np.linalg.norm(np.ptp(c, axis=1), axis=-1)
    wobble = np.ptp(np.unwrap(phase(s[:, -501:, 1:30]), axis=1), axis=1)
    ok = (
        (err < 0.06)
        & (span < 2.0)
        & (wobble < np.deg2rad(7.0))
        & ((r[:, -500:, 1] > 0.005).mean(1) > 0.95)
        & (rad.min(1) > 0.08)
        & (-r[:, :, 0].min(1) < 0.0013)
        & ((abs(s[:, :, 30:52]) / SPEED).max((1, 2)) <= 1)
    )
    return ok


def learn(agent, items, stop):
    # Lambda returns with absorbing failures. One shared policy at four successive
    # decisions. Only actions actually taken before the first failure enter PPO.
    ret = 1.5 * stop
    x, acts, mus, returns = [], [], [], []
    for obs, act, mu, reward, alive, valid, alive_after in reversed(items):
        ret = reward + 0.88 * ret * alive_after
        x.append(obs[alive])
        acts.append(act[alive])
        mus.append(mu[alive])
        returns.append(ret[alive])
        v = agent.critic(torch.FloatTensor(obs)).detach().numpy().ravel()
        ret = 0.74 * ret + 0.26 * v
    ppo(
        agent.actor,
        agent.critic,
        agent.oa,
        agent.oc,
        np.vstack(x),
        torch.cat(acts),
        np.concatenate(returns),
        torch.cat(mus),
        agent.std,
        epochs=5,
    )


def trajectory(lab, net, agent, n, rng, difficulty, explore):
    z = random_pens(rng, n, difficulty)
    x = grasp(rng, n, min(1.15, difficulty))
    ids = lab.prepare(z)
    phi0 = phase(x[:, 1:30])
    # Cross-attempt estimator error is simulated only in this training curriculum.
    memory = np.clip(z[:, 1] + rng.normal(0.0, 1.1 * difficulty, n), -17.8, 17.8)
    bias = rng.normal(0.0, 0.00025, (n, 1, 22))

    def enc(q):
        return q + bias + rng.normal(0.0, 0.00048, q.shape)

    init = initial_obs(
        net, camera(x[:, 1:30], rng, net=net), enc(x[:, None, 1:23])[:, 0], memory
    )
    u0 = motion(net, "catch", run_net(net, "catch", init))
    s, r = lab.rollout(ids, x, u0)
    a = axis(s[:, :, 26:30])
    alive = (np.hypot(a @ FWD, a[:, :, 1]).min(1) > 0.08) & (r[:, 0, 0] >= -1.0e-7)
    alive &= ((abs(s[:, :, 30:52]) / SPEED).max((1, 2)) <= 1) & (
        r[:, :, 0].min(1) > -0.0013
    )
    h = first_obs(
        net,
        init,
        memory,
        camera(s[:, SAMPLE - 1, 1:30], rng, drop=0.03, net=net),
        enc(s[:, -1:, 1:23])[:, 0],
    )
    u = motion(net, "first", run_net(net, "first", h))
    start = phase(s[:, -1, 1:30])
    s, r = lab.rollout(ids, s[:, -1].copy(), u)
    _, ok, _ = cycle_score(s, r, z, start)
    absphase = phase(s[:, -1, 1:30]) - phi0
    alive &= ok & (np.cos(absphase) > np.cos(np.pi / 4))
    results = [alive.mean()]
    items, stats = [], []
    for k in range(1, 5):
        pix = camera(s[:, -1 - LAGS, 1:30], rng, drop=0.14, net=net)
        q = enc(s[:, -1 - JOINT_LAGS, 1:23])
        obs = turn_obs(net, memory, pix, q, k)
        residual = agent.act(obs, 0.122 * explore)
        u = motion(net, "turn", residual)
        start = phase(s[:, -1, 1:30])
        s, r = lab.rollout(ids, s[:, -1].copy(), u)
        score, ok, parts = cycle_score(s, r, z, start)
        absphase = phase(s[:, -1, 1:30]) - phi0
        ok &= np.cos(absphase) > np.cos(np.pi / 4)
        work, travel, heat = energy(s, r)
        reward = (
            score
            + 0.4 * ok
            - 2.4 * work
            - 0.022 * travel
            - 0.8 * heat
            - 0.015 * np.square(residual).sum(1)
        )
        items.append((obs, agent.u, agent.mu, reward, alive, ok, alive & ok))
        stats.append(np.column_stack([reward, parts[:, 1], work, travel, heat])[alive])
        alive = alive & ok
        results.append(alive.mean())
    s, r = lab.rollout(ids, s[:, -1].copy(), net["rest"])
    stop = finish(s, r, z, phi0)
    passed = alive & stop
    results.extend(
        [passed.mean(), np.mean(passed[z[:, 1] < -10]), np.mean(passed[z[:, 1] > 10])]
    )
    if explore:
        learn(agent, items, stop)
    return np.r_[results, np.vstack(stats).mean(0)]


def train(opt):
    torch.manual_seed(opt.seed)
    rng = np.random.default_rng(opt.seed)
    net = dict(np.load(WORK / (opt.init + ".npz")))
    lab = lab_for(net, opt.jobs)
    net.update(reference(lab))
    net["turn_basis"] = basis()
    dim = 4 + len(LAGS) * 5 + len(JOINT_LAGS) * len(USED)
    agent = Learner(dim, len(net["turn_basis"]), opt.lr)
    tic = time.monotonic()
    best = -np.inf
    hist = []
    print("source epoch", net["stage1_epoch"], "dim", dim, flush=True)
    try:
        for it in range(opt.iters):
            amp = min(1.14, 0.72 + it / 320)
            explore = 1.0 - 0.68 * it / opt.iters
            s = trajectory(lab, net, agent, opt.n, rng, amp, explore)
            if it % 10 == 0 or it == opt.iters - 1:
                v = trajectory(
                    lab, net, agent, opt.dev, np.random.default_rng(128713), 1.0, 0.0
                )
                hist.append(np.r_[it, s, v])
                print(
                    it,
                    int(time.monotonic() - tic),
                    "train",
                    s[[0, 4, 5, 8]].round(3),
                    "dev",
                    v.round(4),
                    flush=True,
                )
                merit = v[5] + 0.1 * v[4] + 0.05 * v[8]
                if merit > best:
                    best = merit
                    agent.export(net, "turn")
                    net["turn_epoch"] = it
                np.savez_compressed(WORK / (opt.out + ".npz"), **net)
                np.savetxt(WORK / (opt.out + ".txt"), hist)
    finally:
        lab.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--init", default="stage1")
    ap.add_argument("--out", default="turn")
    ap.add_argument("--n", type=int, default=112)
    ap.add_argument("--dev", type=int, default=208)
    ap.add_argument("--seed", type=int, default=9327885)
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=0.0011)
    ap.add_argument("--iters", type=int, default=480)
    train(ap.parse_args())
