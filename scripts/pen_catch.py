"""Context-conditioned stochastic motor primitives, PPO with a state-value baseline."""

import argparse
import time

import numpy as np
import torch
from pen_lab import FRAC, Q0, TARGET, U0, WORK, axis, grasp, starts
from pen_slots import training_setup
from spin import HIGH, LOW, SPEED
from torch import nn

np.set_printoptions(precision=3, suppress=True, linewidth=120)


def contexts(xx, z):
    a = axis(xx[:, 26:30])
    com = xx[:, 23:26] * 1e3 + z[:, 1:2] * a
    f = xx[:, 1:23] - Q0[:22]
    return np.column_stack(
        [
            (com[:, 0] - 13) / 14,
            (com[:, 2] - 149) / 3,
            (com[:, 1] + 24.7) / 0.7,
            (a[:, 2] + 0.179) / 0.04,
            a[:, 1] / 0.025,
            f[:, [13, 18]] / 0.04,
            f[:, [14, 19]] / 0.012,
            f[:, 17] / 0.016 - 0.5,
        ]
    )


def makebasis():
    B = np.zeros((10, 120, 22))
    B[0, :20, [13, 18]] = 0.48
    B[1, 20:41, [13, 18]] = 0.31
    B[2, 41:70, [13, 18]] = 0.21
    B[3, :20, 14] = 0.056
    B[3, :20, 19] = -0.056
    B[4, 20:50, 14] = 0.068
    B[4, 20:50, 19] = -0.068
    B[5, 50:80, 14] = 0.068
    B[5, 50:80, 19] = -0.068
    B[6, :40, 15] = 0.29
    B[6, :40, 20] = 0.29
    B[7, 40:73, 15] = 0.29
    B[7, 40:73, 20] = 0.29
    B[8, :40, 14] = 0.044
    B[8, :40, 19] = 0.044
    B[9, :40, 13] = 0.08
    B[9, :40, 18] = -0.08
    return B


B = makebasis()


def prep(u):
    return np.clip(U0 + (u @ B.reshape(len(B), -1)).reshape(len(u), -1, 22), LOW, HIGH)


def metrics(s, r, z):
    x = s[:, -1]
    a = axis(x[:, 26:30])
    c = x[:, 23:26] * 1e3 + z[:, 1:2] * a
    speed = (abs(s[:, :, 30:52]).max(1) / SPEED).max(1)
    depth = -1e3 * r[:, :, 0].min(1)
    grip = (r[:, -50:, 1] > 0.005).mean(1)
    e = c - TARGET
    err = np.linalg.norm(e, axis=1)
    diff = np.linalg.norm(a - [0.981, -0.002, -0.194], axis=1)
    rot = np.linalg.norm(x[:, -3:-1], axis=1)
    pos = np.linalg.norm(x[:, 52:55], axis=1)
    flex = np.linalg.norm(
        x[:, [14, 15, 16, 19, 20, 21]] - [0.18, -0.01, 0.25, 0.18, 0.145, 0.25], axis=1
    )
    cost = (
        np.log1p((err / 4) ** 2)
        + 0.55 * np.log1p((diff / 0.135) ** 2)
        + 0.12 * np.log1p((rot / 2) ** 2)
        + 0.12 * np.log1p((pos / 0.08) ** 2)
        + 0.14 * np.log1p((flex / 0.12) ** 2)
    )
    reward = (
        -np.minimum(cost, 6)
        - 0.7 * (1 - grip)
        - np.minimum(
            1.2, 1.8 * np.maximum(depth - 1.0, 0) + 2 * np.maximum(speed - 0.9, 0)
        )
    )
    good = (
        (err < 4)
        & (diff < 0.09)
        & (rot < 2)
        & (grip > 0.95)
        & (speed <= 1)
        & (depth < 1.3)
    )
    reward += 0.45 * good
    return reward, np.column_stack([e, diff, rot, pos, speed, depth, good])


def network(d, n):
    m = nn.Sequential(
        nn.Linear(d, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, n)
    )
    nn.init.orthogonal_(m[-1].weight, 0.01)
    nn.init.zeros_(m[-1].bias)
    return m


def ppo(actor, critic, oa, oc, x, U, ret, mu, sigma, epochs=6):
    x = torch.tensor(x, dtype=torch.float32)
    v = torch.tensor(ret, dtype=torch.float32)
    adv = v - critic(x).detach().ravel()
    adv = (adv - adv.mean()) / (adv.std() + 1e-6)
    scores0 = -0.5 * ((U - mu) / sigma).square().sum(1)
    for _ in range(epochs):
        mean = actor(x)
        scores = -0.5 * ((U - mean) / sigma).square().sum(1)
        delta = scores - scores0
        ratio = torch.exp(delta)
        clip = ratio.clamp(0.80, 1.20)
        obj = torch.minimum(ratio * adv, clip * adv).mean()
        loss = -obj + 0.001 * mean.square().mean()
        if ((ratio - 1) - delta).mean().item() < 0.06:
            oa.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(actor.parameters(), 3.0)
            oa.step()
        pred = critic(x).ravel()
        oc.zero_grad()
        (pred - v).square().mean().backward()
        oc.step()


def run(opt):
    WORK.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(opt.seed)
    rng = np.random.default_rng(opt.seed)
    lab = training_setup(opt)
    n = opt.n
    tic = time.perf_counter()
    actor = network(10, len(B))
    critic = network(10, 1)
    oa = torch.optim.Adam(actor.parameters(), lr=0.002)
    oc = torch.optim.Adam(critic.parameters(), lr=0.006)
    for epoch in range(opt.iters):
        a = min(1, 0.60 + epoch / 75)
        z = np.column_stack(
            [
                rng.uniform(13, 15, n),
                rng.uniform(-15, 15, n) * a,
                rng.uniform(0.61, 0.79, n),
                np.full(n, FRAC),
            ]
        )
        x = grasp(rng, n, 0.55 * a)
        obs = contexts(x, z)
        obs[:, 1:] *= 0.12
        mu = actor(torch.FloatTensor(obs)).detach()
        sigma = 0.25 * (0.32 + 0.68 * max(0.0, 1 - epoch / opt.iters))
        nse = torch.randn_like(mu)
        U = mu + nse * sigma
        u = prep(U.numpy())
        ids = lab.prepare(z)
        s, r = lab.rollout(ids, x, u)
        rew, res = metrics(s, r, z)
        ppo(actor, critic, oa, oc, obs, U, rew, mu, sigma)
        if epoch % 10 == 0 or epoch + 1 >= opt.iters:
            zz = np.array([[14.0, v, 0.7, FRAC] for v in np.arange(-15.0, 16.0, 2.5)])
            xx = starts(np.zeros(len(zz)))
            state = contexts(xx, zz)
            state[:, 1:] *= 0.12
            test = actor(torch.FloatTensor(state)).detach().numpy()
            ss, rr = lab.rollout(lab.prepare(zz), xx, prep(test))
            ret, t = metrics(ss, rr, zz)
            print(
                epoch,
                int(time.perf_counter() - tic),
                "train",
                round(rew.mean(), 2),
                round(res[:, -1].mean(), 2),
                "eval",
                round(ret.mean(), 2),
                int(t[:, -1].sum()),
                "end",
                t[:, 0].round(1),
                "axis err°",
                np.round(t[:, 3] * 57).astype(int),
                "a",
                test[[0, -1], 0].round(2),
                flush=True,
            )
            torch.save(actor.state_dict(), WORK / f"{opt.out}.pt")
    lab.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--upper", action="store_true")
    ap.add_argument("--seed", type=int, default=492499)
    ap.add_argument("--n", type=int, default=384)
    ap.add_argument("--iters", type=int, default=320)
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--out", default="teacher0")
    run(ap.parse_args())
