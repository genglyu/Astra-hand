"""PPO curriculum for noisy balance estimates and joint / camera feedback.

Full state is used for training scores and observation simulation. Only
the exported NumPy networks and actuator bases run on the edge.
"""

import argparse
import time

import numpy as np
import torch
from pen_catch import B, metrics, network, ppo
from pen_lab import FRAC, Q0, TARGET, U0, WORK, axis, grasp
from pen_policy import SAMPLE, first_obs, initial_obs, motion
from pen_slots import logical, project, reference, training_setup
from spin import FWD, HIGH, LOW, SPEED


def calibrate(upper=False):
    rng = np.random.default_rng(117)
    x = grasp(rng, 8192)
    p = project(x[:, 1:30], upper).reshape(len(x), 4) + rng.normal(0, 0.19, (len(x), 4))
    state = np.column_stack([x[:, 23:26] * 1000.0, axis(x[:, 26:30])])
    coef = np.linalg.lstsq(p - p.mean(0), state - state.mean(0), rcond=None)[0]
    ref = np.tile(Q0, (3, 1))
    ref[:, 22:25] = (
        TARGET - np.array([-15.0, 0.0, 15.0])[:, None] * np.r_[0.981, -0.002, -0.194]
    ) * 0.001
    endpoints = project(ref, upper).reshape(3, 4)
    return {
        "q0": Q0[:22],
        "pix_mu": p.mean(0),
        "pix_reg": coef,
        "xyz_mu": state.mean(0),
        "rest_enc": np.r_[0.18, -0.009, 0.25, 0.18, 0.003, 0.18, 0.145, 0.25, 0.18],
        "rest_px": endpoints[1],
        "rest_shift": (endpoints[2] - endpoints[0]) / 30.0,
        "min_u": logical(LOW) if upper else LOW,
        "max_u": logical(HIGH) if upper else HIGH,
    }


def basis():
    rows = []
    # Local flexion, abduction and PIP residuals with overlapping time windows.
    t = np.arange(0, 480, 2)
    for mid, dt in ((54, 95), (178, 123), (315, 113), (427, 81)):
        envelope = 0.5 + 0.5 * np.cos(np.pi * np.clip((t - mid) / dt, -1, 1))
        for channel, scale in (
            (13, 0.160),
            (18, 0.160),
            (14, 0.070),
            (19, 0.070),
            (15, 0.245),
            (20, 0.245),
        ):
            v = np.zeros((240, 22))
            v[:, channel] = scale * envelope
            rows.append(v)
    return np.stack(rows)


def templates(upper=False):
    ref = reference(upper)
    net = calibrate(upper)
    if upper:
        net["upper"] = True
    net.update(
        catch_basis=B,
        catch_base=np.tile(U0, (120, 1)),
        first_basis=basis(),
        first_base=ref["entry"],
        turn_base=ref["steer"][0],
        rest=ref["brake"][int(ref["brakefallback"])],
    )
    return net


def random_pens(rng, n, noise=1.0):
    mass = rng.uniform(10.5, 17.5, n)
    mu = rng.uniform(0.52, 0.88, n)
    c = rng.uniform(0.0, 15.8, n)
    # Give the hardest tail enough experience. Never use appearance to assign end weight.
    extreme = rng.random(n) < 0.48
    c[extreme] = rng.uniform(11.0, 15.9, extreme.sum())
    c *= rng.choice([-1.0, 1.0], size=n)
    frac = rng.uniform(0.282, 0.333, n)
    frac[rng.random(n) < 0.5] = FRAC
    return np.column_stack(
        [14.0 + noise * (mass - 14.0), c, 0.7 + noise * (mu - 0.7), frac]
    )


def camera(q, rng, sigma=0.19, drop=0.0, *, net=None):
    pix = project(q, net is not None and net.get("upper", False))
    pix += rng.normal(0.0, sigma, pix.shape) + rng.normal(
        0.0, sigma * 0.65, (*pix.shape[:-2], 1, 2)
    )
    if drop:
        pix[rng.random(pix.shape[:-2]) < drop] = np.nan
    return pix


def cycle_score(s, r, z, phase0):
    a = axis(s[:, :, 26:30])
    p = a @ FWD
    rad = np.hypot(p, a[:, :, 1])
    phi = np.arctan2(-a[:, :, 1], p)
    w = np.unwrap(np.column_stack([phase0, phi]), axis=1) / (2 * np.pi)
    total = w[:, -1] - w[:, 0]
    turn_error = abs(total - 1)
    backward = np.maximum(-np.diff(w, axis=1), 0.0).sum(1)
    low = rad.min(1)
    mean = rad.mean(1)
    speed = (abs(s[:, :, 30:52]).max(1) / SPEED).max(1)
    depth = -r[:, :, 0].min(1) * 1e3
    touch = (r[:, :, 1] > 0.005).mean(1)
    passed = (
        (turn_error < 0.125)
        & (low > 0.08)
        & (mean > 0.29)
        & (speed <= 1)
        & (depth < 1.3)
        & (touch > 0.90)
    )
    c = s[:, -1, 23:26] * 1e3 + a[:, -1] * z[:, 1:2]
    distance = np.linalg.norm((c - [8.6, -26.0, 141.8]) / [3.0, 3.0, 1.8], axis=-1)
    vel = s[:, -1, 52:55]
    phase_cost = np.maximum(turn_error - 0.02, 0.0) * 6.0
    quality = (
        1.15 * np.clip((low - 0.08) / 0.065, -1.0, 1.0)
        + 0.65 * np.clip((mean - 0.29) / 0.10, -1.0, 1.0)
        - 0.76 * np.minimum(phase_cost, 2.0)
        - 0.42 * np.minimum(2.0, np.log1p(distance**2))
        - 0.48 * np.minimum(1.5, 3.0 * np.maximum(depth - 0.90, 0.0))
        - 0.24 * np.minimum(1.0, 10 * backward)
        - 0.12 * np.minimum(1.0, np.linalg.norm(vel - [-0.08, 0, 0], axis=1) * 5)
    )
    rew = (
        1.8 * passed
        + quality
        - 0.45 * np.clip(10 * (speed - 0.90), 0.0, 2.0)
        - 0.6 * (1 - touch)
    )
    return (
        rew,
        passed,
        np.column_stack([turn_error, low, mean, depth, touch, speed, distance]),
    )


def phase(q):
    a = axis(q[..., 25:29])
    return np.arctan2(-a[..., 1], a @ FWD)


class Learner:
    def __init__(self, dim, n, lr, initial=None):
        self.actor = network(dim, n)
        self.critic = network(dim, 1)
        if initial is not None:
            self.actor.load_state_dict(
                torch.load(initial, map_location="cpu", weights_only=True)
            )
        self.oa = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.oc = torch.optim.Adam(self.critic.parameters(), lr=0.0055)

    def act(self, obs, sigma):
        self.mu = self.actor(torch.FloatTensor(obs)).detach()
        self.obs = obs
        self.std = sigma
        self.u = self.mu + sigma * torch.randn_like(self.mu) if sigma else self.mu
        return self.u.numpy()

    def learn(self, ret):
        ppo(
            self.actor,
            self.critic,
            self.oa,
            self.oc,
            self.obs,
            self.u,
            ret,
            self.mu,
            self.std,
        )

    def export(self, net, name):
        layers = [v for v in self.actor if isinstance(v, torch.nn.Linear)]
        net[name + "_layers"] = len(layers)
        for j, v in enumerate(layers):
            net[f"{name}_w{j}"] = v.weight.detach().numpy().T.copy()
            net[f"{name}_b{j}"] = v.bias.detach().numpy().copy()


def step(lab, net, agents, n, rng, noise, explore):
    z = random_pens(rng, n, noise)
    x = grasp(rng, n, noise)
    ids = lab.prepare(z)
    # During this curriculum an imperfect memory is simulated with noise;
    # at evaluation it is replaced entirely by the history estimator.
    memory = z[:, 1] + rng.normal(size=n) * (1.1 * noise)
    px = camera(x[:, 1:30], rng, net=net)
    enc = x[:, 1:23] + rng.normal(0.0, 0.00055, (n, 22))
    first = initial_obs(net, px, enc, memory)
    f0 = agents[0].act(first, 0.070 * explore)
    a0 = motion(net, "catch", f0)
    s, r = lab.rollout(ids, x, a0)
    ready, t = metrics(s, r, z)
    q = s[:, -1]
    alive = (t[:, -2] < 1.3) & (t[:, -3] < 1) & (r[:, 0, 0] >= -1.0e-7)
    low = axis(s[:, :, 26:30])
    low = np.hypot(low @ FWD, low[:, :, 1]).min(1)
    alive &= low > 0.08
    seen = camera(s[:, SAMPLE - 1, 1:30], rng, drop=0.028, net=net)
    enc = q[:, 1:23] + rng.normal(0.0, 0.00055, (n, 22))
    obs = first_obs(net, first, memory, seen, enc)
    f1 = agents[1].act(obs, 0.145 * explore)
    u1 = motion(net, "first", f1)
    del s, r
    # Split training transitions at the actual delayed camera decision.
    s, r = lab.rollout(ids, q, u1)
    score, good, details = cycle_score(s, r, z, phase(x[:, 1:30]))
    final = score + 0.5 * alive - 0.002 * (f1 * f1).sum(1)
    if explore:
        agents[0].learn(
            final
            + 0.6 * np.maximum(ready, -4.0)
            + 0.75 * alive
            + np.minimum(0.6, (low - 0.08) * 6.0)
        )
        agents[1].learn(final)
    return np.r_[
        final.mean(),
        alive.mean(),
        good.mean(),
        np.mean(alive & good),
        *(np.mean((good & alive)[z[:, 1] * sg > 10]) for sg in [-1, 1]),
        np.median(details, 0)[[1, 3, 6]],
    ]


def train(opt):
    WORK.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(opt.seed)
    rng = np.random.default_rng(opt.seed)
    net = templates(opt.upper)
    agents = [
        Learner(10, len(B), 0.00063, WORK / (opt.init + ".pt")),
        Learner(35, len(net["first_basis"]), 0.00117),
    ]
    lab = training_setup(opt)
    begin = time.monotonic()
    hist = []
    best = -np.inf
    try:
        for it in range(opt.iters):
            noise = min(1.0, 0.72 + it / 300)
            explore = 1.0 - 0.63 * it / opt.iters
            s = step(lab, net, agents, opt.n, rng, noise, explore)
            if it % 10 == 0 or it == opt.iters - 1:
                v = step(
                    lab, net, agents, opt.n, np.random.default_rng(932823), 1.0, 0.0
                )
                hist.append(np.r_[it, s, v])
                merit = v[3] + 0.14 * v[0]
                print(
                    it,
                    int(time.monotonic() - begin),
                    "rollout",
                    s[:4].round(3),
                    "dev",
                    v.round(3),
                    flush=True,
                )
                if merit > best:
                    best = merit
                    for actor, name in zip(agents, ("catch", "first"), strict=True):
                        actor.export(net, name)
                    net["stage1_epoch"] = it
                np.savez_compressed(WORK / (opt.out + ".npz"), **net)
                np.savetxt(WORK / (opt.out + ".txt"), hist)
    finally:
        lab.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--upper", action="store_true")
    ap.add_argument("--init", default="teacher0")
    ap.add_argument("--out", default="stage1")
    ap.add_argument("--n", type=int, default=320)
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--iters", type=int, default=480)
    ap.add_argument("--seed", type=int, default=193733)
    train(ap.parse_args())
