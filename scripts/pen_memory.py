"""Learn a scalar cross-attempt memory from observable motion.

The pen's hidden balance is a supervision target in simulation only.
Inputs to the first estimator are collected with zero prior. The second
estimator sees a noisy prior and the response to the resulting actions.
"""

import argparse
import time

import numpy as np
import torch
from pen_lab import WORK, grasp
from pen_policy import (
    HISTORY,
    SAMPLE,
    first_obs,
    history,
    initial_obs,
    motion,
    run_net,
)
from pen_rl import camera, random_pens
from pen_slots import lab_for
from torch import nn


def prior(rng, z, first):
    n = len(z)
    if first:
        return np.zeros(n)
    # Include poor guesses for training the second update.
    jitter = rng.choice([1.0, 2.5, 5.5], size=n, p=[0.55, 0.37, 0.08])
    return np.clip(z[:, 1] + jitter * rng.normal(size=n), -17.8, 17.8)


def collect(lab, net, n, rng, first, stress=1.0):
    held = "grip_epoch" in net
    if held:
        from pen_grip import established

        z, x, look = established(lab, rng, n, stress)
        ids = np.arange(n)
    else:
        z = random_pens(rng, n, stress)
        x = grasp(rng, n, stress)
        look = x[:, 1:30]
        ids = lab.prepare(z)
    mem = prior(rng, z, first)
    pix_bias = rng.normal(0.0, 0.12, (n, 1, 1, 2))
    enc_bias = rng.normal(0.0, 0.00025, (n, 1, 22))

    def enc(q):
        return q[..., :22] + enc_bias + rng.normal(0.0, 0.00045, q[..., :22].shape)

    def observe(q, drop=0.035):
        return camera(q, rng, sigma=0.17, drop=drop, net=net) + pix_bias

    inp = observe(look[:, None], drop=0.004)
    e0 = enc(x[:, None, 1:23])
    if held:
        from pen_policy import held_obs

        h0, g = held_obs(net, inp, e0[:, 0], mem)
        u0 = motion(net, "grip", run_net(net, "grip", g))
    else:
        h0 = initial_obs(net, inp, e0[:, 0], mem)
        u0 = motion(net, "catch", run_net(net, "catch", h0))
    s, _ = lab.rollout(ids, x, u0)
    times = HISTORY[(HISTORY > 0) & (HISTORY < 240)]
    p0 = observe(s[:, times - 1, 1:30])
    e1 = enc(s[:, times - 1, 1:23])
    h1 = first_obs(
        net, h0, mem, p0[:, np.searchsorted(times, SAMPLE)], enc(s[:, -1:, 1:23])[:, 0]
    )
    step = "enter" if held else "first"
    u1 = motion(net, step, run_net(net, step, h1))
    s, _ = lab.rollout(ids, s[:, -1].copy(), u1[:, :110])
    times = HISTORY[HISTORY > 240] - 240
    p1 = observe(s[:, times - 1, 1:30], drop=0.105)
    e2 = enc(s[:, times - 1, 1:23])
    pixels = np.concatenate([inp, p0, p1], axis=1)
    encoders = np.concatenate([e0, e1, e2], axis=1)
    commands = np.concatenate([u0, u1], 1)
    return history(pixels, encoders, commands, mem), z


def collect_data(lab, net, n, rng, first, chunk, start):
    rows, target = [], []
    for i in range(0, n, chunk):
        x, y = collect(
            lab, net, min(chunk, n - i), rng, first, stress=rng.uniform(0.9, 1.18)
        )
        rows.append(x)
        target.append(y)
        if i % (chunk * 32) == 0:
            print(
                "data",
                "infer" if first else "refine",
                i,
                int(time.monotonic() - start),
                flush=True,
            )
    return np.vstack(rows), np.vstack(target)


def normalize(x):
    mu = np.nanmean(x, 0)
    scale = np.nanstd(x, 0)
    h = len(HISTORY)
    floor = np.r_[np.full(4 * h, 0.65), np.full(h, 0.34), np.full(12 * h, 0.003), 1.0]
    return mu, np.maximum(scale, floor)


def fit(net, name, data, iters):
    x, z = data
    n = int(len(x) * 0.91)
    mean, scale = normalize(x[:n])
    net[name + "_mean"] = mean
    net[name + "_scale"] = scale
    norm = np.clip(np.nan_to_num((x - mean) / scale), -4.0, 4.0)
    X = torch.FloatTensor(norm)
    target = z[:, 1] - x[:, -1]
    unit = 12.0 if name == "infer" else 2.0
    y = torch.FloatTensor(target / unit)
    model = nn.Sequential(
        nn.Linear(x.shape[1], 96),
        nn.Tanh(),
        nn.Linear(96, 64),
        nn.Tanh(),
        nn.Linear(64, 32),
        nn.Tanh(),
        nn.Linear(32, 1),
    )
    optim = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.004)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(optim, iters, eta_min=0.00008)
    best = np.inf
    for epoch in range(iters):
        for idx in torch.randperm(n).split(256):
            diff = (model(X[idx]).ravel() - y[idx]) * unit
            loss = (torch.sqrt(0.5 + diff.square()) + 0.012 * diff.square()).mean()
            optim.zero_grad()
            loss.backward()
            optim.step()
        sch.step()
        if epoch % 5 == 0 or epoch == iters - 1:
            with torch.no_grad():
                est = model(X[n:]).ravel().numpy() * unit + x[n:, -1]
            error = np.abs(np.clip(est, -17.8, 17.8) - z[n:, 1])
            heavy = abs(z[n:, 1]) > 8.0
            sign = np.mean(est[heavy] * z[n:, 1][heavy] > 0.0)
            print(
                name,
                epoch,
                "MAE and p50/p90/p99 mm",
                np.r_[error.mean(), np.percentile(error, [50, 90, 99])].round(3),
                "direction",
                round(sign, 4),
                flush=True,
            )
            if error.mean() < best:
                best = error.mean()
                layers = [v for v in model if isinstance(v, nn.Linear)]
                net[name + "_layers"] = len(layers)
                for j, v in enumerate(layers):
                    net[f"{name}_w{j}"] = v.weight.detach().numpy().T.copy()
                    net[f"{name}_b{j}"] = v.bias.detach().numpy().copy()
                net[name + "_epoch"] = epoch
    check = run_net(net, name, norm[n:]).ravel() * unit + x[n:, -1]
    mae = np.mean(abs(np.clip(check, -17.8, 17.8) - z[n:, 1]))
    assert abs(best - mae) < 1.0e-4


def train(opt):
    torch.manual_seed(opt.seed)
    rng = np.random.default_rng(opt.seed)
    net = dict(np.load(WORK / (opt.init + ".npz")))
    print(
        "starting from", net["stage1_epoch"], net.get("grip_epoch", "open"), flush=True
    )
    lab = lab_for(net, opt.jobs)
    begin = time.monotonic()
    try:
        for name in ("infer", "refine"):
            path = WORK / f"{opt.out}_{name}_data.npz"
            if opt.reuse:
                with np.load(path) as cache:
                    data = cache["observed"], cache["physics"]
            else:
                data = collect_data(
                    lab, net, opt.n, rng, name == "infer", opt.chunk, begin
                )
                np.savez(path, observed=data[0], physics=data[1])
            fit(net, name, data, opt.iters)
            np.savez_compressed(WORK / (opt.out + ".npz"), **net)
    finally:
        lab.close()
    print("time", round(time.monotonic() - begin, 1), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--init", default="stage1")
    ap.add_argument("--out", default="stage2")
    ap.add_argument("--seed", type=int, default=4632932)
    ap.add_argument("--n", type=int, default=24576)
    ap.add_argument("--iters", type=int, default=96)
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--chunk", type=int, default=192)
    ap.add_argument("--reuse", action="store_true")
    train(ap.parse_args())
