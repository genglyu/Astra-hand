"""Train a one-frame prediction used during the fixed-wrist turn, under 60 ms latency."""

import argparse
import time

import numpy as np
import torch
from hand import ROOT
from pen_delay import PAST, vector
from pen_judge import EDGE
from pen_lab import WORK, Batch, grasp
from pen_policy import (
    JOINT_LAGS,
    LAGS,
    SAMPLE,
    first_obs,
    initial_obs,
    motion,
    run_net,
    turn_obs,
)
from pen_rl import camera, random_pens
from pen_slots import project
from torch import nn

MODEL = ROOT / "models/pen_delay.npz"


def simulate(lab, net, rng, n):
    amp = rng.uniform(0.85, 1.23)
    z = random_pens(rng, n, amp)
    x = grasp(rng, n, amp)
    ids = lab.prepare(z)
    mem = np.clip(z[:, 1] + rng.normal(0.0, 1.5, n), -17.8, 17.8)
    mem[rng.random(n) < 0.48] = 0.0
    bias = rng.normal(0.0, 0.00025, (n, 1, 22))

    def enc(q):
        return q + bias + rng.normal(0.0, 0.00045, q.shape)

    def example(s, t):
        p = camera(s[:, -1 - PAST, 1:30], rng, drop=0.12)
        joints = enc(s[:, -1 - JOINT_LAGS, 1:23])
        target = project(s[:, -21, 1:30])
        # Limit the effect of very distant failed trajectories on supervised labels.
        usable = np.isfinite(target).all((1, 2)) & (
            np.abs(target - np.array([240, 180])).max((1, 2)) < 255
        )
        return np.column_stack([vector(p, joints), target.reshape(n, -1)])[usable]

    h = initial_obs(net, camera(x[:, 1:30], rng), enc(x[:, None, 1:23])[:, 0], mem)
    s, _ = lab.rollout(ids, x, motion(net, "catch", run_net(net, "catch", h)))
    catch = example(s, 0)
    h = first_obs(
        net,
        h,
        mem,
        camera(s[:, SAMPLE - 1, 1:30], rng, drop=0.05),
        enc(s[:, [-1], 1:23])[:, 0],
    )
    cmd = motion(net, "first", run_net(net, "first", h))
    mem = np.clip(z[:, 1] + rng.normal(0.0, 1.3, n), -17.8, 17.8)
    bank = []
    for k in range(1, 5):
        s, _ = lab.rollout(ids, s[:, -1].copy(), cmd)
        bank.append(example(s, k))
        h = turn_obs(
            net,
            mem,
            camera(s[:, -1 - LAGS, 1:30], rng, drop=0.17),
            enc(s[:, -1 - JOINT_LAGS, 1:23]),
            k,
        )
        cmd = motion(net, "turn", run_net(net, "turn", h))
    return catch, np.vstack(bank)


def train(data, net, name, epochs):
    x = data[:, :-4]
    y = data[:, -4:]
    n = int(0.91 * len(data))
    center = np.nanmean(x[:n], 0)
    scale = np.maximum(np.nanstd(x[:n], 0), 0.001)
    mu = np.mean(y[:n], 0)
    sd = np.maximum(np.std(y[:n], 0), 0.35)
    net[name + "_mean"] = center
    net[name + "_scale"] = scale
    net[name + "_ymean"] = mu
    net[name + "_ystd"] = sd
    h = torch.FloatTensor(np.clip(np.nan_to_num((x - center) / scale), -5.0, 5.0))
    y = torch.FloatTensor((y - mu) / sd)
    reg = nn.Sequential(
        nn.Linear(x.shape[1], 72),
        nn.Tanh(),
        nn.Linear(72, 48),
        nn.Tanh(),
        nn.Linear(48, 4),
    )
    optim = torch.optim.AdamW(reg.parameters(), lr=0.003)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(optim, epochs, eta_min=0.0002)
    best = np.inf
    for epoch in range(epochs):
        for idx in torch.randperm(n).split(256):
            err = reg(h[idx]) - y[idx]
            loss = torch.sqrt(0.001 + err.square()).mean()
            optim.zero_grad()
            loss.backward()
            optim.step()
        decay.step()
        with torch.no_grad():
            err = abs((reg(h[n:]) - y[n:]).numpy() * sd)
        if err.mean() < best:
            net[name + "_epoch"] = epoch
            net[name + "_layers"] = 3
            best = err.mean()
            for i, layer in enumerate(reg[::2]):
                net[f"{name}_w{i}"] = layer.weight.detach().numpy().T.copy()
                net[f"{name}_b{i}"] = layer.bias.detach().numpy().copy()
    print(name, len(h), best, net[name + "_epoch"], flush=True)


def main(opt):
    rng = np.random.default_rng(opt.seed)
    torch.manual_seed(opt.seed)
    path = WORK / "delay_obs.npz"
    if opt.reuse:
        with np.load(path) as d:
            a, b = d["catch"], d["cycle"]
    else:
        policy = dict(np.load(EDGE))
        lab = Batch(opt.jobs)
        data = []
        start = time.monotonic()
        try:
            for k in range(opt.chunks):
                data.append(simulate(lab, policy, rng, opt.n))
                if k % 8 == 0:
                    print(k, int(time.monotonic() - start), flush=True)
        finally:
            lab.close()
        a, b = map(np.vstack, zip(*data, strict=True))
        np.savez(path, catch=a, cycle=b)
    net = {}
    train(a, net, "catch", opt.epochs)
    train(b, net, "cycle", opt.epochs)
    np.savez_compressed(MODEL, **net)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=943481)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--chunks", type=int, default=60)
    ap.add_argument("--n", type=int, default=144)
    ap.add_argument("--epochs", type=int, default=75)
    ap.add_argument("--reuse", action="store_true")
    main(ap.parse_args())
