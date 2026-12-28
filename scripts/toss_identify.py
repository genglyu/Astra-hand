"""Distinguish information in passive support, flight and response to a known command."""

import argparse
import time

import numpy as np
import torch
from hand import ROOT
from pen_lab import WORK
from pen_rl import random_pens
from torch import nn
from toss_id import JOINTS, METHODS, TIMES, features, predict
from toss_lab import PalmBatch, grasp, project
from toss_policy import GATE, PRE, READY, policy

MODEL = ROOT / "models/pen_toss_id.npz"


def collect(lab, net, rng, n, amp):
    z = random_pens(rng, n, amp)
    x = grasp(rng, n, amp)
    idx = lab.prepare(z)
    bias = rng.normal(0.0, 0.00025, (n, 1, 22))
    c = rng.normal(0.0, 0.13, (n, 1, 1, 2))

    def joint(q):
        return q[:, :, :22] + bias + rng.normal(0.0, 0.00045, q[:, :, :22].shape)

    def view(q):
        p = project(q) + c
        p += rng.normal(0.0, 0.17, p.shape)
        p[rng.random(p.shape[:2]) < 0.015] = np.nan
        return p

    s, _ = lab.rollout(idx, x, np.tile(READY, (PRE // 2, 1)))
    p0 = view(s[:, [-21], 1:30])
    e0 = joint(s[:, [-1], 1:23])
    u0 = policy(net, p0, e0[:, 0], "lift")
    s, _ = lab.rollout(idx, s[:, -1].copy(), u0)
    p = np.concatenate([p0, view(s[:, TIMES[1:3] - 1, 1:30])], axis=1)
    e = np.concatenate([e0, joint(s[:, JOINTS[1:5] - 1, 1:23])], axis=1)
    u = policy(net, p, e[:, -1], "receive")
    s, _ = lab.rollout(idx, s[:, -1].copy(), u[:, : (100 - GATE) // 2])
    p = np.concatenate([p, view(s[:, [-1], 1:30])], axis=1)
    e = np.concatenate([e, joint(s[:, [-1], 1:23])], axis=1)
    return p, e, z


def fit(net, name, x, y, iterations):
    idx = int(0.9 * len(x))
    mu = np.nanmean(x[:idx], axis=0)
    scale = np.maximum(0.001, np.nanstd(x[:idx], axis=0))
    net[name + "_mean"] = mu
    net[name + "_scale"] = scale
    X = torch.FloatTensor(np.clip(np.nan_to_num((x - mu) / scale), -4.0, 4.0))
    Y = torch.FloatTensor(y / 12.0)
    model = nn.Sequential(
        nn.Linear(x.shape[1], 72),
        nn.Tanh(),
        nn.Linear(72, 48),
        nn.Tanh(),
        nn.Linear(48, 24),
        nn.Tanh(),
        nn.Linear(24, 1),
    )
    optim = torch.optim.AdamW(model.parameters(), lr=0.002)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(optim, iterations, eta_min=0.0001)
    best = np.inf
    for epoch in range(iterations):
        for ids in torch.randperm(idx).split(256):
            diff = model(X[ids]).ravel() - Y[ids]
            loss = (torch.sqrt(0.003 + diff.square()) + 0.07 * diff.square()).mean()
            optim.zero_grad()
            loss.backward()
            optim.step()
        sch.step()
        if epoch % 5 == 0 or epoch + 1 == iterations:
            err = abs(model(X[idx:]).ravel().detach().numpy() * 12 - y[idx:]).mean()
            if err < best:
                best = err
                net[name + "_layers"] = 4
                net[name + "_epoch"] = epoch
                for j, layer in enumerate(model[::2]):
                    net[f"{name}_w{j}"] = layer.weight.detach().numpy().T.copy()
                    net[f"{name}_b{j}"] = layer.bias.detach().numpy().copy()
    dev = predict(net, name, x[idx:])
    assert abs(abs(dev - y[idx:]).mean() - best) < 0.0001
    print(name, round(best, 3), np.mean(dev * y[idx:] > 0.0), flush=True)


def train(opt):
    rng = np.random.default_rng(opt.seed)
    torch.manual_seed(opt.seed)
    suffix_id = "_home" if opt.home else "_probe" if opt.probe else ""
    cache = WORK / f"info{suffix_id}.npz"
    if not opt.reuse:
        lab = PalmBatch(opt.jobs)
        tic = time.monotonic()
        rows = []
        nets = [
            dict(np.load(ROOT / "models" / f"pen_toss{suffix}.npz"))
            for suffix in ((suffix_id,) if suffix_id else ("", "_high"))
        ]
        try:
            for i in range(opt.batches):
                high = i % len(nets)
                p, e, z = collect(lab, nets[high], rng, opt.n, rng.uniform(0.85, 1.18))
                rows.append((p, e, z, np.full(len(p), float(high))))
                if i % 16 == 0:
                    print(i, int(time.monotonic() - tic), flush=True)
        finally:
            lab.close()
        np.savez(
            cache,
            **dict(
                zip(
                    ["p", "e", "z", "high"],
                    [np.concatenate(a) for a in zip(*rows, strict=True)],
                    strict=True,
                )
            ),
        )
    with np.load(cache) as raw:
        p, e, z, h = [raw[k] for k in ("p", "e", "z", "high")]
    net = {}
    for name in METHODS:
        fit(net, name, features(name, p, e, h), z[:, 1], opt.epochs)
    np.savez_compressed(MODEL.with_name(f"pen_toss{suffix_id}_id.npz"), **net)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=372413)
    ap.add_argument("--n", type=int, default=144)
    ap.add_argument("--batches", type=int, default=160)
    ap.add_argument("--jobs", type=int, default=7)
    ap.add_argument("--epochs", type=int, default=64)
    ap.add_argument("--reuse", action="store_true")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--home", action="store_true")
    group.add_argument("--probe", action="store_true")
    train(ap.parse_args())
