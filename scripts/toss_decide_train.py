"""Predict which of two frozen PPO policies can retrieve a previously unseen pen.

The policies never receive the identity of the pen. This experiment samples
both counterfactual outcomes during training only. At inference a single set
of weights is selected before release from 340 ms of ordinary sensor history.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from hand import ROOT
from pen_lab import WORK
from pen_policy import run_net
from pen_protocol import checksum
from torch import nn
from toss_chain import KEYS, step
from toss_decide import CAM, ENC, OPTIONS, vector
from toss_lab import PalmBatch, grasp, project
from toss_policy import PRE, READY
from toss_robust import draw, prepare

FROZEN = [ROOT / f"models/pen_toss_{k}.npz" for k in OPTIONS]
TARGET = ROOT / "models/pen_toss_decide.npz"


class Actor:
    def __init__(self, net, k):
        self.net = net
        self.k = k

    def act(self, h, sigma):
        assert sigma == 0
        return run_net(self.net, self.k, h)


def sample(lab, networks, rng, n):
    z = draw(rng, n)
    x = grasp(rng, n, 1.17)
    z[:, 5] = np.deg2rad(rng.uniform(2.0, 9.0, n))
    z[rng.random(n) < 0.115, 5] = 0
    z[:, 8] = rng.integers(0, 5, n)
    z[:, 9:11] = rng.uniform(-1.9, 1.9, (n, 2))
    k = prepare(lab, z)
    s, r = lab.rollout(k, x, np.tile(READY, (PRE // 2, 1)))
    assert np.all(r[:, 0, 0] >= -1e-7)
    hist = np.concatenate([x[:, None], s], 1)
    pix = (
        project(hist[:, CAM, 1:30])
        + z[:, None, None, 9:11]
        + rng.normal(0, 0.18, (n, len(CAM), 2, 2))
    )
    pix[rng.random((n, len(CAM))) < 0.013] = np.nan
    q = (
        hist[:, ENC, 1:23]
        + rng.normal(0, 0.00025, (n, 1, 22))
        + rng.normal(0, 0.00045, (n, len(ENC), 22))
    )
    initial = s[:, [-21, -1]].copy()
    seed = rng.integers(2**31)
    one = []
    two = []
    for net in networks:
        a = {k: (Actor(net, k), 0.0) for k in KEYS}
        noise = np.random.default_rng(seed)
        prev, ok, _ = step(lab, net, a, initial, z, pix[:, -1], initial, noise, 0.0)
        _, next_ok, _ = step(lab, net, a, initial, z, pix[:, -1], prev, noise, 0.0)
        one.append(ok)
        two.append(ok & next_ok)
    tilt = np.sin(z[:, 5])
    y = np.column_stack(
        [
            *one,
            *two,
            z[:, 1] / 12.0,
            (z[:, 0] - 14.0) / 5.0,
            tilt * np.cos(z[:, 6]) * 10.0,
            tilt * np.sin(z[:, 6]) * 10.0,
        ]
    )
    return pix, q, y


def train(opt):
    src = WORK / (opt.out.stem + "_obs.npz")
    meta = {
        "sha_" + name: checksum(path)
        for name, path in zip(OPTIONS, FROZEN, strict=True)
    }
    rng = np.random.default_rng(opt.seed)
    if opt.reuse:
        data = dict(np.load(src))
        for k, v in meta.items():
            assert str(data[k]) == v
        p, q, y = (data[k] for k in ("p", "q", "y"))
    else:
        lab = PalmBatch(opt.jobs)
        policies = [dict(np.load(f)) for f in FROZEN]
        bank = []
        t0 = time.monotonic()
        try:
            for k in range(opt.batches):
                bank.append(sample(lab, policies, rng, opt.n))
                if k % 6 == 0:
                    print(
                        k,
                        round(time.monotonic() - t0),
                        bank[-1][2][:, :4].mean(0).round(3),
                        flush=True,
                    )
        finally:
            lab.close()
        p, q, y = (np.concatenate(a) for a in zip(*bank, strict=True))
        np.savez(src, p=p, q=q, y=y, **meta)
    torch.manual_seed(opt.seed)
    x = vector(p, q)
    n = int(0.87 * len(p))
    mu = np.nanmean(x[:n], 0)
    scale = np.maximum(np.nanstd(x[:n], 0), 0.0006)
    h = torch.FloatTensor(np.nan_to_num(np.clip((x - mu) / scale, -5, 5)))
    target = torch.FloatTensor(y)
    pack = {**meta, "ensemble": opt.ensemble, "mean": mu, "scale": scale}

    def loss(model, k):
        pred = model(h[k])
        labels = target[k]
        a = nn.functional.binary_cross_entropy_with_logits(pred[:, :4], labels[:, :4])
        b = nn.functional.smooth_l1_loss(pred[:, 4:], labels[:, 4:], beta=0.25)
        return a + 0.38 * b

    for rep in range(opt.ensemble):
        model = nn.Sequential(
            nn.Linear(h.shape[1], 96),
            nn.Tanh(),
            nn.Linear(96, 48),
            nn.Tanh(),
            nn.Linear(48, 8),
        )
        adam = torch.optim.AdamW(model.parameters(), lr=0.0026)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            adam, opt.epochs, eta_min=0.00014
        )
        best = np.inf
        name = f"choice{rep}"
        for i in range(opt.epochs):
            for k in torch.randperm(n).split(256):
                err = loss(model, k)
                adam.zero_grad()
                err.backward()
                adam.step()
            sched.step()
            with torch.no_grad():
                err = loss(model, slice(n, None)).item()
                if err < best:
                    best = err
                    for j, layer in enumerate(model[::2]):
                        pack[f"{name}_w{j}"] = layer.weight.detach().numpy().T.copy()
                        pack[f"{name}_b{j}"] = layer.bias.detach().numpy().copy()
                    pack[name + "_layers"] = 3
                    pack[name + "_epoch"] = i
        print(name, pack[name + "_epoch"], round(best, 4), flush=True)
    np.savez_compressed(opt.out, **pack)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--n", type=int, default=144)
    p.add_argument("--batches", type=int, default=132)
    p.add_argument("--epochs", type=int, default=45)
    p.add_argument("--ensemble", type=int, default=3)
    p.add_argument("--seed", type=int, default=82257409)
    p.add_argument("--out", type=Path, default=TARGET)
    p.add_argument("--reuse", action="store_true")
    train(p.parse_args())
