"""Learn early response estimators using noisy camera projections and encoder readings."""

import argparse
import time

import numpy as np
import torch
from pen_balance import EXPOSURES, READS, SPAN, estimate, response
from pen_lab import U0, WORK, grasp
from pen_rl import camera, random_pens
from pen_slots import training_setup
from torch import nn


def dataset(lab, n, rng):
    columns = []
    begin = time.monotonic()
    for start in range(0, n, 192):
        size = min(192, n - start)
        amp = rng.uniform(0.82, 1.15)
        z = random_pens(rng, size, amp)
        x = grasp(rng, size, amp)
        ids = lab.prepare(z)
        pre = 2 * rng.integers(31, 54, size)
        pre[rng.random(size) < 0.5] = 0
        # The early probe acts the same way regardless of the ballast or grip.
        u = np.tile(U0, ((106 + SPAN) // 2, 1))
        s, _ = lab.rollout(ids, x, u)
        allq = np.concatenate([x[:, None, 1:30], s[:, :, 1:30]], 1)
        idx = np.arange(size)[:, None]
        t = pre[:, None] + EXPOSURES
        px = camera(
            allq[idx, np.maximum(t, 0)],
            rng,
            sigma=0.143,
            drop=0.027,
            net={"upper": getattr(lab, "upper", False)},
        )
        px += rng.normal(0, 0.18, (size, 1, 1, 2))
        enc = allq[idx, pre[:, None] + READS, :22]
        enc += rng.normal(0, 0.00025, (size, 1, 22)) + rng.normal(0, 0.00045, enc.shape)
        columns.append((px, enc, z[:, 1], pre))
        if start % 6144 == 0:
            print("observations", start, round(time.monotonic() - begin, 1), flush=True)
    return tuple(np.concatenate(v) for v in zip(*columns, strict=True))


def fit(net, mode, datum, epochs):
    px, q, com, pre = datum
    x = response(px, q, mode)
    n = int(0.9 * len(x))
    mu = np.nanmean(x[:n], 0)
    sig = np.maximum(np.nanstd(x[:n], 0), 0.00052)
    net[mode + "_center"] = mu
    net[mode + "_scale"] = sig
    obs = torch.FloatTensor(np.clip(np.nan_to_num((x - mu) / sig), -5.0, 5.0))
    label = torch.FloatTensor(com)
    reg = nn.Sequential(
        nn.Linear(x.shape[1], 72),
        nn.Tanh(),
        nn.Linear(72, 40),
        nn.Tanh(),
        nn.Linear(40, 1),
    )
    opt = torch.optim.AdamW(reg.parameters(), lr=0.003, weight_decay=0.004)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00009)
    best = np.inf
    for i in range(epochs):
        for ind in torch.randperm(n).split(384):
            err = 12 * reg(obs[ind]).ravel() - label[ind]
            loss = (torch.sqrt(1 + err.square()) + 0.015 * err.square()).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        if i % 4 == 0 or i == epochs - 1:
            with torch.no_grad():
                y = (12 * reg(obs[n:]).ravel()).numpy()
            error = np.abs(y - com[n:])
            if error.mean() < best:
                best = error.mean()
                net[mode + "_layers"] = 3
                for j, layer in enumerate(reg[::2]):
                    net[f"{mode}_w{j}"] = layer.weight.detach().numpy().T.copy()
                    net[f"{mode}_b{j}"] = layer.bias.detach().numpy().copy()
                net[mode + "_epoch"] = i
    y = estimate(net, px[n:], q[n:], mode)
    for mask in [pre[n:] == 0, pre[n:] != 0]:
        err = np.abs(y[mask] - com[n:][mask])
        print(
            mode,
            net[mode + "_epoch"],
            "MAE p90",
            np.round([err.mean(), np.percentile(err, 90)], 3),
            "sign",
            np.mean(com[n:][mask] * y[mask] > 0),
            flush=True,
        )


def train(opt):
    rng = np.random.default_rng(opt.seed)
    torch.manual_seed(opt.seed)
    file = WORK / (opt.out + "_observations.npz")
    if opt.reuse:
        with np.load(file) as f:
            data = tuple(f[k] for k in ("pixels", "q", "com", "pre"))
    else:
        lab = training_setup(opt)
        try:
            data = dataset(lab, opt.n, rng)
        finally:
            lab.close()
        np.savez(file, pixels=data[0], q=data[1], com=data[2], pre=data[3])
    net = {"probe": U0}
    for mode in ["both", "pixels", "encoders"]:
        fit(net, mode, data, opt.epochs)
        np.savez_compressed(WORK / (opt.out + ".npz"), **net)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=49152)
    ap.add_argument("--jobs", type=int, default=7)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--seed", type=int, default=1836558)
    ap.add_argument("--out", default="early")
    ap.add_argument("--upper", action="store_true")
    ap.add_argument("--reuse", action="store_true")
    train(ap.parse_args())
