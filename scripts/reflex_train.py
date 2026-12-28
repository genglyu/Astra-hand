"""Distil the binary contact reflex and forecast a stable lift from noisy encoders."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from hand_reflex import HISTORY, encode
from pick_learn import DATA, MODEL
from pick_shape import load
from torch import nn


def inputs(file):
    with np.load(file) as raw:
        np.testing.assert_array_equal(raw["h"], HISTORY)
        angles, efforts = raw["config"][:, [0, 8]].T
        truth = raw["report"][:, 0]
        samples = raw["observed"]
        touch = raw["sw"][:, :, 0, :]
        t = raw["t"]
    n, m = samples.shape[:2]
    grips = load()
    motion = np.stack([grips[a].close for a in angles])
    features = encode(
        np.broadcast_to(t, (n, m)),
        np.broadcast_to(angles[:, None], (n, m)),
        np.broadcast_to(efforts[:, None], (n, m)),
        motion[:, None, :],
        samples,
        touch,
    ).astype(np.float32)
    target = np.concatenate(
        (np.broadcast_to(truth[:, None, None], (n, m, 1)), touch), axis=-1
    )
    return features, target, t


def quality(p, y, t):
    info = []
    for time_ms in (405, 435, 500, 550, 700):
        j = int(np.argmin(abs(t - time_ms)))
        prob = p[:, j, 0]
        true = y[:, j, 0].bool()
        decision = prob > 0.8
        info.append(
            (
                int(t[j]),
                round((true == (prob > 0.5)).float().mean().item(), 4),
                int(decision.sum()),
                int((decision & ~true).sum()),
                int((true & ~decision).sum()),
            )
        )
    return info


def export(target, net, mean, inv, epoch):
    out = {"epoch": epoch, "mean": mean.numpy(), "inv": inv.numpy()}
    for i in range(3):
        layer = net[2 * i]
        out["weight" + str(i)] = layer.weight.detach().numpy().T.copy()
        out["bias" + str(i)] = layer.bias.detach().numpy().copy()
    np.savez_compressed(target, **out)


def train(opt):
    torch.manual_seed(opt.seed)
    torch.set_num_threads(2)
    feat, labels, stamps = inputs(opt.file)
    n, _m, dim = feat.shape
    assert n > 512
    x = torch.from_numpy(feat)
    y = torch.from_numpy(labels)
    split = int(n * 0.86)
    a = x[:split].reshape(-1, dim)
    b = y[:split].reshape(-1, 4)
    mean = a.mean(0)
    mean[-3:] = 0.0
    inv = 1 / a.std(0).clamp(min=0.0008)
    inv[-3:] = 1.0
    a = ((a - mean) * inv).clip(-6.0, 6.0)
    test = ((x[split:] - mean) * inv).clip(-6.0, 6.0)
    no_touch = test.clone()
    no_touch[:, :, -3:] = -1
    truth = y[split:]
    net = nn.Sequential(
        nn.Linear(dim, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 4)
    )
    adam = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.0002)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(adam, opt.epochs, eta_min=0.0001)
    objective = nn.BCEWithLogitsLoss(reduction="none")
    tilt = torch.tensor([3.0, 0.55, 0.55, 0.55])
    tic = time.monotonic()
    best = np.inf
    for i in range(opt.epochs):
        net.train()
        for idx in torch.randperm(len(a)).split(2048):
            obs = a[idx]
            mask = torch.rand(len(idx), 1) < 0.6
            sw = obs[:, -3:]
            bad = torch.rand_like(sw) < 0.014
            obs[:, -3:] = torch.where(mask, -1.0, torch.where(bad, 1.0 - sw, sw))
            loss = (objective(net(obs), b[idx]) * tilt).mean()
            adam.zero_grad(set_to_none=True)
            loss.backward()
            adam.step()
        lr.step()
        if i % 4 == 0 or i == opt.epochs - 1:
            net.eval()
            with torch.no_grad():
                preds = net(no_touch), net(test)
                score = sum(
                    (objective(p, truth) * tilt)[:, stamps >= 400].mean().item()
                    for p in preds
                )
                print(
                    i,
                    round(time.monotonic() - tic, 1),
                    round(score, 5),
                    quality(preds[0].sigmoid(), truth, stamps),
                    quality(preds[1].sigmoid(), truth, stamps),
                    flush=True,
                )
                if score < best:
                    best = score
                    export(opt.save, net, mean, inv, i)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=70518111)
    ap.add_argument("--epochs", type=int, default=52)
    ap.add_argument("--file", type=Path, default=DATA)
    ap.add_argument("--save", type=Path, default=MODEL)
    train(ap.parse_args())
