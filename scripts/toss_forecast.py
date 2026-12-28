"""Predict the remaining arc and first impact region from 25 Hz RGB and joint encoders."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from hand import ROOT
from pen_lab import WORK
from pen_protocol import checksum, dump
from pen_rl import random_pens
from torch import nn
from toss_lab import PalmBatch, grasp, project
from toss_policy import GATE, OBS, PRE, READY, policy
from toss_predict import TIMES, predict, vector
from toss_series import OUT, WEIGHTS

MODEL = ROOT / "models/pen_forecast.npz"


def sample(lab, net, rng, n):
    amp = rng.uniform(0.8, 1.17)
    z = random_pens(rng, n, amp)
    ids = lab.prepare(z)
    x = grasp(rng, n, amp)
    lag = int(rng.choice([0, 0, 0, 0, 1, 2, 3]))
    bias = rng.normal(0, 0.00025, (n, 22))
    tint = rng.normal(0.0, 0.13, (n, 1, 1, 2))

    def capture(q):
        p = project(q) + tint
        p += rng.normal(0.0, 0.165, p.shape)
        p[rng.random(p.shape[:-2]) < 0.017] = np.nan
        return p

    def enc(q):
        return q + bias + rng.normal(0.0, 0.00045, q.shape)

    s, _ = lab.rollout(ids, x, np.tile(READY, (PRE // 2, 1)))
    p = capture(s[:, [-21], 1:30])
    e0 = enc(s[:, -1, 1:23])
    u0 = policy(net, p, e0, "lift")
    lift = np.concatenate([np.tile(READY, (n, lag, 1)), u0], axis=1)
    s, _ = lab.rollout(ids, s[:, -1].copy(), lift[:, : GATE // 2])
    p = np.concatenate([p, capture(s[:, OBS[1:] - 1, 1:30])], axis=1)
    e1 = enc(s[:, -1, 1:23])
    u1 = policy(net, p, e1, "receive")
    catch = np.concatenate([lift[:, GATE // 2 :], u1], axis=1)
    s, _ = lab.rollout(ids, s[:, -1].copy(), catch[:, : (TIMES[-1] - GATE) // 2])
    return p, np.stack([e0, e1], 1), project(s[:, TIMES - GATE - 1, 1:30])


def train(opt):
    rng = np.random.default_rng(opt.seed)
    torch.manual_seed(opt.seed)
    file = WORK / "forecast_obs.npz"
    if opt.reuse:
        with np.load(file) as f:
            p, e, y = f["p"], f["e"], f["y"]
    else:
        lab = PalmBatch(opt.jobs)
        net = dict(np.load(WEIGHTS))
        tic = time.monotonic()
        bank = []
        try:
            for i in range(opt.batches):
                bank.append(sample(lab, net, rng, 144))
                if i % 20 == 0:
                    print("data", i, int(time.monotonic() - tic), flush=True)
        finally:
            lab.close()
        p, e, y = (np.concatenate(v) for v in zip(*bank, strict=True))
        np.savez(file, p=p, e=e, y=y)
    y = y.reshape(len(y), -1)
    n = int(0.9 * len(p))
    mu = y[:n].mean(0)
    std = np.maximum(y[:n].std(0), 0.7)
    label = torch.FloatTensor((y - mu) / std)
    model = {"center": mu, "std": std, "start_image": np.nanmean(p[:n, 0], 0)}
    for use, name in [(False, "rgb"), (True, "joints")]:
        x = vector(p, e, use)
        center = np.nanmean(x[:n], 0)
        scale = np.maximum(np.nanstd(x[:n], 0), 0.00065)
        model[name + "_mean"] = center
        model[name + "_scale"] = scale
        h = torch.FloatTensor(np.clip(np.nan_to_num((x - center) / scale), -5.0, 5.0))
        predictor = nn.Sequential(
            nn.Linear(x.shape[1], 80),
            nn.Tanh(),
            nn.Linear(80, 48),
            nn.Tanh(),
            nn.Linear(48, 12),
        )
        adam = torch.optim.AdamW(predictor.parameters(), lr=0.003)
        decay = torch.optim.lr_scheduler.CosineAnnealingLR(
            adam, opt.epochs, eta_min=0.00014
        )
        best = np.inf
        for j in range(opt.epochs):
            for k in torch.randperm(n).split(256):
                delta = predictor(h[k]) - label[k]
                loss = (torch.sqrt(delta**2 + 0.001) + 0.04 * delta.square()).mean()
                adam.zero_grad()
                loss.backward()
                adam.step()
            decay.step()
            with torch.no_grad():
                err = abs((predictor(h[n:]) - label[n:]).numpy() * std).mean()
            if err < best:
                best = err
                for i, layer in enumerate(predictor[::2]):
                    model[f"{name}_w{i}"] = layer.weight.detach().numpy().T.copy()
                    model[f"{name}_b{i}"] = layer.bias.detach().numpy().copy()
                model[name + "_epoch"] = j
                model[name + "_layers"] = 3
        print("dev", name, best, flush=True)
    np.savez_compressed(MODEL, **model)


def metrics(forecast, target):
    d = np.linalg.norm(forecast - target, axis=-1).mean(-1)
    return {
        "mean": np.mean(d, 0).tolist(),
        "median": np.median(d, 0).tolist(),
        "p90": np.percentile(d, 90, axis=0).tolist(),
        "under_3px": (d < 3.0).sum(0).tolist(),
    }


def evaluate(folder):
    model = dict(np.load(MODEL))
    out = {
        "model": checksum(MODEL),
        "times_ms": TIMES.tolist(),
        "last_frame_ms": 60,
        "issued_ms": 80,
        "units": "Euclidean distance to projected +/-60 mm bands, averaged across endpoints, in pixels.",
        "scope": "All first throws, including misses. Forecast never drives either policy.",
    }
    for mode in ("adaptive", "delay6"):
        with np.load(folder / mode / "records.npz") as f:
            p = f["pixels"][:, 0]
            enc = f["encoders"][:, 0]
            target = f["targets"][:, 0]
        mean = np.broadcast_to(model["center"].reshape(3, 2, 2), target.shape)
        valid = np.isfinite(p).all((1, 2, 3))
        last = np.broadcast_to(p[:, 2:3], target.shape)
        speed = (p[:, 2:3] - p[:, 1:2]) / 40.0
        const = last + (TIMES[None, :, None, None] - 60) * speed
        shift = p[:, :1] - model["start_image"]
        est = {
            "last_pixel": last,
            "velocity": const,
            "mean": mean,
            "mean_plus_start": mean + shift,
            "rgb": predict(model, p, enc, False),
            "rgb_enc": predict(model, p, enc, True),
        }
        out[mode] = {"n": len(p), "all_clear": int(valid.sum())}
        for k, v in est.items():
            use = np.where(np.isfinite(v), v, mean)
            out[mode][k] = metrics(use, target)
        print(mode, {k: np.round(out[mode][k]["median"], 2) for k in est})
    dump(folder / "forecast.json", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=801561)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=90)
    ap.add_argument("--batches", type=int, default=168)
    ap.add_argument("--evaluate", action="store_true")
    ap.add_argument("--reuse", action="store_true")
    ap.add_argument("--folder", type=Path, default=OUT)
    args = ap.parse_args()
    if not args.evaluate:
        train(args)
    evaluate(args.folder)
