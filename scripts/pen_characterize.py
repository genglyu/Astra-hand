"""Learn physical descriptors of unseen pens under inertia and actuator variation."""

import argparse
import time
from copy import copy

import numpy as np
import torch
from pen_balance import EXPOSURES, READS, SPAN, estimate, response
from pen_lab import U0, WORK, Batch, configure, grasp, inertias
from pen_policy import SAMPLE, first_obs, held_obs, motion, run_net
from pen_response import CENTER, FRAMES, SAMPLES, SCALE, infer, vector
from pen_rl import camera, random_pens
from pen_short import BAL, EDGE
from torch import nn
from toss_robust import deliver


def randomize(rng, n):
    # Axis-aligned single insert, or two separate inserts with identical external markings.
    z = random_pens(rng, n)
    wide = rng.random(n) < 0.56
    g = rng.uniform(8.0, 22.0, n)
    c = rng.uniform(-17.95, 17.95, n)
    mu = rng.uniform(0.35, 1.05, n)
    frac = rng.uniform(0.326, 0.635, n)
    z[wide] = np.column_stack([g, c, mu, frac])[wide]
    split = wide & (rng.random(n) < 0.54)
    ends = np.where(split, rng.uniform(45.0, 56.0, n), 0.0)
    z[split, 3] = np.maximum(z[split, 3], np.abs(c[split]) / ends[split] + 0.01)
    mix = rng.random(n) < 0.49
    lag = rng.integers(0, 4, n) * mix
    drive = np.where(mix[:, None], rng.uniform(0.94, 1.06, (n, 22)), 1.0)
    tau = np.where(mix, rng.uniform(0.00275, 0.004, n), 0.003)
    angle = np.deg2rad(rng.uniform(-4, 4, n)) * mix
    az = rng.uniform(-np.pi, np.pi, n)
    error = rng.uniform(-1.5, 1.5, (n, 2)) * mix[:, None]
    return np.column_stack([z, ends, lag, tau, angle, az, error, drive])


def prepare(lab, z):
    while len(lab.models) < len(z):
        lab.models.append(copy(lab.base))
    for m, w in zip(lab.models, z):
        a, b = w[7:9]
        m.opt.gravity[:] = (
            9.81 * np.r_[np.sin(a) * np.cos(b), np.sin(a) * np.sin(b), -np.cos(a)]
        )
        m.geom("barrel").solref[0] = w[6]
        m.actuator_gainprm[:, 0] = lab.base.actuator_gainprm[:, 0] * w[11:]
        m.actuator_biasprm[:, 1] = lab.base.actuator_biasprm[:, 1] * w[11:]
        configure(m, *w[:4], w[4] or None, d=lab.const)
    return np.arange(len(z))


def properties(z):
    z = np.asarray(z)
    f = z[:, 3]
    c = z[:, 1]
    e = np.where(z[:, 4] > 0, z[:, 4], c / f)
    r2 = 1e6 * (np.column_stack([1 - f, f]) @ inertias()[:, 0]) + f * e * e - c * c
    return np.column_stack([z[:, :3], np.sqrt(r2)])


def observe(lab, net, probe, rng, n):
    z = randomize(rng, n)
    x = grasp(rng, n, rng.uniform(0.76, 1.39))
    idx = prepare(lab, z)
    lag = z[:, 5].astype(int)
    offset = rng.normal(0, 0.00025, (n, 1, 22))

    def enc(q):
        return q[:, :, :22] + offset + rng.normal(0, 0.00045, (*q.shape[:2], 22))

    def see(q, drop=0.045):
        return (
            camera(q, rng, sigma=0.147, drop=drop)
            + z[:, None, None, 9:11]
            + rng.normal(0, 0.105, (n, 1, 1, 2))
        )

    s, _ = lab.rollout(idx, x, np.tile(U0, (SPAN // 2, 1)))
    before = np.concatenate([x[:, None, 1:30], s[:, :, 1:30]], 1)
    p0 = see(before[:, np.maximum(EXPOSURES, 0)], 0.018)
    e0 = enc(before[:, READS])
    mem = estimate(probe, p0, e0)
    initial, h = held_obs(net, p0[:, -1], e0[:, -1], mem)
    c = run_net(net, "grip", h)
    amp = rng.uniform(0, 0.045)
    u0 = motion(net, "grip", c + rng.normal(0, amp, c.shape))
    last = np.tile(U0, (n, 4, 1))
    g, _ = lab.rollout(idx, s[:, -1].copy(), deliver(u0, last, lag))
    pp = see(g[:, FRAMES[(FRAMES > 0) & (FRAMES < 240)] - 1, 1:30])
    ee = enc(g[:, SAMPLES[(SAMPLES > 0) & (SAMPLES <= 240)] - 1, 1:23])
    h = first_obs(
        net, initial, mem, pp[:, np.searchsorted(FRAMES, SAMPLE) - 1], ee[:, -1]
    )
    c = run_net(net, "enter", h)
    u1 = motion(net, "enter", c + rng.normal(0, amp * 1.4, c.shape))
    s, _ = lab.rollout(idx, g[:, -1].copy(), deliver(u1, u0, lag))
    p = np.concatenate(
        [p0[:, [-1]], pp, see(s[:, FRAMES[FRAMES > 240] - 241, 1:30], 0.11)], 1
    )
    e = np.concatenate(
        [e0[:, [-1]], ee, enc(s[:, SAMPLES[SAMPLES > 240] - 241, 1:23])], 1
    )
    return response(p0, e0), vector(p, e, np.concatenate([u0, u1], 1)), properties(z), z


def fit(net, key, x, labels, epochs):
    n = int(len(x) * 0.88)
    mu = np.nanmean(x[:n], 0)
    scale = np.maximum(np.nanstd(x[:n], 0), 0.00065)
    X = torch.FloatTensor(np.clip(np.nan_to_num((x - mu) / scale), -5.0, 5.0))
    yt = (labels - CENTER) / SCALE
    if key == "refit":
        yt[:, 1] = (labels[:, 1] - x[:, -3]) / 2.4
    Y = torch.FloatTensor(yt)
    w = 80 if key == "observe" else 112
    model = nn.Sequential(
        nn.Linear(x.shape[1], w),
        nn.Tanh(),
        nn.Linear(w, 64),
        nn.Tanh(),
        nn.Linear(64, 36),
        nn.Tanh(),
        nn.Linear(36, 4),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.0024)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00012)
    net[key + "_mean"] = mu
    net[key + "_scale"] = scale
    net[key + "_layers"] = 4
    best = np.inf
    weights = torch.FloatTensor([1.0, 3.8 if key == "observe" else 1.45, 0.68, 1.0])
    for epoch in range(epochs):
        for i in torch.randperm(n).split(384):
            dx = model(X[i]) - Y[i]
            loss = (
                (torch.sqrt(0.0016 + dx.square()) + 0.09 * dx.square()) * weights
            ).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        scheduler.step()
        if epoch % 4 == 0 or epoch + 1 == epochs:
            with torch.no_grad():
                err = (model(X[n:]) - Y[n:]).abs().mean(0)
                score = (err * weights).mean().item()
            if score < best:
                best = score
                net[key + "_epoch"] = epoch
                for j, m in enumerate(model[::2]):
                    net[f"{key}_w{j}"] = m.weight.detach().numpy().T.copy()
                    net[f"{key}_b{j}"] = m.bias.detach().numpy().copy()
                if key == "refit":
                    net[key + "_w3"][:, 1] *= 0.2
                    net[key + "_b3"][1] *= 0.2
            if epoch % 20 == 0:
                print(
                    key,
                    epoch,
                    (
                        err.numpy()
                        * (SCALE if key == "observe" else [4.0, 2.4, 0.24, 5.0])
                    ).round(3),
                    flush=True,
                )
    preds = np.vstack(
        [infer(net, key, x[j : j + 2048]) for j in range(0, len(x), 2048)]
    )
    err = abs(preds[n:] - labels[n:])
    print(
        key,
        "selected",
        net[key + "_epoch"],
        "MAE",
        err.mean(0).round(3),
        "p90",
        np.percentile(err, 90, axis=0).round(3),
        "const",
        abs(labels[n:] - np.median(labels[:n], axis=0)).mean(0).round(3),
        flush=True,
    )
    return preds


def main(opt):
    rng = np.random.default_rng(opt.seed)
    torch.manual_seed(opt.seed)
    path = WORK / (opt.out + "_data.npz")
    if not opt.reuse:
        lab = Batch(opt.jobs)
        tic = time.monotonic()
        net = dict(np.load(EDGE))
        probe = dict(np.load(BAL))
        bank = []
        try:
            for j in range(opt.batches):
                bank.append(observe(lab, net, probe, rng, opt.n))
                if j % 15 == 0:
                    print(j, round(time.monotonic() - tic), flush=True)
        finally:
            lab.close()
        np.savez(
            path,
            **{
                k: np.concatenate(r)
                for k, r in zip(
                    ("p", "h", "y", "z"), zip(*bank, strict=True), strict=True
                )
            },
        )
    with np.load(path) as src:
        p, h, y = (src[k] for k in ("p", "h", "y"))
    out = {}
    pred = fit(out, "observe", p, y, opt.epochs)
    # Broaden the input prediction residuals during training only.
    noise = np.random.default_rng(opt.seed + 91)
    pred[: int(0.88 * len(p))] += noise.normal(size=(int(0.88 * len(p)), 4)) * [
        0.28,
        0.33,
        0.017,
        0.36,
    ]
    fit(out, "refit", np.column_stack([h, pred]), y, opt.epochs)
    np.savez_compressed(WORK / (opt.out + ".npz"), **out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--n", type=int, default=144)
    p.add_argument("--epochs", type=int, default=116)
    p.add_argument("--batches", type=int, default=360)
    p.add_argument("--seed", type=int, default=51730128)
    p.add_argument("--reuse", action="store_true")
    p.add_argument("--out", default="descriptor")
    main(p.parse_args())
