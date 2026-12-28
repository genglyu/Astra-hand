"""Train a tiny forward observer on wrist dynamics, then freeze before testing.

There is no teacher forcing. The recurrence has no true past pose, projected
privileged state, true property, physical force or labels in its input.
"""

import argparse
import warnings
from pathlib import Path
from time import monotonic

import numpy as np
import torch
import torch.nn.functional as F
from hand import ROOT
from pen_lab import WORK
from pulse_bank import select
from torch import nn
from turn_sense import (
    REVISE,
    SCALES,
    STEP,
    STEPS,
    decision,
    decode,
    feature,
    recurrence,
    summarize,
)


def position(data):
    # Include the weakest radius inside each 20 ms window.
    return np.concatenate(
        (data["pose"], data["low"][..., None], data["turns"][..., None]), axis=2
    )


def template(train):
    safe = train["success"][:, -1]
    if safe.sum() < 8:
        raise ValueError("Too few successful sequences")
    t = np.arange(STEPS) * STEP
    phase = 2.0 * np.pi * (t - 240.0) / 480.0
    timing = np.column_stack(
        [
            np.sin(phase),
            np.cos(phase),
            t < 240,
            t < 720,
            t >= 2640,
            t % 40 == 0,
            t / 1680.0 - 1.0,
            np.clip((t - 2640) / 720.0, 0.0, 1.0),
        ]
    )
    q = train["q"][safe]
    local = np.concatenate(
        [q, np.diff(q, axis=1, prepend=q[:, :1]), train["u"][safe] - q], axis=-1
    )
    nominal = np.median(local, axis=0)
    scale = np.maximum(
        np.quantile(np.abs(local - nominal), 0.75, axis=(0, 1)),
        np.tile([0.024, 0.008, 0.04, 0.015, 0.036, 0.036, 0.008, 0.04, 0.016], 3),
    )
    mask = train["px"][safe]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered")
        pixel = np.nanmedian(mask, axis=0)
    for j in range(4):
        good = np.isfinite(pixel[:, j])
        pixel[:, j] = np.interp(
            np.arange(len(pixel)), np.flatnonzero(good), pixel[good, j]
        )
    return {
        "baseline": np.median(position(train)[safe], axis=0),
        "base_q": nominal,
        "scale_q": scale,
        "base_px": np.repeat(pixel, 2, axis=0),
        "scale_px": np.array([23.0, 19.0, 23.0, 19.0]),
        "timing": timing,
        "floor": 0.65,
        "accept": 0.85,
        "require_frames": 8,
    }


def signals(model, data, mask=False):
    q = data["q"]
    px = np.full((len(q), STEPS, 4), np.nan, dtype="f")
    if not mask:
        px[:, ::2] = data["px"]
    d = data["d"][:, (np.arange(STEPS) >= REVISE).astype(int)]
    return feature(
        model,
        np.arange(STEPS),
        q,
        np.concatenate([q[:, :1], q[:, :-1]], axis=1),
        data["u"],
        px,
        d,
        data["repeat"][:, None],
    )


def tensors(model, data):
    x = signals(model, data)
    pos = position(data)
    regression = np.clip((pos - model["baseline"]) / SCALES, -4.0, 4.0)
    binary = np.stack(
        [
            data["support"] > 0.90,
            data["low"] > 0.08,
            data["success"],
            data["depth"] > 1.0,
        ],
        axis=2,
    )
    return tuple(
        torch.as_tensor(a, dtype=torch.float32)
        for a in [x, regression, binary, data["near"]]
    )


def loss(out, y, b, near):
    # Do not pretend a precise pose when the object has already left the hand.
    reg = F.smooth_l1_loss(out[:, :, :8], y, beta=0.35, reduction="none")
    metric = reg[:, :, :6].mean(2) + 0.32 * reg[:, :, 6] + 0.15 * reg[:, :, 7]
    score = (metric * near).sum() / (near.sum() + 1)
    flag = F.binary_cross_entropy_with_logits(out[:, :, 8:], b, reduction="none")
    return (
        score
        + 0.45 * flag.mean()
        + 0.32 * flag[:, :, 2].mean()
        + 0.30 * flag[:, -1, 2].mean()
        + 0.18 * flag[:, :, 3].mean()
    )


class Observer(nn.Module):
    def __init__(self, n, h):
        super().__init__()
        self.cell = nn.GRU(n, h, batch_first=True)
        self.head = nn.Linear(h, 12)

    def forward(self, x):
        return self.head(self.cell(x)[0])

    def export(self, model):
        c = self.cell
        arrays = {
            "wi": c.weight_ih_l0.T,
            "wh": c.weight_hh_l0.T,
            "bi": c.bias_ih_l0,
            "bh": c.bias_hh_l0,
            "wo": self.head.weight.T,
            "bo": self.head.bias,
        }
        return dict(
            model, **{k: v.detach().cpu().numpy().copy() for k, v in arrays.items()}
        )


def replay(model, x):
    h = np.zeros((len(x), model["wh"].shape[0]), dtype="f")
    raw = []
    for i in range(STEPS):
        h, y = recurrence(model, h, x[:, i])
        raw.append(y)
    return np.stack(raw, axis=1)


def setting(model, data, raw):
    y = decode(model, np.arange(STEPS), raw)
    values = summarize(y, np.isfinite(data["px"]).all(-1))
    true = data["success"][:, -1]
    # Validation-only selection. Calibrate acceptance separately from retention.
    best = -np.inf
    for floor in (0.15, 0.35, 0.55, 0.70, 0.85, 0.92, 0.96):
        for accept in (0.45, 0.6, 0.75, 0.85, 0.9, 0.95, 0.98, 0.99):
            if accept < floor:
                continue
            trial = dict(model, floor=floor, accept=accept)
            approved = decision(trial, values)
            tp = int(np.sum(approved & true))
            fp = int(np.sum(approved & ~true))
            # Favor unambiguous affirmative decisions. Abstaining has a cost:
            # in operation it means another measured physical attempt.
            quality = tp - 18.0 * fp
            if quality > best:
                best = quality
                chosen = (floor, accept, tp, fp)
    return chosen


def main(o):
    rng = np.random.default_rng(o.seed)
    torch.manual_seed(o.seed)
    torch.set_num_threads(o.threads)
    with np.load(o.data) as z:
        pool = dict(z)
    train = select(pool, ~pool["validation"])
    val = select(pool, pool["validation"])
    assert not (set(train["scene"]) & set(val["scene"]))
    model = template(train)
    batch = tensors(model, train)
    check = tensors(model, val)
    net = Observer(batch[0].shape[2], o.size)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=0.0004)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, o.epochs, eta_min=0.00031
    )
    print(
        "counts",
        len(train["q"]),
        len(val["q"]),
        sum(p.numel() for p in net.parameters()),
        flush=True,
    )
    best = np.inf
    start = monotonic()
    for epoch in range(1, o.epochs + 1):
        items = []
        order = rng.permutation(len(train["q"]))
        for i in range(0, len(order), o.n):
            selection = order[i : i + o.n]
            x, y, b, m = [r[selection] for r in batch]
            # Hide single frames, contiguous intervals and whole sequences.
            n = len(selection)
            disappear = rng.random((n, STEPS)) < rng.uniform(0.0, 0.48, (n, 1))
            time = np.arange(STEPS) - rng.integers(-35, STEPS, (n, 1))
            disappear |= (time >= 0) & (time < rng.integers(1, 30, (n, 1)))
            disappear |= rng.random((n, 1)) < 0.05
            x[:, :, 27:32].masked_fill_(torch.from_numpy(disappear[..., None]), 0.0)
            v = loss(net(x), y, b, m)
            optimizer.zero_grad()
            v.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.2)
            optimizer.step()
            items.append(v.item())
        scheduler.step()
        if epoch == 1 or epoch % 4 == 0 or epoch == o.epochs:
            with torch.no_grad():
                output = net(check[0])
                v = loss(output, *check[1:]).item()
                result = net.export(model)
                if v < best:
                    best = v
                    result["epoch"] = epoch
                    np.savez_compressed(o.out, **result)
                print(
                    epoch,
                    round(monotonic() - start, 1),
                    round(np.mean(items), 4),
                    round(v, 4),
                    setting(result, val, output.numpy()),
                    flush=True,
                )
    saved = dict(np.load(o.out))
    ref = net.export(model)
    np.testing.assert_allclose(
        replay(ref, check[0][:8].numpy()), output[:8].numpy(), rtol=1e-4, atol=2e-5
    )
    out = replay(saved, check[0].numpy())
    floor, accept, tp, fp = setting(saved, val, out)
    saved.update(
        floor=floor, accept=accept, calibration=np.array([tp, fp, len(val["scene"])])
    )
    np.savez_compressed(o.out, **saved)
    print("chosen", int(saved["epoch"]), floor, accept, tp, fp, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=7191325)
    p.add_argument("--data", type=Path, default=WORK / "turn_bank.npz")
    p.add_argument("--out", type=Path, default=ROOT / "models/turn_sense.npz")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--size", type=int, default=56)
    p.add_argument("--n", type=int, default=112)
    main(p.parse_args())
