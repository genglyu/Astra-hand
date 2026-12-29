"""Simulate observation faults and fit two action risks plus an IP error flag."""

import argparse
import csv
from pathlib import Path

import numpy as np
from thumb_reliable import inputs, predict, windows
from thumb_reliable_data import ARCHIVE

TRAIN = ("clean", "bias", "ramp", "both", "walk", "jump")
FAULTS = (*TRAIN, "plus100", "curve", "fastwalk", "extreme")


def errors(mode, seed, rep=0):
    """Additive error in urad, applied before 100 urad quantization. Matched noise."""
    rng = np.random.default_rng([93517, seed, rep])
    noise = rng.normal(0, 50, (350, 5))
    offset = rng.uniform(-200, 200, 5)
    drift = np.arange(1, 351)[:, None] / 350 * rng.uniform(-200, 200, 5)
    if mode == "clean":
        return noise
    if mode == "plus100":
        return noise + 100
    if mode == "bias":
        return noise + offset
    if mode == "ramp":
        return noise + drift
    if mode == "both":
        return noise + offset + drift
    if mode == "walk":
        return noise + offset + np.cumsum(rng.normal(0, 5, (350, 5)), axis=0)
    if mode == "jump":
        noise[rng.integers(250, 321) :, 4] += rng.choice([-200, 200])
        return noise
    if mode == "extreme":
        return noise + 4 * (offset + drift)
    if mode == "curve":
        return noise + offset + drift * np.arange(1, 351)[:, None] / 350
    if mode == "fastwalk":
        return noise + offset + np.cumsum(rng.normal(0, 10, (350, 5)), axis=0)
    raise ValueError(mode)


def observed(q, seeds, mode, rep=0):
    enc = np.stack(
        [
            np.rint((v * 1e6 + errors(mode, s, rep)) / 100) * 100
            for v, s in zip(q, seeds, strict=True)
        ]
    )
    w = windows(enc)
    error = w[:, 7, 4] - q[:, -40:, 4].mean(axis=1) * 1e6
    return w, error


def load_dev(folder):
    q = np.load(folder / "dev.npy")
    with ARCHIVE.open() as f:
        labels = list(csv.DictReader(f))
    seeds, a, b, c = np.array(
        [[int(r[k]) for k in ("seed", "pass1", "pass3", "passC")] for r in labels]
    ).T
    return q, seeds, a, b, c


def fit(folder):
    from sklearn.neural_network import MLPClassifier

    q, seeds, a, b, c = load_dev(folder)
    n = 1920
    ref = np.median(windows(q[:n] * 1e6), axis=0)
    xx = []
    yy = []
    for rep in range(8):
        for mode in TRAIN:
            w, error = observed(q[:n], seeds[:n], mode, rep)
            xx.append(inputs(w, ref))
            yy.append(np.column_stack((c[:n] > a[:n], c[:n] > b[:n], abs(error) > 50)))
    net = MLPClassifier(
        hidden_layer_sizes=(32, 16),
        max_iter=180,
        batch_size=256,
        learning_rate_init=0.003,
        alpha=0.02,
        random_state=473,
        tol=0.001,
    )
    net.fit(np.vstack(xx), np.vstack(yy))
    print("epochs", net.n_iter_, "loss", net.loss_, flush=True)
    weights = {"reference": ref}
    for i, (w, bias) in enumerate(zip(net.coefs_, net.intercepts_, strict=True)):
        weights[f"w{i}"] = w
        weights[f"b{i}"] = bias
    samples = np.stack([observed(q[n:], seeds[n:], mode)[0] for mode in TRAIN])
    flat = samples.reshape(-1, 8, 5)
    p = predict(flat, weights)
    np.testing.assert_allclose(p, net.predict_proba(inputs(flat, ref)), atol=1e-5)
    weights["threshold"] = tune(p.reshape(len(TRAIN), -1, 3), a[n:], b[n:], c[n:])
    return weights


def tune(p, a, b, c):
    best = None
    direct = np.where(p[:, :, 0] <= p[:, :, 1], a, b)
    low = p[:, :, :2].min(axis=-1)
    grid = (0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2)
    for normal in (*grid, 0.25, 0.3):
        for suspect in grid:
            if suspect > normal:
                continue
            see = low > np.where(p[:, :, 2] >= 0.5, suspect, normal)
            y = np.where(see, c, direct)
            loss = (y < c).sum(axis=1)
            net = (y - c).sum(axis=1)
            score = (
                int(np.minimum(0, net).sum()),
                -int(np.maximum(0, loss - 5).sum()),
                -int(see.sum()),
                int(net.sum()),
            )
            if best is None or score > best[0]:
                best = (score, normal, suspect, net, loss, see.sum(axis=1))
    print("validation", best)
    return np.array(best[1:3])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    np.savez(args.model, **fit(args.folder))
