"""Distill a bank of candidate motion and stopping costs into a small RGB policy."""

import argparse
from pathlib import Path

import numpy as np
from spin import PERIOD, SETTLE, cycle, placement
from spin_bank import project, state
from spin_camera import output, vector


def fit(net, db, folder, key, seed):
    from sklearn.neural_network import MLPRegressor

    rng = np.random.default_rng(seed)
    with np.load(folder / (key + ".npz")) as lab:
        labels = lab["labels"]
        bank = lab["bank"]
        ids = lab["ids"]
    raw = project(db["q"][ids])
    clean = state(db["x"][ids])
    if "median" not in net:
        net["median"] = np.median(raw, axis=0)
        net["spread"] = (
            np.percentile(abs(raw - net["median"]), 99.5, axis=0) * 1.45 + 3.0
        )
    default = int(np.argmin(np.mean(np.log(0.18 + labels[:, :, 0]), 0)))
    net[key] = bank[:, ::2].copy()
    net[key + "fallback"] = default
    rep = 6
    pts = (
        raw[:, None]
        + rng.normal(size=(len(ids), rep, 3, 1, 2)) * 0.20
        + rng.normal(size=(len(ids), rep, 3, 2, 2)) * 0.21
    )
    valid = rng.uniform(size=pts.shape[:3]) > 0.13
    valid[:, 0] = True
    entries = vector(pts, valid, net["median"]).reshape(len(ids) * rep, -1)
    scale = 1.0 / np.maximum(0.13, entries.std(0))
    mean = entries.mean(0)
    x = np.clip((entries - mean) * scale, -5.0, 5.0).astype(np.float32)
    y = -np.log(0.12 + labels[:, :, 0])
    center = clean.mean(0)
    std = np.maximum(clean.std(0), 1.0e-6)
    net[key + "std"] = std
    net[key + "center"] = center
    target = np.column_stack(
        [y - y.mean(1, keepdims=True), np.clip((clean - center) / std, -4.0, 4.0)]
    )
    y0 = np.repeat(target, rep, axis=0).astype(np.float32)
    clf = MLPRegressor(
        hidden_layer_sizes=(64, 32),
        batch_size=128,
        alpha=0.035,
        learning_rate_init=0.0025,
        random_state=seed,
        tol=0.000025,
        max_iter=300,
        n_iter_no_change=22,
    )
    clf.fit(x, y0)
    for k, v in [
        ("mu", mean),
        ("scale", scale),
        *[(f"w{i}", v) for i, v in enumerate(clf.coefs_)],
        *[(f"b{i}", v) for i, v in enumerate(clf.intercepts_)],
    ]:
        net[key + k] = np.array(v, dtype=np.float32)
    check = output(net, entries, key)
    np.testing.assert_allclose(check[:32], clf.predict(x[:32]), atol=0.0001)
    picked = check[::rep, : len(bank)].argmax(1)
    print(
        key,
        default,
        "training fixed/clock/learned",
        labels[:, 0, 1].mean(),
        labels[:, default, 1].mean(),
        labels[np.arange(len(ids)), picked, 1].mean(),
        "mix",
        np.bincount(picked, minlength=len(bank)),
        flush=True,
    )


def build(folder, out, keys=("steer", "brake"), seed=756):
    with np.load(folder / "drive.npz") as f:
        db = dict(f)
    g = int(db["g"])
    net = {
        "g": g,
        "p": db["p"],
        "period": PERIOD,
        "pre": np.tile(placement(g)[1], (SETTLE // 2, 1)),
        "entry": cycle(db["p"])[::2],
    }
    for k in keys:
        fit(net, db, folder, k, seed)
    np.savez_compressed(out, **net)
    return net


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--steer", action="store_true")
    args = ap.parse_args()
    build(
        args.folder,
        args.out or args.folder / "net.npz",
        ("steer",) if args.steer else ("steer", "brake"),
    )
