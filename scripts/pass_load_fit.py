"""Train the optional probe fallback on grouped wrist starts with NumPy."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from pass_load import KEYS, agree, features, linear
from pen_response import pre

ROOT = Path(__file__).resolve().parents[1]
BANK = ROOT / "models/training/desk_starts_v2.npz"
MODEL = ROOT / "models/training/probe_load.npz"
ACTOR = ROOT / "models/desk_spin.npz"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pairs(bank):
    rows = []
    for g in np.unique(bank["scene"]):
        loc = np.flatnonzero(bank["scene"] == g)
        if len(loc) == 1:
            continue
        a, b = loc
        for key in ("shape", "side", "hardware"):
            assert bank[key][a] == bank[key][b], (g, key)
        np.testing.assert_allclose(
            bank["z"][a], bank["z"][b] * [1, -1, 1], rtol=0.0, atol=1.0e-8
        )
        rows.append([a, b])
    return np.asarray(rows, dtype=int).reshape(-1, 2).T


def train(bank):
    x = features(bank["enc"])
    t = bank["z"][:, 1]
    mu, scale = x.mean(0), np.maximum(x.std(0), 0.00036)
    bias = t.mean()
    f = (x - mu) / scale
    y = t - bias
    # Within-pair differences remove common scene and grasp-type effects.
    a, b = pairs(bank)
    design = np.vstack([f, f[a] - f[b]])
    target = np.r_[y, y[a] - y[b]]
    penalty = np.eye(design.shape[1]) * (0.05 * len(design))
    w = np.linalg.solve(design.T @ design + penalty, design.T @ target)
    return dict(zip(KEYS, (mu, scale, w, bias), strict=True))


def metrics(t, y):
    assert t.shape == y.shape and np.isfinite(y).all()
    return {
        "n": len(y),
        "correct": int((y * t > 0).sum()),
        "wrong": int((y * t < 0).sum()),
        "abstained": int((y == 0).sum()),
        "mae_mm": float(np.abs(y - t).mean()) if len(y) else None,
    }


def score(bank, y, actor):
    a, b = pairs(bank)
    t = bank["z"][:, 1]
    p = bank["frames"]
    missing = np.isfinite(p).all((2, 3)).sum(1) < 2
    raw = pre(actor, p, bank["enc"])[:, 1]
    estimate = agree(raw, y)
    out = {
        "starts": len(t),
        "scenes": len(np.unique(bank["scene"])),
        "paired_linear": metrics(t[a] - t[b], y[a] - y[b]),
        "missing": {},
    }
    for label, x in (
        ("original", np.zeros_like(t)),
        ("raw_network", raw),
        ("linear", y),
        ("agreement", estimate),
    ):
        out["missing"][label] = metrics(t[missing], x[missing])
    for label, sel in (("minus", t < 0), ("plus", t > 0)):
        mask = missing & sel
        out["missing"][label] = metrics(t[mask], estimate[mask])
    return out


def select(data, idx):
    return {k: a[idx] for k, a in data.items()}


def fit(model, write=False):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    with np.load(BANK, allow_pickle=False) as z:
        bank = {
            k: z[k]
            for k in ("enc", "z", "frames", "shape", "side", "hardware", "scene")
        }
        n = len(z["id"])
        for x in (z["id"], z["x"][:, 23:30], bank["enc"]):
            assert len(np.unique(x, axis=0)) == n, "Duplicate wrist start"
    hold = bank["scene"] % 5 == 0
    dev, test = select(bank, ~hold), select(bank, hold)
    assert not set(dev["scene"]) & set(test["scene"])
    # Cross-validation within the training partition, then one full refit.
    fold = dev["scene"] // 5 % 5
    pred = np.full(len(fold), np.nan)
    for f in range(5):
        use = fold != f
        net = train(select(dev, use))
        pred[~use] = linear(net, dev["enc"][~use])
    net = train(dev)
    if write:
        if model.exists():
            raise FileExistsError("Select a new file for trained weights")
        model.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(model, **net)
    with np.load(model, allow_pickle=False) as frozen:
        assert tuple(frozen.files) == KEYS
        for key in KEYS:
            np.testing.assert_allclose(net[key], frozen[key], rtol=1.0e-9, atol=1.0e-10)
        frozen = dict(frozen)
    with np.load(ACTOR, allow_pickle=False) as z:
        actor = dict(z)
    return {
        "bank_sha256": sha(BANK),
        "actor_sha256": sha(ACTOR),
        "model_sha256": sha(model),
        "unique_starts": n,
        "scalars": sum(x.size for x in net.values()),
        "training_cv": score(dev, pred, actor),
        "held_out": score(test, linear(frozen, test["enc"]), actor),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=MODEL)
    p.add_argument("--write", action="store_true")
    p.add_argument("--out", type=Path)
    o = p.parse_args()
    result = fit(o.model, o.write)
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if o.out:
        o.out.parent.mkdir(parents=True, exist_ok=True)
        o.out.write_text(text)
    print(text, end="")
