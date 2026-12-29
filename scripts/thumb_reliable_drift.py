"""Follow-up: learn to spot rough drift during the initial 100 ms hold."""

import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
from thumb_reliable import MODEL, Reliable, decide, model

DRIFT = MODEL.with_name("thumb_drift.npz")


def roughness(early, reference):
    # Ten 10 ms averages per axis. Project out any constant offset and linear trend.
    residual = (early - reference) / 50
    t = np.arange(10) - 4.5
    residual -= residual.mean(axis=1, keepdims=True)
    slope = np.einsum("ntj,t->nj", residual, t) / (t @ t)
    residual -= t[None, :, None] * slope[:, None]
    return np.column_stack(
        [
            np.mean(residual**2, axis=(1, 2)),
            np.mean(np.diff(residual, axis=1) ** 2, axis=(1, 2)),
        ]
    )


def early_means(q, seeds, mode, rep=0):
    from thumb_reliable_fit import errors

    enc = np.stack(
        [
            np.rint((v[:100] * 1e6 + errors(mode, s, rep)[:100]) / 100) * 100
            for v, s in zip(q, seeds, strict=True)
        ]
    )
    return enc.reshape(-1, 10, 10, 5).mean(axis=2)


@lru_cache
def detector():
    with np.load(DRIFT, allow_pickle=False) as f:
        return dict(f)


def score(early):
    m = detector()
    x = roughness(early, m["reference"])
    return x @ m["weights"] + m["intercept"]


def adaptive(prob, z):
    if z >= 0:
        limits = (0.0001, 0.0001)
    elif z >= -3:
        limits = model()["threshold"]
    else:
        limits = (0.05, 0.02)
    return decide(prob, {"threshold": limits})


class Adaptive(Reliable):
    def __init__(self):
        super().__init__()
        self.policy = "adaptive"
        self.early = np.zeros((10, 5), np.int32)
        self.z = None

    def sample(self, ms, enc):
        if 1 <= ms <= 100:
            self.early[(ms - 1) // 10] += enc[:5]
        if ms == 100:
            self.z = float(score(self.early[None] / 10)[0])
        return super().sample(ms, enc)

    def request_for(self, prob):
        return adaptive(prob, self.z)


def fit(folder):
    from sklearn.linear_model import LogisticRegression
    from thumb_reliable_fit import load_dev

    n = 1920
    q, seeds, *_ = load_dev(folder)
    ref = np.median(q[:n, :100].reshape(n, 10, 10, 5).mean(axis=2) * 1e6, axis=0)
    inputs = []
    labels = []
    for mode in ("clean", "both", "walk", "fastwalk"):
        z = roughness(early_means(q, seeds, mode), ref)
        inputs.append(z)
        labels.extend([int(mode == "fastwalk")] * n)
    clf = LogisticRegression(alpha=0.005, class_weight="balanced").fit(
        np.vstack([x[:n] for x in inputs]), labels
    )
    print(
        "flagged per 960 in validation", [int(clf.predict(x[n:]).sum()) for x in inputs]
    )
    return {"reference": ref, "weights": clf.coef_[0], "intercept": clf.intercept_[0]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    np.savez(args.model, **fit(args.folder))
