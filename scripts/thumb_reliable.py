"""Local Wave 01 reliability predictor. Inference needs only the noisy encoder stream."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from thumb_attention import Local

MODEL = Path(__file__).resolve().parents[1] / "controls/thumb_reliable.npz"


def windows(enc):
    """Eight means, in microradians, ending at 350 ms."""
    q = enc.reshape(-1, 350, 5)
    return np.concatenate(
        (q.reshape(-1, 7, 50, 5).mean(axis=2), q[:, -40:].mean(axis=1, keepdims=True)),
        axis=1,
    )


def inputs(w, reference):
    # Extrapolate a straight line fitted to the first three window residuals.
    # Also retain local changes for trajectories with nonlinear drift.
    v = w - reference
    slope = (v[:, 2] - v[:, 0]) / 2
    avg = v[:, :3].mean(axis=1)
    later = v[:, 3:7]
    corrected = later - avg[:, None] - np.arange(2, 6)[None, :, None] * slope[:, None]
    ip = v[:, :, 4]
    x = np.column_stack(
        (
            corrected.reshape(len(v), -1) / 100,
            np.diff(later, axis=1).reshape(len(v), -1) / 50,
            ip[:, [0, 1, 2, 5, 7]] / 150,
            (ip[:, 7] - ip[:, 4]) / 80,
            (ip[:, 7] - ip[:, 5]) / 60,
            (ip[:, 7] - ip[:, 6]) / 20,
            (avg[:, 4] + 5.1 * slope[:, 4]) / 150,
        )
    )
    return np.clip(x, -5, 5).astype(np.float32)


@lru_cache
def model():
    with np.load(MODEL, allow_pickle=False) as f:
        return dict(f)


def predict(w, m):
    x = inputs(w, m["reference"])
    for k in range(3):
        x = x @ m[f"w{k}"] + m[f"b{k}"]
        if k < 2:
            x = np.maximum(x, 0)
    return 1 / (1 + np.exp(-np.clip(x, -60, 60)))


def decide(prob, m):
    risk = prob[:2]
    threshold = m["threshold"][int(prob[2] >= 0.5)]
    if min(risk) > threshold:
        return "C"
    return 1 if risk[0] <= risk[1] else 3


class Reliable(Local):
    def __init__(self):
        super().__init__("reliable")
        self.total = np.zeros((8, 5), np.int32)
        self.prob = None

    def request_for(self, prob):
        return decide(prob, model())

    def sample(self, ms, enc):
        if 1 <= ms <= 350:
            self.total[(ms - 1) // 50] += enc[:5]
            if ms >= 311:
                self.total[7] += enc[:5]
        if ms == 350:
            w = self.total / np.array([50] * 7 + [40])[:, None]
            self.prob = predict(w[None], model())[0]
            self.request = self.request_for(self.prob)
            return self.request == "C"
        return False
