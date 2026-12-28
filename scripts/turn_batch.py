"""Batched NumPy measurement features and replay shared by training and evaluation."""

import numpy as np
from turn_sense import REVISE, STEPS, feature, recurrence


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


def replay(model, x):
    h = np.zeros((len(x), model["wh"].shape[0]), dtype="f")
    raw = []
    for i in range(STEPS):
        h, y = recurrence(model, h, x[:, i])
        raw.append(y)
    return np.stack(raw, axis=1)
