"""Small offline risk monitor. Inputs are a frozen local prefix and optionally one RGB estimate."""

import numpy as np

TARGETS = ("nominal", "both200", "minus600", "plus600", "both600")


def features(x, pixels=None):
    # First 4 support descriptors, 13 joint residuals at three times, 8 short pressure averages.
    if x.shape[-1] != 51:
        raise ValueError("invalid local prefix")
    return x if pixels is None else np.concatenate((x, pixels), axis=-1)


def estimate(weights, key, x):
    """Return joint probabilities of success at every required point, without a simulator."""
    x = np.asarray(x, np.float32)
    if not np.isfinite(x).all() or x.shape[-1] != (55 if key.endswith("rgb") else 51):
        raise ValueError("incomplete evidence")
    trees = weights[key]
    result = np.zeros(x.shape[:-1] + (len(TARGETS),))
    for tree in trees:
        idx = np.zeros(x.shape[:-1], dtype=int)
        for _ in range(4):
            node = tree[idx]
            axis = node[..., 2].astype(int)
            value = np.take_along_axis(x, np.maximum(axis, 0)[..., None], -1)[..., 0]
            idx = np.where(
                axis < 0,
                idx,
                np.where(value <= node[..., 3], node[..., 0], node[..., 1]),
            ).astype(int)
        result += tree[idx][..., 4:]
    return result / len(trees)


def decide(weights, key, x, sub):
    """Scope mismatch or missing evidence cannot issue a positive recommendation."""
    if key != f"s{sub}_local" and key != f"s{sub}_rgb":
        return "unknown"
    if key not in weights or x is None:
        return "unknown"
    try:
        p = estimate(weights, key, x)[1]
    except ValueError:
        return "unknown"
    return "candidate" if p >= weights[key + "_threshold"].item() else "review"
