"""Local sensor processing for the pen pickup servo. Requires only NumPy.

Joint samples are current, 6, 16 and 36 ms old. The first output forecasts
a supported lift. The other three predict pad contact, even with no switches.
All arrays are ordered thumb, index, middle. Never pass body state here.
"""

import numpy as np

HISTORY = (0, 6, 16, 36)


def encode(t, angle, effort, close, history, bits):
    """Support a single measurement or a batch, including leading dimensions."""
    q = np.asarray(history)
    d = q[..., 0, :]
    scale = np.deg2rad(angle)
    stage = np.stack(
        [
            np.sin(scale),
            np.cos(scale),
            effort,
            np.clip((t - 330) / 100, -1.0, 1.0),
            np.clip((t - 435) / 60, 0.0, 1.0),
            np.clip((t - 510) / 120, 0.0, 1.0),
        ],
        axis=-1,
    )
    return np.concatenate(
        (
            stage,
            d - close[..., :13],
            (q[..., 1:, :] - d[..., None, :]).reshape(*d.shape[:-1], -1),
            bits,
        ),
        axis=-1,
    )


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -36, 36)))


def predict(net, features):
    x = ((features - net["mean"]) * net["inv"]).clip(-6, 6)
    for i in ("0", "1"):
        x = x @ net["weight" + i] + net["bias" + i]
        x = x * sigmoid(x)
    return sigmoid(x @ net["weight2"] + net["bias2"])


def read(net, t, shape, effort, history, switches=None):
    a = np.asarray(history)
    if a.shape != (4, 13) or not np.all(np.isfinite(a)):
        raise ValueError("Four timestamped 13-joint samples required")
    bits = np.full(3, -1.0) if switches is None else np.asarray(switches, dtype=float)
    if switches is not None and (
        bits.shape != (3,) or not np.all((bits == 0) | (bits == 1))
    ):
        raise ValueError("Expected only binary contact flags")
    return predict(net, encode(t, shape.yaw, effort, shape.close, a, bits))
