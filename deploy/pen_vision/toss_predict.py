"""Small endpoint forecast from three frames and optional encoder readings."""

import numpy as np
from pen_policy import run_net
from toss_policy import FINGERS

TIMES = np.array([100, 120, 140])


def vector(pixels, encoders, with_joints):
    p = pixels.reshape(len(pixels), 3, 4)
    h = np.column_stack(
        [
            p.reshape(len(p), -1),
            np.diff(p, axis=1).reshape(len(p), -1),
            np.isfinite(p).all(2),
        ]
    )
    if with_joints:
        q = encoders[:, :, np.r_[FINGERS, FINGERS + 2]]
        h = np.column_stack([h, q.reshape(len(q), -1)])
    return h


def predict(net, pixels, encoders, with_joints=True):
    """At 80 ms, predict endpoints at t = 100, 120 and 140 ms."""
    key = "joints" if with_joints else "rgb"
    x = vector(pixels, encoders, with_joints)
    h = np.nan_to_num((x - net[key + "_mean"]) / net[key + "_scale"])
    y = net["center"] + net["std"] * run_net(net, key, np.clip(h, -5.0, 5.0))
    return y.reshape(len(y), 3, 2, 2)
