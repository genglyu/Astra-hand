"""Palm-up low launch and recovery. Only pixels and encoder samples enter the policy."""

import numpy as np
from flight_estimator import measure
from pen_policy import motion, run_net

FINGERS = np.array([5, 9, 13, 18])
READY = np.array(
    [
        0.50,
        -0.23,
        0.05,
        -0.08,
        0.28,
        0.05,
        -0.09,
        0.36,
        0.36,
        0.05,
        -0.03,
        0.36,
        0.36,
        0.05,
        0.035,
        0.36,
        0.36,
        0.01,
        0.05,
        0.095,
        0.36,
        0.36,
    ]
)
PRE = 340
GATE = 80
LEN = 760
LENS = 940.0
OBS = np.array([-20, 20, 60])


def from_image(frame):
    pose = measure(frame, LENS)
    if pose is None:
        return np.full((2, 2), np.nan)
    p = pose[:3] + np.array([-60.0, 60.0])[:, None] * pose[3:]
    return p[:, :2] / p[:, 2:3] * LENS + [240, 180]


def observe(net, pixels, q, stage):
    p = pixels.reshape(len(q), -1, 4)
    ok = np.isfinite(p).all(-1)
    scale = np.array([16.0, 28.0, 65.0])[: p.shape[1]]
    px = np.where(
        ok[:, :, None], np.clip((p - net["center"]) / scale[None, :, None], -3, 3), 0.0
    )
    enc = (q - READY)[:, np.r_[FINGERS, FINGERS + 2]]
    enc = np.clip(enc / (0.003 if stage == "lift" else 0.07), -2, 2) * 0.15
    return np.column_stack([px.reshape(len(q), -1), 0.35 * (ok - 1.0), enc])


def policy(net, pixels, q, stage):
    h = observe(net, pixels, q, stage)
    return motion(net, stage, run_net(net, stage, h))
