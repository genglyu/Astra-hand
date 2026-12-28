"""Estimate the heavy end after a known finger impulse or from free-flight alone."""

import numpy as np
from pen_policy import run_net
from toss_policy import FINGERS, READY

TIMES = np.array([-20, 20, 60, 100])
JOINTS = np.arange(0, 101, 20)
METHODS = ("before", "two_rgb", "response80", "response120")


def features(kind, pixels, enc, high):
    """Angles and visible band endpoints only. High identifies the known launch policy."""
    n = len(pixels)
    if kind == "before":
        frames = slice(0, 1)
        last = 1
    elif kind == "two_rgb":
        frames = slice(2, 4)
        last = 0
    elif kind == "response80":
        frames = slice(0, 3)
        last = 5
    elif kind == "response120":
        frames = slice(0, 4)
        last = 6
    else:
        raise KeyError(kind)
    p = pixels[:, frames].reshape(n, -1, 4)
    ok = np.isfinite(p).all(2)
    joint = (enc[:, :last] - READY)[:, :, np.r_[FINGERS, FINGERS + 2]]
    return np.column_stack(
        [p.reshape(n, -1), ok, joint.reshape(n, -1), np.broadcast_to(high, (n,))]
    )


def predict(net, name, raw):
    h = (raw - net[name + "_mean"]) / net[name + "_scale"]
    return 12.0 * run_net(net, name, np.nan_to_num(np.clip(h, -4.0, 4.0))).ravel()


def coarse(times, measured, gravity):
    """Sign test under a short, approximately planar arc, fit independent of release.

    The pen is nearly axisymmetric. Regularize the fitted directions using
    constant transverse angular velocity over this short time interval.
    Estimate response magnitude in noise units, including a 0.15 mm floor.
    """
    valid = np.isfinite(measured).all(1)
    if valid.sum() < 4:
        return None
    t = times[valid] * 0.001
    t -= t.mean()
    p = measured[valid, :3]
    a = measured[valid, 3:]
    center = a.mean(0)
    center /= np.linalg.norm(center)
    tang = t @ a / (t @ t)
    tang -= center * (tang @ center)
    rate = np.linalg.norm(tang)
    if rate < 0.1:
        return None
    arc = np.cos(rate * t[:, None]) * center + np.sin(rate * t[:, None]) * tang / rate
    w = np.tile(np.eye(3), (len(t), 1, 1))
    w[:, :2, 2] = -p[:, :2] / p[:, 2:3]
    w[:, 2, 2] = 0.085
    H = np.concatenate([w, w * t[:, None, None] / np.ptp(t)], axis=2).reshape(-1, 6)
    y = (w @ (p - 0.5 * gravity * t[:, None] ** 2)[:, :, None]).ravel()
    v = (w @ arc[:, :, None]).ravel()
    z = np.column_stack([y, v])
    r, b = (z - H @ np.linalg.lstsq(H, z, rcond=None)[0]).T
    c = -(r @ b) / (b @ b)
    sigma = max(0.15, np.linalg.norm(r + c * b) / np.sqrt(3 * len(p) - 7))
    return float(c), float(abs(c) * np.linalg.norm(b) / sigma)
