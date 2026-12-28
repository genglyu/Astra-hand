"""Kinematics of a free interval during the initial 240 ms of an in-grip attempt."""

import numpy as np
from pen_lab import axis
from spin import FWD
from toss_lab import flight


def jump(s, r, z, free=None):
    n = len(s)
    if free is None:
        free = r[:, :, 1] <= 1.0e-7
    beg, end, gap = flight(free)
    beg = np.minimum(beg, end)
    a = axis(s[:, :, 26:30])
    rad = np.hypot(a @ FWD, a[:, :, 1]).min(1)
    c = s[:, :, 23:26] * 1e3 + a * z[:, None, 1:2]
    t = np.arange(s.shape[1])
    arc = (t >= beg[:, None]) & (t <= end[:, None])
    peak = np.where(arc, c[:, :, 2], -np.inf).max(1)
    rise = peak - c[np.arange(n), beg, 2]
    fall = peak - c[np.arange(n), end, 2]
    caught = (
        ((r[:, -40:, 1] > 0.005).mean(1) > 0.9)
        & (c[:, -1, 2] > 120.0)
        & (abs(c[:, -1, 0]) < 42.0)
    )
    ok = (gap >= 24) & (rise >= 0.8) & (fall >= 0.8) & caught
    reward = (
        np.clip(rise / 1.7, 0.0, 1.0)
        + np.clip(fall / 1.7, 0.0, 1.0)
        + np.clip(gap / 36.0, 0.0, 1.0)
        + 0.7 * ok
        + 0.8 * caught
    )
    return reward, ok, caught, np.column_stack([rad, gap, rise, fall, beg, end])
