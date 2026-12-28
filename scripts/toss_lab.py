"""Physics and unbiased event scoring for the palm-up recovery experiment."""

import numpy as np
from optics import RIG
from pen_lab import Batch, axis
from scipy.spatial.transform import Rotation
from spin import SPEED
from toss_policy import READY

SIDE = 3
SHIFT = np.array([0.041, -0.020, -0.019])


class PalmBatch(Batch):
    def __init__(self, jobs):
        super().__init__(jobs)
        # Fixed wrist, palm parallel to the table. Gravity is expressed in its frame.
        self.base.opt.gravity[:] = [-9.81, 0.0, 0.0]


def grasp(rng, n, amp=1.0):
    x = np.zeros((n, 58))
    x[:, 1:23] = READY
    t = rng.uniform(-1.0, 1.0, (n, 5)) * amp
    x[:, 23:26] = [0.026, 0.0, 0.134] + t[:, :3] * [0.0015, 0.005, 0.0035]
    x[:, 26:30] = (
        Rotation.from_euler("z", t[:, 3:4] * 0.029)
        * Rotation.from_euler("x", -np.pi / 2 + 0.054 + t[:, 4:5] * 0.044)
    ).as_quat(scalar_first=True)
    return x


def project(q):
    a = axis(q[..., 25:])
    pts = (
        q[..., None, 22:25] + a[..., None, :] * np.array([-0.06, 0.06])[:, None] - SHIFT
    )
    return RIG[SIDE].project(pts)


def flight(free):
    """Longest true contact-free interval starting during the launching movement."""
    n, t = free.shape
    ms = np.arange(t)
    touch = np.maximum.accumulate(np.where(free, -1, ms), axis=1)
    lengths = (ms - touch) * ((touch >= 0) & (touch < 120))
    end = lengths.argmax(1)
    span = lengths[np.arange(n), end]
    return end + 1 - span, end, span


def score(s, r, z, *, free=None, rotation=40.0):
    n = len(s)
    j = np.arange(n)
    a = axis(s[:, :, 26:30])
    c = s[:, :, 23:26] * 1e3 + a * z[:, None, 1:2]
    if free is None:
        free = r[:, :, 1] <= 1e-7
    start, end, gap = flight(free)
    start = np.minimum(start, end)
    dot = np.sum(a[j, start] * a[j, end], axis=1)
    az = np.rad2deg(np.arccos(np.clip(dot, -1.0, 1.0)))
    ticks = np.arange(s.shape[1])
    arc = (ticks >= start[:, None]) & (ticks <= end[:, None])
    top = np.where(arc, c[:, :, 0], -np.inf).max(1)
    rise = top - c[j, start, 0]
    fall = top - c[j, end, 0]
    drift = np.linalg.norm(np.ptp(c[:, -201:], axis=1), axis=-1)
    turn = np.linalg.norm(np.ptp(a[:, -201:], axis=1), axis=-1)
    touch = (r[:, -200:, 1] > 0.005).mean(1)
    loc = c[:, -1]
    angle = abs(a[:, -1, 1])
    speed = (abs(s[:, :, 30:52]) / SPEED).max((1, 2))
    depth = -r[:, :, 0].min(1) * 1000
    reach = abs(loc[:, 1])
    safe = (speed <= 1.0) & (depth < 1.3)
    tossed = (gap >= 60) & (rise >= 3.0) & (fall >= 3.0)
    returned = (
        (touch > 0.90)
        & (drift < 4.0)
        & (turn < 0.12)
        & (loc[:, 0] > 6.0)
        & (loc[:, 0] < 50.0)
        & (reach < 32.0)
        & (loc[:, 2] > 52.0)
        & (loc[:, 2] < 163.0)
        & (angle > 0.8)
    )
    caught = tossed & returned & safe
    success = caught & (az >= rotation)
    position = np.linalg.norm((loc - [18.0, 0.0, 120.0]) / [16.0, 20.0, 38.0], axis=-1)
    hold = (
        1.2 * touch
        + 0.9 * angle
        - 0.72 * np.minimum(position, 2.0)
        - 0.56 * np.minimum(2.0, np.log1p(drift * 0.43))
        - 0.35 * np.minimum(1.0, turn * 6.0)
        + 1.4 * returned
    )
    motor = (
        0.2 * np.minimum((s[:, :, 30:52] ** 2).sum((1, 2)) * 0.00035, 2.0)
        + 1.2 * np.maximum(0.0, np.minimum(1.5, (speed - 0.92) * 10.0))
        + 0.75 * np.clip((depth - 0.96) * 4.0, 0.0, 2.0)
    )
    dynamics = (
        1.3 * np.minimum(1.0, gap / 110.0)
        + 0.58 * np.minimum(1.0, rise / 12.0)
        + 0.59 * np.minimum(1.0, fall / 12.0)
        + 0.8 * tossed
    )
    spin = np.minimum(1.2, az / rotation)
    rew = hold - motor + dynamics + 1.8 * spin + 1.55 * caught + 2.0 * success
    return rew, np.column_stack(
        [
            success,
            caught,
            tossed,
            returned,
            safe,
            gap,
            az,
            rise,
            fall,
            drift,
            turn,
            touch,
            loc,
            speed,
            depth,
            start,
            end,
        ]
    )


def return_errors(start, final):
    """Distance to the actual prelaunch geometry in mm and directed axis degrees."""
    delta = 1000 * np.linalg.norm(final[..., 22:25] - start[..., 22:25], axis=-1)
    dot = np.sum(axis(start[..., 25:29]) * axis(final[..., 25:29]), axis=-1)
    return delta, np.rad2deg(np.arccos(np.clip(dot, -1.0, 1.0)))


def raw_free(m, d):
    return not np.any(d.contact.geom == m.geom("barrel").id)
