"""Causal tabletop tracking with a bounded optical horizon, NumPy only."""

from dataclasses import dataclass

import numpy as np
from table_vision import (
    BANDS_MM,
    CAM,
    CAM_AXES,
    CENTER,
    DIST,
    FX,
    RADIUS,
    H,
    W,
    locate,
)

MAX_EXTRAPOLATION = 72
INTERVAL = 32
DELAY = 24
LOOKAHEAD = 38
LONG_LOOKAHEAD = 190
LONG_CAP = 230
WINDOW = 320


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def region(p):
    xy = CENTER + (p[:2] - CAM[:2]) @ CAM_AXES[:2, :2].T * (FX / DIST)
    uv = np.clip(np.rint(xy - 0.5 * WINDOW), 0, np.array([W, H]) - WINDOW).astype(int)
    return (*map(int, uv), WINDOW, WINDOW)


def partial(p, heading):
    """Conservative translation estimate conditional on an existing heading.

    Do not reinitialize or choose the sign of the axis from one end. Require
    at least two nearly complete rings with the expected directed separation.
    """
    valid = (
        (p[:, 3] > 5.23)
        & (p[:, 3] < 7.5)
        & (p[:, 4] > 11.1)
        & (p[:, 4] < 15.2)
        & (p[:, 5] < 9.1)
    )
    ids = np.flatnonzero(valid)
    if len(ids) < 2:
        return None
    a = np.array([np.cos(heading), np.sin(heading)])
    xy = (p[ids, :2] - CENTER) @ CAM_AXES[:2, :2] * (DIST / FX)
    normal = np.array([-a[1], a[0]])
    cos = 1.0 / np.hypot(1.0, xy.mean(0) @ normal / DIST)
    xy -= np.outer(xy @ a, a) * (0.25 * np.pi * RADIUS * cos / DIST)
    implied = xy - np.outer(BANDS_MM[ids] * 0.001, a)
    shift = np.median(implied, axis=0)
    if np.linalg.norm(implied - shift, axis=-1).max() > 0.0012:
        return None
    return shift + CAM[:2]


@dataclass
class Estimate:
    pose: np.ndarray
    velocity: np.ndarray
    age: int
    coast: int
    valid: bool


class Track:
    def __init__(self, sight, *, predict=True):
        self.origin = np.array([sight.x, sight.y, sight.heading])
        self.state = self.origin.copy()
        self.v = np.zeros(3)
        self.raw = self.origin.copy()
        self.velocity_scale = 0.0
        self.last = self.last_full = self.last_received = sight.t
        self.predict = predict
        self.accepted = 0
        self.partial = 0
        self.rejected = 0

    def extrapolate(self, now, ahead=0, *, cap=MAX_EXTRAPOLATION):
        age = now - self.last
        if age < 0:
            raise ValueError("Negative observation age")
        horizon = min(age + ahead, cap) if self.predict else 0
        coast = self.v.copy()
        coast[:2] *= self.velocity_scale
        # At a standstill, an individual centroid shift must not be
        # extrapolated as motion. Angular prediction requires two-sided data.
        if self.last_full < self.last:
            coast[2] = 0.0
        x = self.state + coast * (0.001 * horizon)
        # No further extrapolation on stale data. This does not authorize
        # acquiring a new target from the last position of a hidden shaft.
        valid = age <= 110
        return Estimate(x, self.v.copy(), age, horizon, valid)

    def accept(self, t, px, now):
        if t <= self.last_received or not 0 <= now - t <= 80:
            self.rejected += 1
            return 0
        self.last_received = t
        dt = 0.001 * (t - self.last)
        prior = self.extrapolate(t).pose
        estimate = locate(px, t)
        if estimate is None:
            # Under cover only a previously resolved axis may be propagated.
            xy = (
                partial(px, prior[2])
                if (t - self.last_full <= 1000 and t - self.last <= 125)
                else None
            )
            if xy is None:
                self.rejected += 1
                return 0
            obs = np.r_[xy, prior[2]]
            mode = 2
        else:
            obs = np.array([estimate.x, estimate.y, estimate.heading])
            mode = 1
        jump = obs - prior
        jump[2] = wrap(jump[2])
        allowed = min(0.055, 0.004 + 0.40 * dt)
        if (
            abs(jump[2]) > min(0.31, 0.06 + 1.8 * dt)
            or np.linalg.norm(jump[:2]) > allowed
        ):
            self.rejected += 1
            return 0
        observed = obs - self.raw
        self.raw = obs.copy()
        travel = np.linalg.norm(observed[:2])
        speed = travel / dt
        # Reduce the prediction gain on slow frames and when slowing down.
        # A recent stop should rapidly erase the velocity of a rolling pen.
        self.velocity_scale = float(np.clip((speed - 0.009) / 0.039, 0.0, 1.0))
        if dt > 0.15:
            self.velocity_scale = 0.0
        residual = obs - self.state
        residual[2] = wrap(residual[2])
        # The optical baseline is too short to update angle from a partial view.
        if mode == 2:
            self.partial += 1
            self.v[2] = 0.0
            residual[2] = 0.0
            jump[2] = 0.0
        else:
            self.last_full = t
        gain = 0.84 if mode == 1 else 0.70
        if dt > 0.15:
            self.state += residual
            self.v[:] = 0.0
        else:
            # Estimate motion at the measurement timestamp in both ablations.
            predicted = self.state + dt * self.v
            innovation = obs - predicted
            innovation[2] = wrap(innovation[2])
            if mode == 2:
                innovation[2] = 0.0
            self.state = predicted + gain * innovation
            self.v = 0.91 * self.v + 0.37 * innovation / dt
            self.v = np.clip(self.v, [-0.44, -0.44, -1.7], [0.44, 0.44, 1.7])
            if speed < 0.014:
                self.v[:2] *= 0.16
            elif self.v[:2] @ observed[:2] < 0.0:
                self.v[:2] *= 0.15
                self.velocity_scale = 0.0
            elif speed < np.linalg.norm(self.v[:2]):
                self.v[:2] *= speed / np.linalg.norm(self.v[:2])
            if abs(wrap(observed[2])) < 0.003:
                self.v[2] *= 0.27
        self.last = t
        self.accepted += 1
        return mode
