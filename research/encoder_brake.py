"""Causal, optional angle-only variant of the hand's last 40 ms retention check.

Call once per millisecond through the brake. Inputs are the previous local
motor request and the current measured joint angles, both 22 axes in radians.
The simulation velocity is never read. A broken or incomplete sequence
provides no permission to retain or to retry.
"""

from collections import deque

import numpy as np
from pass_policy import Retention


class AngleBrake:
    """A trailing least-squares velocity estimate at fixed 1 ms spacing."""

    def __init__(self, width=11):
        if type(width) is not int or not 2 <= width <= 21:
            raise ValueError("Choose a window between 2 and 21 ms samples")
        offset = np.arange(width, dtype=np.float64) - 0.5 * (width - 1)
        self.weights = 1000.0 * offset / (offset @ offset)
        self.angles = deque(maxlen=width)
        self.monitor = Retention()
        self.time = None
        self.valid = 0
        self.fault = False

    def observe(self, tick_ms, previous, measured):
        if (
            self.fault
            or type(tick_ms) is not int
            or (self.time is not None and tick_ms != self.time + 1)
            or not self.packet(previous)
            or not self.packet(measured)
        ):
            self.fault = True
            raise ValueError("Invalid or non-consecutive position sample")
        self.time = tick_ms
        self.angles.append(measured.copy())
        if len(self.angles) == self.angles.maxlen:
            velocity = self.weights @ np.stack(self.angles)
            self.monitor.observe(previous, measured, velocity)
            self.valid += 1
            return velocity
        return None

    @staticmethod
    def packet(x):
        return (
            isinstance(x, np.ndarray)
            and x.shape == (22,)
            and x.dtype.kind == "f"
            and np.isfinite(x).all()
        )

    def report(self):
        if self.fault or self.valid < 40:
            raise ValueError("Insufficient consecutive brake observations")
        return self.monitor.report()


def guarded(estimate, *, sigma=0.00036):
    """Three-way diagnostic for the 11-point estimator, never authorizes a motor."""
    load = np.asarray(estimate["brake_load_mrad"]) / 1000
    rate = estimate["brake_speed"]
    if (
        not np.isfinite(rate)
        or rate < 0
        or sigma < 0
        or not np.isfinite(sigma)
        or load.shape != (2,)
        or not np.isfinite(load).all()
    ):
        raise ValueError("Invalid retention output")
    if not (min(load) > 0.014 and 0.06 < load.sum() < 0.255):
        return "reject"
    guard = 3.0 * sigma * 1000 / np.sqrt(110)
    if rate + guard < 0.28:
        return "keep"
    if rate - guard >= 0.28:
        return "reject"
    return "uncertain"


def terminal_guard(estimate, latest, *, sigma=0.00036):
    """A last-window surge can abstain, never override a previous refusal."""
    if not AngleBrake.packet(latest):
        raise ValueError("Invalid rate vector")
    base = guarded(estimate, sigma=sigma)
    if (
        base == "keep"
        and np.max(np.abs(latest[13:])) + 3.0 * sigma * 1000 / np.sqrt(110) >= 0.28
    ):
        return "uncertain"
    return base
