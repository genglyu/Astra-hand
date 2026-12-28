"""A per-axis adjustment gated by the end of the planned stroke.

Uses only encoder input. No passive-force, contact, load or speed channel.
All components and gates are elementwise. This is an optional experiment.
"""

import numpy as np

START = 2400
RAMP = 240
DT = 0.002


class Settle:
    def __init__(self, nominal, final_target, method, *, only=None):
        if method not in ("late", "local"):
            raise ValueError("Unknown end-stop adjustment")
        self.method = method
        self.axes = nominal.axes.copy()
        self.goal = final_target[self.axes].copy()
        self.base = -nominal.torque(self.goal)
        self.limit = nominal.cap
        self.term = np.zeros_like(self.goal)
        self.enabled = self.base != 0.0
        if only is not None:
            if only not in self.axes[self.enabled]:
                raise ValueError("Requested axis does not end within a stop")
            self.enabled &= self.axes == only

    def apply(self, j, y, ff, limit):
        if j < START:
            return ff
        axes = self.axes
        error = self.goal - y[axes]
        close = self.enabled & (abs(error) < np.deg2rad(0.45))
        t = min(1.0, (j - START) / RAMP)
        if self.method == "late":
            demand = self.base * (t**3 * (10 + t * (6 * t - 15)))
        else:
            # Fit the torque needed at the commanded endpoint only. Limit the
            # integral to the nominal stop capacity and the original motor limit.
            active = np.sign(error) * np.maximum(abs(error) - np.deg2rad(0.012), 0.0)
            demand = (self.term + DT * 65.0 * active).clip(-self.limit, self.limit)
        demand = np.where(close, demand, 0.0)
        margin = limit[axes]
        demand = np.clip(demand, -margin - ff[axes], margin - ff[axes])
        self.term += np.clip(demand - self.term, -0.48 * DT, 0.48 * DT)
        out = ff.copy()
        out[axes] = (ff[axes] + self.term).clip(-margin, margin)
        return out
