"""Estimate receiver response during opening, before the shaft enters the pinch.

The fitted delay includes mechanical and servo dynamics. Only *excess* phase
lag relative to the nominal free-hand opening is compensated. No contact,
joint velocity, object state, perturbation flag or future feedback is read.
"""

import numpy as np
from hand_stack import Veto
from pass_policy import PROBE, Stream

CHANNELS = np.array([13, 15, 16, 18, 20, 21])
# Least-squares group delay of the nominal, unloaded 360 ms opening.
NOMINAL_MS = 47.35
MAX_ADVANCE_MS = 10
MODES = ("lead", "relieve", "calibrate")


def opening_delay(request, measured):
    u, q = (np.asarray(x) for x in (request, measured))
    if (
        u.shape != (360, 22)
        or q.shape != u.shape
        or not np.isfinite(u).all()
        or not np.isfinite(q).all()
    ):
        raise Veto("invalid_opening")
    # Both traces end before handover. Central differences use only past
    # records at the instant the estimator is called.
    t = np.arange(25, 335)
    v = (u[t + 4][:, CHANNELS] - u[t - 4][:, CHANNELS]) / 8.0
    errors = (u[t] - q[t])[:, CHANNELS]
    weight = float(np.sum(v * v))
    if weight < 0.002:
        return None, 0
    lag = float(np.sum(v * errors) / weight)
    advance = int(np.clip(2 * round((lag - NOMINAL_MS) / 2), 0, MAX_ADVANCE_MS))
    if lag < NOMINAL_MS + 2 or lag > NOMINAL_MS + 15:
        advance = 0
    return lag, advance


class CalibratedStream(Stream):
    """Use a short preview of the already calculated action and local strain."""

    def __init__(self, net, memory, observer, mode, lag):
        super().__init__(net, memory, observer)
        if mode not in MODES:
            raise ValueError(mode)
        self.advance = lag if mode in ("lead", "calibrate") else 0
        self.reduce = mode in ("relieve", "calibrate") and lag > 0
        self.relief = self.peak = 0.0
        self.reduced_ms = 0
        self.issued = None

    def update(self, ms, q):
        action = super().update(ms, q)
        if action is None or not (self.advance or self.reduce):
            return action
        t = ms - PROBE
        if t % 2 == 0:
            # Never cross the next decision boundary or use a future frame.
            # Smoothly decay preview in the last 40 ms of the current block.
            i = (t - self.at) // 2
            end = len(self.cmd) - 1
            j = min(i + self.advance // 2, end)
            mix = min(1.0, (end - i) / 20.0, i / 20.0)
            self.issued = action + mix * (self.cmd[j] - action)
            if self.reduce:
                # Signed command error of the two opposed spread joints.
                # Units are rad, not calibrated newtons or simulated depth.
                strain = q[19] - q[14] + self.issued[14] - self.issued[19]
                target = 0.5 * max(0.0, min(strain - 0.260, 0.080))
                self.relief += np.clip(0.35 * (target - self.relief), -0.004, 0.004)
                self.peak = max(self.peak, self.relief)
                self.reduced_ms += 2 * int(self.relief > 0.001)
                self.issued[14] -= self.relief
                self.issued[19] += self.relief
                net = self.agent.net
                np.clip(self.issued, net["min_u"], net["max_u"], out=self.issued)
        # The observer at the next tick receives the actually requested
        # previous action, including any local correction.
        if self.horizon is not None and t % 20 == 16:
            self.prior = self.issued.copy()
        return self.issued

    def info(self):
        return {
            "advance_ms": self.advance,
            "relief_mrad": float(self.peak * 1000),
            "relief_ms": self.reduced_ms,
        }
