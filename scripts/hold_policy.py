"""An encoder-only residual to maintain an existing grasp while the arm moves."""

import numpy as np
from pen_policy import run_net
from pinch_policy import correction

STEP = 100
SCALE = np.array(
    [
        0.027,
        0.014,
        0.020,
        0.013,
        0.025,
        0.025,
        0.014,
        0.040,
        0.025,
        0.025,
        0.014,
        0.040,
        0.025,
    ]
)
RAMP = np.clip(np.arange(1, STEP + 1) / 62.0, 0.0, 1.0)
RAMP *= RAMP * (3.0 - 2.0 * RAMP)


def signals(yaw, close, hold, first, recent, action):
    phase = np.deg2rad(yaw)
    # The force proxy, a slow displacement, and an incremental encoder cue.
    # Values are normalized by the approximate scale of load deflections.
    q = recent[:, 1]
    s = np.column_stack(
        [
            np.sin(phase),
            np.cos(phase),
            0.45 * (hold - close) / SCALE,
            (hold - q) / SCALE,
            1.9 * (q - first) / SCALE,
            2.4 * (q - recent[:, 0]) / SCALE,
            action,
        ]
    )
    return np.clip(s, -3.0, 3.0)


class Maintain:
    def __init__(self, net, g, target):
        self.net = net
        self.g = g
        self.base = target.copy()
        self.axes = net["basis_" + str(int(g.yaw))]
        self.action = np.zeros(7)
        self.delta = np.zeros(22)
        self.buf = np.empty((21, 13))
        self.peak = 0.0
        self.k = 0

    def update(self, encoders):
        k = self.k
        self.k += 1
        self.buf[k % 21] = encoders[:13]
        if k == 0:
            self.first = encoders[:13].copy()
        if k % STEP == 0:
            h = self.buf[[max(0, k - 20) % 21, k % 21]]
            x = signals(
                np.array([self.g.yaw]),
                self.g.close[None, :13],
                self.base[None, :13],
                self.first[None],
                h[None],
                self.action[None],
            )
            self.action = np.tanh(run_net(self.net, "carry", x))[0]
            self.old = self.delta
            self.delta = correction(self.action, self.axes)
            self.peak = max(self.peak, float(abs(self.delta).max()))
        return self.base + self.old + RAMP[k % STEP] * (self.delta - self.old)
