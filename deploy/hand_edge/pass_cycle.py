"""Causal steering within each steady turn, using only measured signals."""

import numpy as np
from pass_fast import EASE, FLEX
from pen_policy import run_net

STEP = 40
OFFSET = np.array([0.047, 0.047, 0.018, 0.018, 0.072, 0.072])
PIX = np.array([17.0, 15.0, 17.0, 15.0])
JNT = np.array([0.043, 0.043, 0.019, 0.019, 0.073, 0.073])


def state(net, t, d, views, q, old):
    i = t // STEP
    x = views.reshape(len(d), 2, 4)
    ok = np.isfinite(x).all(2)
    dv = (x - net["loop_px"][i]) / PIX
    vel = np.where(ok.all(1)[:, None], dv[:, 1] - dv[:, 0], 0.0)
    predicted = np.where(ok[:, 1, None], dv[:, 1], 0.0) + 0.75 * vel
    # Correct deviations from the learned phase profile, including changes
    # in the deviations over the two latest encoder samples.
    err = (q[:, :, FLEX] - net["loop_q"][i]) / JNT
    phase = np.tile(
        np.r_[np.sin(t * np.pi / 240), np.cos(t * np.pi / 240)], (len(d), 1)
    )
    return np.clip(
        np.column_stack(
            (
                phase,
                (d[:, 0] - 14.0) / 4.0,
                d[:, 1] / 14.0,
                (d[:, 2] - 0.7) / 0.24,
                ok - 0.5,
                predicted,
                vel,
                err[:, 1],
                err[:, 1] - err[:, 0],
                0.45 * old,
            )
        ),
        -2.5,
        2.5,
    )


def blend(net, window, old, action):
    u = window.copy()
    u[:, :, FLEX] += OFFSET * (
        old[:, None] + EASE[None, :, None] * (action - old)[:, None]
    )
    return np.clip(u, net["min_u"], net["max_u"])


class Steering:
    def __init__(self, net):
        self.net = net
        self.old = np.zeros((1, len(FLEX)))

    def correct(self, t, planned, d, views, q):
        if t == 440:
            action = np.zeros_like(self.old)
        else:
            h = state(self.net, t, d, views[None], q[None], self.old)
            action = np.tanh(run_net(self.net, "loop", h))
        result = blend(self.net, planned[None], self.old, action)[0]
        self.old = action
        return result
