"""Local 20 ms corrections for a moving shaft. NumPy and encoders only."""

import numpy as np
from pass_fast import FLEX
from pen_policy import run_net

STEP = 20
SMOOTH = 0.5 - 0.5 * np.cos(np.arange(1, STEP // 2 + 1) * np.pi / (STEP // 2))
PINCH = np.array([14, 19])
SHIFT = np.array([-1.0, 1.0])


def pressure(previous, actual, window):
    # Signed angular lag is a load proxy paired with the known request.
    # A 10 ms estimate suppresses over-squeezing during rapid abduction.
    now = actual[:, 19] - actual[:, 14]
    velocity = now - (previous[:, 19] - previous[:, 14])
    guess = now + 0.5 * np.clip(velocity, -0.017, 0.017)
    peak = (window[:, :, 14] - window[:, :, 19]).max(1)
    return guess + peak


def regulate(net, old, previous, q, command):
    lag = pressure(previous, q, command)
    change = np.minimum(0.061, 0.5 * np.maximum(lag - float(net["pulse_limit"]), 0.0))
    u = command.copy()
    u[:, :, PINCH] += ((1 - SMOOTH) * old[:, None] + SMOOTH * change[:, None])[
        :, :, None
    ] * SHIFT
    return np.clip(u, net["min_u"], net["max_u"]), change


def observe(t, d, previous, q, window, last):
    gap = q[:, 19] - q[:, 14]
    lag = pressure(previous, q, window)
    angle = (q[:, FLEX] - np.array([0.17, 0.17, 0.0, 0.15, 0.22, 0.23])) / [
        0.105,
        0.105,
        0.072,
        0.079,
        0.20,
        0.20,
    ]
    v = (q[:, FLEX] - previous[:, FLEX]) / [0.064, 0.064, 0.032, 0.032, 0.10, 0.10]
    delta = (window[:, 0, FLEX] - q[:, FLEX]) / [0.065, 0.065, 0.14, 0.14, 0.11, 0.11]
    change = (window[:, -1, FLEX] - window[:, 0, FLEX]) / [
        0.075,
        0.075,
        0.05,
        0.05,
        0.10,
        0.10,
    ]
    tv = np.broadcast_to(np.asarray(t), (len(d),))
    phase = np.column_stack(
        [np.sin(tv * np.pi / 240), np.cos(tv * np.pi / 240), (tv < 480).astype(float)]
    )
    return np.clip(
        np.column_stack(
            [
                phase,
                (d[:, 0] - 14) / 4,
                d[:, 1] / 14,
                (d[:, 2] - 0.7) / 0.22,
                (gap - 0.152) / 0.014,
                (lag - 0.22) / 0.089,
                angle,
                v,
                delta,
                change,
                0.7 * last,
            ]
        ),
        -3.0,
        3.0,
    )


def adjust(net, window, old, nxt):
    u = window.copy()
    a = old[:, None] + (nxt - old)[:, None] * SMOOTH[None, :, None]
    # Separate pressure and tilt adjustments act on the same pair.
    opening = a[:, :, 0]
    center = a[:, :, 1]
    v = np.stack(
        [
            a[:, :, 2],
            a[:, :, 3],
            center - opening,
            center + opening,
            a[:, :, 4],
            a[:, :, 5],
        ],
        2,
    )
    u[:, :, FLEX] += v * net["pulse_scale"]
    return np.clip(u, net["min_u"], net["max_u"])


class Reflex:
    def __init__(self, net):
        self.net = net
        self.old = np.zeros((1, 6))
        self.relief = np.zeros(1)

    def step(self, t, d, q, window):
        a = window[None]
        if "pulse_limit" in self.net:
            a, self.relief = regulate(self.net, self.relief, q[:1], q[1:], a)
        if "pulse_layers" in self.net:
            x = observe(t - 240, d, q[:1], q[1:], a, self.old)
            nxt = (
                np.tanh(run_net(self.net, "pulse", x))
                if (t - 240) % 480 < 460
                else np.zeros_like(self.old)
            )
            a = adjust(self.net, a, self.old, nxt)
            self.old = nxt
        return a[0]
