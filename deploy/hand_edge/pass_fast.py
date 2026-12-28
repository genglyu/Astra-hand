"""40 ms learned residual feedback for a pen arriving from the other hand.

The underlying motor primitives continue at 500 Hz. All pixels here have
already traversed the camera delay. No contact truth or hidden parameters.
"""

import numpy as np
from pen_policy import run_net

HOP = 40
UNTIL = 320
FLEX = np.array([13, 18, 14, 19, 15, 20])
SCALE = np.array([0.067, 0.067, 0.024, 0.024, 0.115, 0.115])
EASE = 0.5 - 0.5 * np.cos(np.minimum(1.0, np.arange(1, HOP // 2 + 1) / 16) * np.pi)


def features(net, t, d, views, joints, previous):
    n = len(d)
    # Keep a local two-frame motion cue. Missing either frame disables
    # extrapolation, in particular when only one end is in view.
    view = views.reshape(n, 2, 4)
    fresh = np.isfinite(view).all(-1)
    ok = fresh.all(-1)
    now = (view[:, 1] - net["rest_px"]) / [24.0, 21.0, 24.0, 21.0]
    dv = (view[:, 1] - view[:, 0]) / [20.0, 18.0, 20.0, 18.0]
    now = np.where(fresh[:, 1, None], now, 0.0)
    dv = np.where(ok[:, None], dv, 0.0)
    # The most recent exposure is 20 ms old. Advance one more servo half-step.
    short = now + 0.95 * dv
    q = joints[:, :, FLEX]
    pos = (q[:, 1] - net["q0"][FLEX]) / [0.051, 0.052, 0.022, 0.022, 0.068, 0.068]
    vel = (q[:, 1] - q[:, 0]) / [0.047, 0.047, 0.012, 0.012, 0.073, 0.073]
    phase = np.tile(
        np.r_[np.sin(t * np.pi / 240), np.cos(t * np.pi / 240), t / 160 - 1], (n, 1)
    )
    x = np.column_stack(
        (
            phase,
            (d[:, 0] - 14.0) / 5.0,
            d[:, 1] / 14.0,
            (d[:, 2] - 0.7) * 4,
            fresh - 0.5,
            short,
            dv,
            0.49 * pos,
            0.6 * vel,
            0.5 * previous,
        )
    )
    return np.clip(x, -2.5, 2.5)


def apply(net, u, last, next):
    out = u.copy()
    out[:, :, FLEX] += SCALE * (
        last[:, None] + (next - last)[:, None] * EASE[None, :, None]
    )
    return np.clip(out, net["min_u"], net["max_u"])


class Entry:
    def __init__(self, net):
        self.net = net
        self.last = np.zeros((1, len(FLEX)))
        self.obs = []

    def correct(self, t, base, descriptor, views, joints):
        if t < UNTIL:
            h = features(self.net, t, descriptor, views[None], joints[None], self.last)
            self.obs.append(h[0])
            nxt = np.tanh(run_net(self.net, "fast", h))
        else:
            nxt = np.zeros_like(self.last)
        cmd = apply(self.net, base[None], self.last, nxt)[0]
        self.last = nxt
        return cmd
