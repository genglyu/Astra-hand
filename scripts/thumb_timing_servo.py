"""Shared encoder measurement at 1 kHz, inside and outside the position loop."""

import numpy as np


def noise(seed, mode, n=1150):
    rng = np.random.default_rng([21307, seed])
    white = rng.normal(0, 50, (n, 22))
    offset = rng.uniform(-200, 200, 22)
    ramp = np.arange(n)[:, None] / 350 * rng.uniform(-200, 200, 22)
    if mode == "clean":
        return white
    if mode == "bias":
        return white + offset
    if mode == "both":
        return white + offset + ramp
    if mode == "walk":
        return white + offset + np.cumsum(rng.normal(0, 10, white.shape), axis=0)
    if mode == "mild":
        return white + (offset + ramp) / 4
    raise ValueError(mode)


class Servo:
    def __init__(self, seed, mode, inner=True, *, n=1150):
        self.error = noise(seed, mode, n)
        self.inner = inner
        self.encoder = np.empty((n, 22), dtype=np.int32)

    def __call__(self, t, m, d):
        if not t:
            self.kp = m.actuator_gainprm[:, 0].copy()
            assert np.array_equal(m.actuator_biasprm[:, 1], -self.kp)
            assert (
                np.all(m.actuator_gear[:, 0] == 1)
                and not m.actuator_biasprm[:, 0].any()
            )
        q = d.qpos[:22]
        self.encoder[t] = (
            np.rint((q * 1e6 + self.error[t]) / 100).astype(np.int32) * 100
        )
        if self.inner:
            m.actuator_biasprm[:, 0] = -self.kp * (self.encoder[t] * 1e-6 - q)
