"""Offline wrist-fixed rollouts at the same 0.5 ms step as the T800 scene."""

import numpy as np
from pen_lab import U0, Batch
from spin import SPEED

SLEW = 0.00094 * SPEED


def held_out(data):
    """All starts from a scene share a fold. Legacy banks used one id per sign."""
    return data.get("scene", data["id"]) % 5 == 0


class Wrist(Batch):
    def __init__(self, jobs=12):
        super().__init__(jobs)
        self.base.opt.timestep = 0.0005

    def begin(self, samples):
        self.z = samples["z"]
        self.indices = super().prepare(self.z)
        self.x = samples["x"].copy()
        self.last = samples["command"].copy()
        self.delayed = samples["hardware"]
        self.fifo = np.tile(U0, (len(self.x), 6, 1))
        self.steps = 0
        for k, m in enumerate(self.models[: len(self.x)]):
            m.geom("barrel").solref[0] = 0.004 if self.delayed[k] else 0.003

    def segment(self, commands):
        # Same setpoint slew at 1 kHz, with two physical steps per output.
        y = commands.repeat(2, axis=1)
        prior = self.last
        for j in range(len(y[0])):
            v = y[:, j]
            np.maximum(v, prior - SLEW, out=v)
            np.minimum(v, prior + SLEW, out=v)
            prior = v
        self.last = prior.copy()
        if self.delayed.any():
            i = self.delayed
            buf = np.concatenate([self.fifo[i], y[i]], axis=1)
            self.fifo[i] = buf[:, -6:]
            y[i] = buf[:, :-6]
        s, r = self.pool.rollout(
            self.models[: len(y)], self.ds, self.x, y.repeat(2, axis=1)
        )
        self.x = s[:, -1].copy()
        self.steps += len(y[0])
        return s[:, 1::2], r[:, 1::2]
