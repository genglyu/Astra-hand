"""Small NumPy lookup of passive joint efforts and optional servo compensation.

No world state, contact observations, current, prop geometry or object mass.
Input order matches the 22 Wave 01 joints. All angles and velocities are SI.
"""

import numpy as np


class Glove:
    def __init__(self, profile, *, elastic=1.0, drag=0.0, viscous=0.0):
        self.indices = np.array(profile["joints"], dtype=int)
        self.factor = 1.0 / profile["dq"]
        self.zero = profile["q0"]
        self.effort = np.asarray(profile["Nm"]) * elastic
        self.energy = np.asarray(profile["J"]) * elastic
        self.dry = np.asarray(profile["drag"]) * drag
        self.damping = np.asarray(profile["Ns"]) * viscous
        self.r = np.arange(len(self.indices))
        self.max_index = self.effort.shape[1] - 2
        self.has_drag = bool(drag or viscous)
        self.last = np.zeros(22)
        self.width = np.asarray(profile["width"]) if "width" in profile else None
        if self.width is not None:
            self.plateau = np.asarray(profile["plateau"])
            self.initial = np.asarray(profile["initial"])
            self.reset_memory()

    def reset_memory(self):
        if self.width is not None:
            self.previous = None
            self.bristle = self.width * self.initial[None, :]

    def slip(self, q):
        """Two independent spring-slider elements per assisted joint."""
        x = q[self.indices]
        if self.previous is not None:
            self.bristle = np.clip(
                self.bristle + (x - self.previous)[None, :], -self.width, self.width
            )
        self.previous = x
        return np.sum(self.plateau * self.bristle / self.width, axis=0)

    def where(self, q):
        t = ((q[self.indices] - self.zero) * self.factor).clip(0, self.max_index + 1.0)
        a = np.minimum(t.astype(int), self.max_index)
        return a, t - a

    def value(self, a, w, y):
        return y[self.r, a] * (1.0 - w) + y[self.r, a + 1] * w

    def torque(self, q, v):
        a, w = self.where(q)
        force = self.value(a, w, self.effort)
        if self.width is not None:
            force -= self.slip(q)
        if self.has_drag:
            vel = v[self.indices]
            force -= (
                self.value(a, w, self.dry) * np.tanh(vel / 0.06) + self.damping * vel
            )
        return force

    def stored(self, q):
        u = self.value(*self.where(q), self.energy).sum()
        if self.width is not None:
            u += 0.5 * np.sum(self.plateau / self.width * self.bristle**2)
        return u

    def passive(self, m, d):
        # Installed only in the plant for this trial. Never set ctrl here.
        self.last[self.indices] = self.torque(d.qpos, d.qvel)
        d.qfrc_passive[:22] += self.last

    def adjust(self, target, q, v, kp, fraction=1.0):
        out = target.copy()
        out[self.indices] -= fraction * self.torque(q, v) / kp[self.indices]
        return out
