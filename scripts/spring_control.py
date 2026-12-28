"""Joint-space feedforward for the passive flexion profile. NumPy only."""

import numpy as np


class Compensator:
    """Map nominal PD targets to a spring-equipped hand using measured q, qdot."""

    def __init__(self, names, spec, kp, lo, hi):
        self.kp = np.array(kp, dtype=float)
        self.lo = np.array(lo, dtype=float)
        self.hi = np.array(hi, dtype=float)
        self.k = np.array([spec.get(j, {}).get("stiffness", 0.0) for j in names])
        self.b = np.array([spec.get(j, {}).get("added_damping", 0.0) for j in names])
        self.ref = np.array([spec.get(j, {}).get("reference", 0.0) for j in names])
        if (self.kp <= 0).any() or (self.hi <= self.lo).any():
            raise ValueError("Invalid servo calibration or limits")

    def adjust(self, nominal, q, velocity, fraction=1.0):
        assist = self.k * (self.ref - q) - self.b * velocity
        raw = nominal - fraction * assist / self.kp
        return np.clip(raw, self.lo, self.hi), np.count_nonzero(
            (raw < self.lo) | (raw > self.hi)
        )

    def stored(self, q):
        return 0.5 * np.sum(self.k * (self.ref - q) ** 2, axis=-1)
