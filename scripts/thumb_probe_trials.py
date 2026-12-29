"""MuJoCo adapter. The pad senses all normal forces on the distal thumb without object IDs."""

from functools import lru_cache

import mujoco as mj
import numpy as np
from thumb_probe import Estimate, command
from thumb_timing_data import SCALE
from thumb_timing_servo import Servo
from thumb_trials import trial


@lru_cache
def nominal(probe):
    _, tr = trial(
        ("refined", "still", 0, 1, -1), True, targets=command(0, probe) / SCALE
    )
    return tr["q"][:110, :22] * 1e6


class Sense(Servo):
    def __init__(self, seed, mode, ref, trim=True, stress="normal"):
        super().__init__(seed, mode)
        self.seed = seed
        self.estimate = Estimate(ref)
        self.correct = trim
        self.stress = stress
        self.jitter = np.random.default_rng([9182, seed]).normal(0, 0.0015, 371)
        self.wrench = np.zeros(6)

    def __call__(self, t, m, d):
        if t == 0:
            self.thumb = m.body("right_thumb_DP").id
            if self.stress in ("heavy", "lightweight"):
                factor = 1.25 if self.stress == "heavy" else 0.75
                m.body_mass[-1] *= factor
                m.body_inertia[-1] *= factor
                q = d.qpos.copy()
                mj.mj_setConst(m, d)
                d.qpos[:] = q
            if self.stress == "miss":
                d.qpos[23] += 0.035
            if self.stress in ("absent", "conflict"):
                d.qpos[23] -= 0.09
            if self.stress == "start":
                d.qpos[:13] += np.random.default_rng([71, self.seed]).uniform(
                    -0.0002, 0.0002, 13
                )
        super().__call__(t, m, d)
        if t <= 370:
            total = 0.0
            for j, c in enumerate(d.contact):
                if c.efc_address >= 0 and self.thumb in (
                    m.geom_bodyid[c.geom[0]],
                    m.geom_bodyid[c.geom[1]],
                ):
                    mj.mj_contactForce(m, d, j, self.wrench)
                    total += self.wrench[0]
            pad = round(max(0, min(20, total + self.jitter[t])), 3)
            if self.stress.startswith("mute") and 50 <= t <= int(self.stress[4:]):
                pad = 0.0
            if (self.stress == "drop" and 50 <= t <= 100) or (
                self.stress == "late" and 240 <= t <= 280
            ):
                pad = 0.0
            if self.stress == "conflict" and 40 <= t <= 109:
                pad = 0.14
            self.estimate.read(t, self.encoder[t], pad)
            if t == 109:
                self.actual = d.qpos[:22] * -1e6 + self.encoder[t]
        if self.correct:
            m.actuator_biasprm[:, 0] += self.kp * self.estimate.trim * 1e-6
