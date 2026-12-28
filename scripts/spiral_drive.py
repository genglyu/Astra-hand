"""In-joint spiral springs and a 500 Hz motor-side correction on one Wave 01.

The passive callback is private to one MuJoCo data instance. Only the 16
specified joints can be affected directly. The original motors, limits,
contact solver and rigid bodies, including the free pen, remain in place.
"""

from contextlib import contextmanager
from functools import lru_cache

import mujoco as mj
import numpy as np
from glove_control import Glove
from glove_cross import servo
from glove_mixed import N, controller, mixed_hand
from glove_torsion import ASSISTED

MODES = (
    "stock",
    "direct",
    "coil",
    "damper",
    "nominal",
    "calibrated",
    "static",
    "dryfit",
)
QUANTUM = np.deg2rad(0.02)


@lru_cache(maxsize=N + 1)
def mechanism(unit):
    if unit == -1:
        return servo("memory")
    if unit not in range(N):
        raise ValueError("Unknown virtual hand")
    return mixed_hand(unit)


def estimate(unit, mode):
    if mode in ("calibrated", "static", "dryfit") and unit != -1:
        return controller(unit, "chosen")
    if mode in ("calibrated", "static", "nominal", "dryfit"):
        return servo("memory")
    return None


class Bias:
    """Only a sampled encoder vector and the pre-task calibration are inputs."""

    def __init__(self, fit):
        self.local = Glove(fit)
        self.previous = None

    def tick(self, sample):
        # One tick of transport delay, with a stationary reading at startup.
        y = sample if self.previous is None else self.previous
        self.previous = sample.copy()
        return -self.local.torque(y, None)


class Assembly:
    """A single hand, either wrist-fixed or mounted on the dual T800."""

    def __init__(self, m, d, mode, unit, seed, *, ticks=0, side=0):
        if mode not in MODES or mj.get_mjcb_passive() is not None:
            raise ValueError("Unknown mode or another process-local callback")
        self.mode = mode
        self.model, self.data = m, d
        self.dt = m.opt.timestep
        self.interval = round(0.002 / self.dt)
        if not np.isclose(self.dt * self.interval, 0.002):
            raise ValueError("Incompatible servo rate")
        if side not in (0, 1):
            raise ValueError("Use right (0) or left (1)")
        self.a = slice(22 * side, 22 * side + 22)
        self.am = ASSISTED + 22 * side
        self.q = m.actuator_trnid[self.a, 0].copy()
        self.j = self.q[ASSISTED]
        names = [m.joint(k).name for k in self.q]
        assert all(x.startswith(("right_", "left_")[side]) for x in names)
        assert all(
            t in names[i]
            for i, t in (
                (0, "thumb"),
                (5, "index"),
                (9, "middle"),
                (13, "ring"),
                (18, "pinky"),
            )
        )
        assert (
            np.array_equal(m.jnt_qposadr[self.q], self.q)
            and np.array_equal(m.jnt_dofadr[self.q], self.q)
            and np.all(m.actuator_forcelimited[self.a])
            and np.all(m.actuator_gear[self.a, 0] == 1)
            and not np.any(m.actuator_biasprm[self.a, 0])
        )
        self.kv = -m.actuator_biasprm[self.a, 2].copy()
        self.original = m.dof_damping[self.q].copy()
        self.loss = np.zeros(22)
        self.trim = np.zeros(22)
        law = mechanism(unit)
        self.spring = None if mode in ("stock", "damper") else Glove(law)
        if mode not in ("stock", "coil", "dryfit"):
            self.loss[ASSISTED] = law["Ns"]
        fit = estimate(unit, mode)
        self.servo = None if fit is None else Bias(fit)
        if fit is not None and mode not in ("static", "dryfit"):
            # Change a constant D gain, never read plant velocity in Bias.tick.
            self.trim[ASSISTED] = fit["Ns"]
        if not np.all(self.kv > self.trim):
            raise ValueError("Derivative feedback must stay dissipative")
        self.rng = np.random.default_rng(seed)
        self.offset = self.rng.normal(0, 0.00025, 22)
        self.n = 0
        self.ticks = ticks
        if ticks:
            self.tau = np.empty((ticks, 22))
            self.passive = np.zeros((ticks, 22))
            self.ff = np.zeros((ticks, 22))
            self.y = np.zeros((ticks // self.interval, 22))
            self.pos = np.empty((ticks, 22))
            self.vel = np.empty((ticks, 22))
            self.u = np.empty((ticks, 22))

    def install(self):
        m = self.model
        if self.n or mj.get_mjcb_passive() is not None:
            raise RuntimeError("Concurrent or repeated assembly")
        m.dof_damping[self.j] += self.loss[ASSISTED]
        m.actuator_biasprm[self.am, 2] += self.trim[ASSISTED]

    def step(self, m, d):
        # Camera, planning and independent verification data must be inert.
        if d is not self.data:
            return
        i = self.n
        if m is not self.model or abs(d.time - i * self.dt) > 1.0e-7:
            raise RuntimeError(
                "Use exactly one integration step per passive evaluation"
            )
        q = d.qpos[self.q]
        if self.spring is not None:
            elastic = self.spring.torque(q, None)
            d.qfrc_passive[self.j] += elastic
        if i % self.interval == 0 and self.servo is not None:
            raw = q + self.offset + self.rng.normal(0, 0.00045, 22)
            sample = np.rint(raw / QUANTUM) * QUANTUM
            m.actuator_biasprm[self.am, 0] = self.servo.tick(sample)
            if self.ticks:
                self.y[i // self.interval] = sample
        if self.ticks:
            if i:
                self.tau[i - 1] = d.actuator_force[self.a]
            self.vel[i] = d.qvel[self.q]
            self.pos[i] = q
            self.u[i] = d.ctrl[self.a]
            self.passive[i] = -self.loss * self.vel[i]
            if self.spring is not None:
                self.passive[i, ASSISTED] += elastic
            self.ff[i] = m.actuator_biasprm[self.a, 0]
        self.n += 1

    def restore(self):
        m = self.model
        m.dof_damping[self.j] = self.original[ASSISTED]
        m.actuator_biasprm[self.am, 2] = -self.kv[ASSISTED]
        m.actuator_biasprm[self.am, 0] = 0.0

    def finish(self):
        if self.ticks:
            assert self.n == self.ticks
            self.tau[-1] = self.data.actuator_force[self.a]
            self.check()

    def check(self):
        m = self.model
        ref = np.clip(self.u, *m.actuator_ctrlrange[self.a].T)
        pred = (ref - self.pos) * m.actuator_gainprm[self.a, 0]
        pred += self.ff - (self.kv - self.trim) * self.vel
        limited = np.clip(pred, *m.actuator_forcerange[self.a].T)
        self.error = float(np.max(np.abs(limited - self.tau)))
        self.clips = np.count_nonzero(limited != pred, axis=1)
        assert self.error < 1.0e-12
        free = np.setdiff1d(np.arange(22), ASSISTED)
        assert not (np.any(self.passive[:, free]) or np.any(self.ff[:, free]))


@contextmanager
def equipped(m, d, mode, units, seed, *, ticks=0):
    """Dispatch a single scoped passive callback to disjoint Wave hands."""
    if not 1 <= len(units) <= 2:
        raise ValueError("One or two hands are required")
    gloves = [
        Assembly(m, d, mode, unit, seed + side * 849271, ticks=ticks, side=side)
        for side, unit in enumerate(units)
    ]

    def step(world, state):
        for glove in gloves:
            glove.step(world, state)

    for glove in gloves:
        glove.install()
    try:
        mj.set_mjcb_passive(step)
        yield gloves
    finally:
        mj.set_mjcb_passive(None)
        for glove in gloves:
            glove.restore()
    for glove in gloves:
        glove.finish()
