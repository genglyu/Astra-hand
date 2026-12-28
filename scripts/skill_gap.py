"""A receiver-side closing brake using only delayed Wave joint angles."""

from functools import lru_cache
from typing import NamedTuple

import mujoco as mj
import numpy as np
from dual_pass import aperture
from dual_trial import MIRROR
from magic_drop_plan import EDGE
from pass_plan import controls, frames
from skill_receive import kinematic


class Settings(NamedTuple):
    width_mm: float = 27.93
    lead_ms: float = 28.0
    gain_n_mm: float = 1.2
    limit_n: float = 0.18


@lru_cache
def response():
    """Convert a requested change of preload to setpoint increments via J transpose."""
    left, _ = frames(kinematic())
    up = left[2] @ MIRROR
    return controls(up, grip=1.0, weight=0.0)[0] - controls(up, grip=0.0, weight=0.0)[0]


class ClosingBrake:
    def __init__(self):
        # Load the calibration and allocate a separate robot-only FK workspace
        # before the first 500 Hz command, including in decision replay.
        self.direction = response()
        self.robot = kinematic()
        self.data = mj.MjData(self.robot)
        self.pads = tuple(
            self.data.body("left_" + k + "_DP") for k in ("thumb", "index")
        )
        self.prior = None
        self.width = None
        self.rate = 0.0
        self.relief = 0.0

    def aperture(self, encoder):
        if encoder.shape != (73,):
            raise ValueError("Expected the 73 robot encoder channels")
        self.data.qpos[:] = encoder
        mj.mj_kinematics(self.robot, self.data)
        thumb, index = [
            body.xpos * 1e3 + body.xmat.reshape(3, 3) @ MIRROR @ EDGE[i]
            for i, body in enumerate(self.pads)
        ]
        return float(np.linalg.norm(index - thumb))

    def step(self, encoder, command, config):
        # A 500 Hz exchange has one packet of delay. Read only the older copy.
        if config is None:
            self.relief *= 0.9
            if self.relief < 1e-6:
                return
        else:
            prior = self.prior
            self.prior = encoder.copy()
            if prior is None:
                return
            width = self.aperture(prior)
            if self.width is not None:
                self.rate = 0.8 * self.rate + 0.2 * (width - self.width) / 2
            self.width = width
            predicted = width + config.lead_ms * np.clip(self.rate, -0.01, 0.01)
            demand = np.clip(
                (config.width_mm - predicted) * config.gain_n_mm, 0.0, config.limit_n
            )
            self.relief = 0.7 * self.relief + 0.3 * demand
        command[22:44] -= self.relief * self.direction


def empty(step_us):
    """Close the empty left slot on the same schedule with the right hand parked."""
    from copy import copy

    from dual_pass import BALANCED_EMPTY_MM, aperture_ok
    from dual_trial import NATIVE_GAIN
    from pass_plan import MEETING
    from skill_continue import references
    from skill_drive import FingerLoop
    from skill_handoff import finger_ok
    from skill_return import start_pose
    from t800_dual import AL, AR, HEAD, LH, NATIVE, RH
    from t800_trial import gains

    config = Settings()
    m = copy(kinematic())
    m.opt.timestep = step_us * 1e-6
    m.opt.iterations = 50
    m.opt.impratio = 14
    m.opt.integrator = mj.mjtIntegrator.mjINT_IMPLICIT
    d = mj.MjData(m)
    n = round(0.001 / m.opt.timestep)
    left, right = frames(kinematic())
    d.qpos[AL], d.qpos[AR] = MEETING[:7], start_pose()[0]
    d.qpos[LH], d.qpos[RH] = controls(left[2] @ MIRROR)[2], controls(right[2])[2]
    d.qpos[HEAD] = [-0.14, -0.88]
    mj.mj_forward(m, d)
    hand = FingerLoop(d.qpos, RH, prepare_brake=True)
    position = d.qpos[NATIVE].copy()
    kp, kd = (v[NATIVE_GAIN] for v in gains())
    _, trajectory = references()
    open_right = controls(right[2])[1]
    gaps = {}
    for i in range(2040 * n):
        t = i // n
        if not i % (2 * n):
            if t - 1240 in (520, 600, 700, 760):
                gaps[str(t - 1240)] = aperture(m, d.qpos, "left")
            start = np.r_[open_right, trajectory[min(t // 2, 944), 22:]]
            d.ctrl[:44] = hand.advance(
                d.qpos, start, None, config if t >= 1240 else None
            )
        u = kp * (position - d.qpos[NATIVE]) - kd * d.qvel[NATIVE] + d.qfrc_bias[NATIVE]
        assert np.all(abs(u) < m.actuator_forcerange[44:, 1])
        d.ctrl[44:] = u
        mj.mj_step(m, d)
        assert d.ncon == 0 and not any(w.number for w in d.warning)
    return {
        "step_us": step_us,
        "gap_mm": gaps,
        "early_accept": aperture_ok(gaps["520"], gaps["600"], BALANCED_EMPTY_MM),
        "late_accept": finger_ok([gaps["700"], gaps["760"]]),
    }
