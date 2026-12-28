"""Local fixed-wrist controller. Radians, seconds, N m, 22-position interface.

No global callbacks, contact queries or object poses. The feedforward takes
a *desired* kinematic state, not a simulation state. Only timestamped encoder
readings enter the low-bandwidth correction loop.
"""

from dataclasses import dataclass, replace

import numpy as np
from glove_control import Glove

FE = np.array([5, 9, 13, 18])
CORE = np.array([1, 2, 4, 9, 10, 11, 13, 14, 15, 18, 19, 20])
BEND = np.array([2, 4, 9, 11, 13, 15, 18, 20])
SIDES = np.array([1, 10, 14, 19])
MODES = ("position", "leaf", "motion", "local", "drive")
RESTORE_MS = 400
THUMB_LEAD_MS = 240


def authority(elapsed_ms):
    """Drive-local ramp after enable. The final 80 ms hold full gains."""
    f = np.clip(np.asarray(elapsed_ms) / (RESTORE_MS - 80.0), 0.0, 1.0)
    return f * f * f * (10.0 + f * (6.0 * f - 15.0))


@dataclass(frozen=True)
class Gains:
    feedback: float = 0.56
    trim: float = 12.0
    derivative: float = 0.005
    filter_s: float = 0.009
    trim_limit_deg: float = 3.8
    rate: float = 0.32
    quiet_deg: float = 0.015
    friction_speed: float = 0.055
    friction: float = 0.99
    hold_trim: float = 0.0
    hold_lag: float = 0.036
    hold_factor: float = 1.0
    age_limit: bool = False
    adapt_speed: float = 0.0
    bias_reserve: float = 0.0
    extra_trim_deg: float = 0.0
    split_rate: bool = False
    project_trim: bool = False
    hold_cap: float = 100.0
    damping_feedback: float = 0.0


STEADY = Gains(
    feedback=0.90,
    trim=22.0,
    derivative=0.0035,
    hold_trim=8.5,
    hold_lag=0.028,
    hold_factor=0.90,
)

GUARDED = Gains(**{**vars(STEADY), "age_limit": True})

# Independent coefficient for speed-dependent drag. Static trim survives
# the end of a stroke but speed compensation must vanish at zero velocity.
ADAPTIVE = Gains(**{**vars(GUARDED), "adapt_speed": 42.0})

# Margin against under-estimated command travel and low joint friction.
# Only the slow and direct proportional paths are reduced. Keep the same
# integral action at rest and the local motor damping.
TORSION = replace(ADAPTIVE, feedback=0.65, hold_factor=0.70)
INDEPENDENT = replace(TORSION, bias_reserve=0.36)
# Additional bias authority is restricted to the low-gain joints. The full
# actuator and position limits remain unchanged, including while in contact.
SPIRAL = replace(INDEPENDENT, extra_trim_deg=6.5)
DAMPED = replace(SPIRAL, split_rate=True, adapt_speed=0.0)
PREDICT = replace(DAMPED, project_trim=True)
# Limit the delayed outer hold loop even when regularized stiction makes
# the nominal static time constant much larger than the sliding one.
CAPPED = replace(PREDICT, hold_cap=0.45)
# Under a nominal +/-25% damping tolerance, budget only the lower end.
# Use a per-axis ratio so absent dampers and the index get no extra gain.
BALANCED = replace(CAPPED, damping_feedback=0.75)
CONTACT_GAINS = {"guarded": GUARDED, "capped": CAPPED, "balanced": BALANCED}


class Local:
    """Nominal feedforward table, timestamp matching, deadband and anti-windup.

    No state in this class depends on the position of an object. During an
    intentional grasp (force_mask=True) do not integrate posture error into
    additional squeezing force.
    """

    def __init__(self, calibration, mode="local", gains=Gains(), dt=0.002):
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        self.g = gains
        self.dt = dt
        self.alpha = 1.0 - np.exp(-dt / gains.filter_s)
        self.kp = np.array(calibration["kp"])
        self.kd = np.array(calibration["kd"])
        self.friction = np.array(calibration["friction"])
        self.lo = np.array(calibration["lower"])
        self.hi = np.array(calibration["upper"])
        self.limit = np.array(calibration["limit"])
        self.trim_limit = np.maximum(
            np.deg2rad(gains.trim_limit_deg),
            np.minimum(np.deg2rad(gains.extra_trim_deg), 0.18 * self.limit / self.kp),
        )
        self.glove = (
            Glove(calibration["law"], viscous=calibration.get("viscous", 0.0))
            if calibration.get("law") is not None
            else None
        )
        self.static_time = np.array(calibration.get("time_scale", np.full(22, 0.5)))
        self.hold_kp = np.maximum(
            0.0,
            2.0 * gains.hold_factor * np.sqrt(self.static_time * gains.hold_trim)
            - 1.0
            - gains.feedback,
        )
        self.extra_p = np.zeros_like(self.kp)
        if gains.damping_feedback and self.glove is not None:
            axes = self.glove.indices
            self.extra_p[axes] = (
                gains.damping_feedback * self.glove.damping / self.kd[axes]
            )
        self.hold_kp = np.minimum(self.hold_kp, gains.hold_cap + self.extra_p)
        self.slow = 1.0 - np.exp(-dt / gains.hold_lag)
        self.reset()

    def reset(self):
        self.bias = np.zeros(22)
        self.err = np.zeros(22)
        self.rate_bias = np.zeros(22)
        self.error_lag = np.zeros(22)
        self.stroke = np.zeros(22)
        self.slow_prop = np.zeros(22)
        self.n = 0
        self.clips = np.zeros(22, dtype=bool)
        self.ff = np.zeros(22)

    def reference(self, r, v, rne):
        """Angle-equivalent torque feedforward, with smoothed friction."""
        g = self.g
        ff = (
            rne
            + self.kd * v
            + g.friction * self.friction * np.tanh(v / g.friction_speed)
        ).copy()
        if self.glove:
            ff[self.glove.indices] -= self.glove.torque(r, v)
        return ff / self.kp

    def update(
        self,
        measurement,
        reference_when_sampled,
        target,
        lead,
        *,
        force_mask=None,
        age_s=0.0,
    ):
        g = self.g
        desired = target.copy()
        self.ff[:] = 0.0
        if self.mode == "leaf" and self.glove:
            desired = self.glove.adjust(target, measurement, np.zeros(22), self.kp)
        elif self.mode in ("motion", "local", "drive"):
            desired += lead
        if self.mode in ("local", "drive"):
            delta = self.alpha * (reference_when_sampled - measurement - self.err)
            self.err += delta
            e = self.err
            small = np.sign(e) * np.maximum(abs(e) - np.deg2rad(g.quiet_deg), 0.0)
            limit = self.trim_limit
            step = (g.trim * small).clip(-g.rate, g.rate) * self.dt
            prop = g.feedback * e + g.derivative / self.dt * delta
            if g.hold_trim > 0.0:
                # The near-rest plant is approximately first order because of
                # regularised joint friction. Match gains to its measured time
                # scale, taper out the slow path during commanded motion.
                rate = (target - self.stroke) / self.dt
                speed = abs(rate)
                self.stroke[:] = target
                slow = (1.0 - speed / 0.045).clip(0.0, 1.0)
                ki = g.trim + (g.hold_trim - g.trim) * slow
                step = (ki * small).clip(-g.rate, g.rate) * self.dt
                prompt = (slow * self.hold_kp * e).clip(-0.024, 0.024)
                self.slow_prop += self.slow * (prompt - self.slow_prop)
                prop += self.slow_prop
                if g.damping_feedback:
                    prop += self.extra_p * e * (1.0 - slow)
                if g.split_rate and self.n:
                    # Assign the observed residual to a constant plus a
                    # velocity term. Match the regressor to the timestamp of
                    # the encoder, then predict at the commanded velocity.
                    elapsed = self.dt + (self.past_age - age_s)
                    if elapsed <= 1.0e-7 or age_s >= 0.052:
                        observed = np.zeros_like(rate)
                    else:
                        observed = (
                            (reference_when_sampled - self.past) / (2.0 * elapsed)
                        ).clip(-1.75, 1.75)
                    future = (rate / 2.0).clip(-1.75, 1.75)
                    # A second low-pass estimates trend without taking a
                    # derivative of noisy encoder readings. Limit prediction
                    # to one filter interval. Only the split trim path sees it.
                    base = 0.20
                    if g.project_trim:
                        tau = 0.040
                        self.error_lag += (1.0 - np.exp(-self.dt / tau)) * (
                            e - self.error_lag
                        )
                        horizon = min(age_s + g.filter_s, tau)
                        forecast = e + horizon / tau * (e - self.error_lag)
                        corrected = np.sign(forecast) * np.maximum(
                            abs(forecast) - np.deg2rad(g.quiet_deg), 0.0
                        )
                        step = (ki * corrected).clip(-g.rate, g.rate) * self.dt
                        base = 1.0
                    norm = base + observed**2
                    inc = (step * observed / norm).clip(
                        -2.0 * g.rate * self.dt, 2.0 * g.rate * self.dt
                    )
                    step *= base / norm
                    if force_mask is not None:
                        inc[force_mask] = 0.0
                    inc[self.clips] = 0.0
                    self.rate_bias = (self.rate_bias + inc).clip(-0.065, 0.065)
                    prop += self.rate_bias * future
                if g.split_rate:
                    self.past = reference_when_sampled.copy()
                    self.past_age = age_s
                if g.adapt_speed > 0.0 and self.n:
                    # Use only the commanded reference rate. A bounded
                    # per-axis update decouples moving drag from static bias.
                    feat = np.clip(rate / 2.0, -1.0, 1.0)
                    fade = np.clip((0.024 - age_s) / 0.012, 0.0, 1.0)
                    inc = (
                        (g.adapt_speed * small * feat).clip(-g.rate, g.rate)
                        * self.dt
                        * fade
                    )
                    inc[self.clips] = 0.0
                    if force_mask is not None:
                        inc[force_mask] = 0.0
                    self.rate_bias = (self.rate_bias + inc).clip(-0.045, 0.045)
                    prop += self.rate_bias * feat
            if g.age_limit:
                # Delay reserve. Stale encoder errors must not keep driving
                # the integral. The underlying position servo remains local.
                weight = max(0.0, min(1.0, (0.052 - age_s) / 0.028))
                if weight < 1.0:
                    prop *= weight
                    step *= weight * weight
                    # A moderate delay reduces transient gain but a static
                    # preload still needs compensation. Only forget the bias
                    # once the delay reserve has been exhausted.
                    leak = max(0.0, 1.0 - weight / (1.0 - g.bias_reserve))
                    self.bias *= np.exp(-self.dt * leak / 0.25)
            if force_mask is not None:
                # A grasp is a compliant equilibrium, not a position error.
                # Do not push through contact in an attempt to track a target.
                prop[force_mask] = 0.0
                step[force_mask] = 0.0
                self.bias[force_mask] *= np.exp(-self.dt / 0.045)
            u = desired + prop + self.bias
            if self.mode == "local":
                outward = ((u > self.hi) & (step > 0.0)) | (
                    (u < self.lo) & (step < 0.0)
                )
                step[outward] = 0.0
            self.bias = (self.bias + step).clip(-limit, limit)
            desired += prop + self.bias
        if self.mode == "drive":
            # Separate, hypothetical torque feedforward input at the same
            # motor. Keep both the position interface and total torque bound.
            self.ff[:] = ((desired - target) * self.kp).clip(-self.limit, self.limit)
            desired = target.copy()
        self.n += 1
        request = desired.clip(self.lo, self.hi)
        self.clips = request != desired
        return request, self.ff.copy()
