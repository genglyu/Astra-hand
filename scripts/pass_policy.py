"""Local, causal transfer and turning policies. NumPy and sensor records only."""

from collections import deque

import numpy as np
from hand_stack import Veto
from optics import RIG
from pass_cycle import Steering
from pass_fast import HOP, UNTIL, Entry
from pen_condition import READINGS, Controller
from pen_policy import END, GATES
from spin_camera import BANDS_MM, VIEW

PROBE = 80
OBSERVE = (-20, 20, 60)
MEASURE = np.arange(0, PROBE + 1, 8)
LAG = 20
FRAME = 40


def visible(xy, reference):
    """Verify a free end in the image plane. This is never a 3-D pose fit."""
    k = np.flatnonzero(
        (xy[:, 2] >= 145) & (xy[:, 2] <= 370) & (xy[:, 6] < 18) & (xy[:, 7] > 2)
    )
    if len(k) < 2:
        return None
    err = xy[k, :2] - reference[k]
    # Reject colors whose visible fragment pulls their centroid off the line.
    delta = np.median(err, axis=0)
    ok = np.linalg.norm(err - delta, axis=1) < 4.5
    if ok.sum() < 2 or np.linalg.norm(delta) > 40:
        return None
    idx = k[ok]
    if np.ptp(BANDS_MM[idx]) < 15.0:
        return None
    vec = xy[idx[-1], :2] - xy[idx[0], :2]
    ref = reference[idx[-1]] - reference[idx[0]]
    if vec @ ref <= 0:
        return None
    line = vec / np.linalg.norm(vec)
    return np.median(err[ok], axis=0), line


class Release:
    """Both sides of the receiving pinch must load before the donor lets go."""

    def __init__(self, goal, center, normal):
        self.goal = goal[[14, 19]]
        self.reference = RIG[VIEW].project(center + np.outer(BANDS_MM * 0.001, normal))
        self.frames = deque(maxlen=2)
        self.contact = 0
        self.speed = None
        self.shift = None
        self.last = -1
        self.exposure = None
        self.tick = None

    def see(self, t, xy):
        if (
            not np.isfinite(t)
            or (self.exposure is not None and t <= self.exposure)
            or np.shape(xy) != (6, 8)
        ):
            self.frames.clear()
            return
        if self.exposure is not None and t - self.exposure > 2 * FRAME:
            self.frames.clear()
        self.exposure = t
        a = visible(xy, self.reference)
        if a is None:
            self.frames.clear()
            return
        self.frames.append((t, *a))
        if len(self.frames) == 2:
            (s, x, u), (_, y, v) = self.frames
            self.shift = float(np.linalg.norm(y - x))
            self.speed = float(np.arccos(np.clip(u @ v, -1.0, 1.0)) * 1e3 / (t - s))
        self.last = t

    def update(self, t, q):
        if self.tick is not None and t != self.tick + 1:
            self.contact = 0
        self.tick = t
        a, b = self.errors = (self.goal - q[[14, 19]]) * [1, -1]
        self.contact = (
            self.contact + 1
            if 0.018 < a < 0.155 and 0.022 < b < 0.165 and 0.09 < a + b < 0.214
            else 0
        )
        return (
            self.contact >= 12
            and len(self.frames) == 2
            and LAG <= t - self.last <= 80
            and self.speed < 3.5
            and self.shift < 7.5
        )

    def info(self):
        return {
            "quiet_frames": len(self.frames),
            "travel_px": self.shift,
            "rate_rad_s": self.speed,
            "loaded_ms": self.contact,
            "flex_mrad": (self.errors * 1000).tolist(),
        }


class Retention:
    """Presence after braking is estimated separately from task success."""

    def __init__(self):
        self.load = deque(maxlen=40)
        self.noise = deque(maxlen=40)

    def observe(self, requested, q, dq):
        self.load.append((requested[[14, 19]] - q[[14, 19]]) * [1, -1])
        self.noise.append(float(abs(dq[13:]).max()))

    def report(self):
        load = np.median(self.load, axis=0)
        speed = np.quantile(self.noise, 0.9)
        ok = (
            len(self.load) == 40
            and np.min(load) > 0.014
            and 0.06 < load.sum() < 0.255
            and speed < 0.28
        )
        return {
            "retained": bool(ok),
            "brake_load_mrad": (load * 1000).tolist(),
            "brake_speed": float(speed),
        }


class Stream:
    """One millisecond clock, 25 Hz RGB, 20 ms latency, 500 Hz driver output."""

    def __init__(self, net, memory=None, observer=None):
        self.horizon = None
        if observer is not None:
            from turn_sense import Horizon

            self.horizon = Horizon(observer, memory is not None)
        self.prior = None
        self.agent = Controller(net, memory=memory)
        self.pulse = None
        if "pulse_layers" in net or "pulse_limit" in net:
            from pulse_policy import Reflex

            self.pulse = Reflex(net)
        self.frames = {}
        self.angles = {}
        self.cmd = None
        self.start = None
        self.last = -1 if memory is None else PROBE - 1
        self.estimate = None
        self.mode = memory is not None
        self.loop = Steering(net) if "loop_layers" in net else None
        self.fast = Entry(net) if memory is None and "fast_layers" in net else None

    def image(self, exposure, now, endpoints):
        if (
            now != self.last + 1
            or not np.isfinite(exposure)
            or not LAG <= now - exposure <= 2 * FRAME
            or (self.frames and exposure <= next(reversed(self.frames)))
        ):
            raise Veto("invalid_exposure")
        if endpoints is None:
            endpoints = np.full((2, 2), np.nan)
        elif np.shape(endpoints) != (2, 2):
            raise Veto("invalid_projection")
        else:
            endpoints = np.array(endpoints, dtype=float, copy=True)
            # Partial, nonfinite endpoints are a missing frame, never a new
            # direction or a valid displacement for a subsequent difference.
            if not np.isfinite(endpoints).all():
                endpoints[:] = np.nan
        self.frames[exposure] = endpoints
        if exposure >= PROBE:
            self.agent.image(exposure - PROBE, endpoints, extracted=True)

    def update(self, ms, q):
        if ms != self.last + 1:
            raise Veto("turn_clock_gap")
        if np.shape(q) != (22,) or not np.isfinite(q).all():
            raise Veto("invalid_turn_encoder")
        self.last = ms
        t = ms - PROBE
        if (ms <= PROBE and ms % 8 == 0) or (ms % 20 == 0):
            self.angles[ms] = q.copy()
        if ms == PROBE:
            f = [self.frames.get(int(k)) for k in OBSERVE]
            if not self.mode:
                h = np.stack([self.angles[int(k)] for k in MEASURE])
                self.agent.probe(f, h, extracted=True)
            self.start = self.agent.d[0].copy()
            self.agent.image(0, f[-1], extracted=True)
        if t < 0:
            return
        if t in READINGS:
            self.agent.joint(t, q)
        if t in GATES:
            self.cmd = self.agent.step(t)
            self.at = t
            self.estimate = self.agent.d[0].copy()
        if self.fast is not None and t <= UNTIL and t % HOP == 0:
            joint = np.stack([self.angles[ms - 20], q])
            views = np.stack(
                [self.frames.get(ms - j, np.full((2, 2), np.nan)) for j in (60, 20)]
            )
            idx = (t - self.at) // 2
            base = self.cmd[idx : idx + HOP // 2]
            self.cmd[idx : idx + HOP // 2] = self.fast.correct(
                t, base, self.agent.d, views, joint
            )
        if self.loop is not None and 720 <= t < 2640 and t % HOP == 0:
            joint = np.stack([self.angles[ms - 20], q])
            views = np.stack(
                [self.frames.get(ms - j, np.full((2, 2), np.nan)) for j in (60, 20)]
            )
            idx = (t - self.at) // 2
            window = self.cmd[idx : idx + HOP // 2]
            window[:] = self.loop.correct(
                t - self.at, window, self.agent.d, views, joint
            )
        if self.pulse is not None and 240 <= t < 2640 and t % 20 == 0:
            j = (t - self.at) // 2
            segment = self.cmd[j : j + 10]
            joint = np.stack([self.angles[ms - 20], q])
            segment[:] = self.pulse.step(t, self.agent.d, joint, segment)
        if t >= END:
            raise Veto("late_turn_command")
        action = self.cmd[(t - self.at) // 2]
        if self.horizon is not None:
            if t % 20 == 0:
                seen = self.frames.get(ms - LAG) if t % FRAME == 0 else None
                self.horizon.predict(t, q, self.prior, seen, self.estimate)
            if t % 20 == 16:
                self.prior = action.copy()
        return action
