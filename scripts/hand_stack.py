"""Device-side contracts and the local finger servo. NumPy is sufficient.

S3 specifies a bounded mission. S2 owns the skill sequence. S1 supplies a
feasible arm reference and a hand shape. S0 can withhold a lift, independent
of any higher-level permission. A local fault is latched for this episode.
"""

from collections import deque
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from hand_reflex import HISTORY, read
from pinch_policy import FORCE, GATES, blend, correction, feature, policy


@dataclass(frozen=True)
class Mission:
    pickups: int = 3
    nudges: int = 5
    attempts: int = 3
    turns: int = 5
    horizon_ms: int = 60000
    move_pen: bool = True

    def __post_init__(self):
        if (
            self.nudges < 0
            or min(self.pickups, self.attempts, self.turns, self.horizon_ms) < 1
        ):
            raise ValueError("Invalid mission budget")


@dataclass(frozen=True)
class Feedback:
    # t and sequence are independent at the transport boundary.
    t: int
    sequence: int
    generation: int
    q: np.ndarray
    dq: np.ndarray
    switches: np.ndarray | None = None


class Damping:
    """Latched two-sample derivative filter for alternating native-axis errors."""

    def __init__(self):
        self.last = None
        self.delta = None
        self.run = 0
        self.samples = 0
        self.since = None

    def update(self, error):
        self.samples += 1
        if self.last is None:
            self.last = error.copy()
        step = error - self.last
        if self.since is None:
            if self.delta is None:
                self.run = np.zeros(len(step), dtype=np.int32)
                self.delta = np.zeros_like(step)
            flip = (
                (step * self.delta < 0.0)
                & (np.abs(step) > 0.028)
                & (np.abs(self.delta) > 0.028)
            )
            self.run = (self.run + 1) * flip
            if np.any(self.run >= 4):
                self.since = self.samples
        out = error if self.since is None else 0.67 * error + 0.33 * self.last
        self.delta = step
        self.last = error.copy()
        return out


class Veto(RuntimeError):
    """Acknowledging a fault is never equivalent to reaching a goal."""


class LocalGate:
    def __init__(self, low, high, speed, generation, channels):
        self.low, self.high, self.speed = low, high, speed
        self.generation = generation
        self.channels = frozenset(channels)
        self.last = -1
        self.seq = -1
        self.latched = None
        self.deadline = None
        self.clock = -1

    def stop(self, reason):
        if self.latched is None:
            self.latched = reason
        raise Veto(self.latched)

    def require(self, skills):
        missing = set(skills) - self.channels
        if self.latched is not None:
            self.stop(self.latched)
        if missing:
            self.stop("missing_" + min(missing))

    def frame(self, s, now):
        if self.latched is not None:
            self.stop(self.latched)
        if not np.isfinite([s.t, s.sequence, now, s.generation]).all():
            self.stop("invalid_timestamp")
        if s.generation != self.generation:
            self.stop("configuration_changed")
        if s.sequence <= self.seq or s.t <= self.last:
            self.stop("out_of_order_feedback")
        if now < self.clock:
            self.stop("backward_clock")
        if self.deadline is not None and now >= self.deadline:
            self.stop("time_budget")
        self.clock = now
        if not 0 <= now - s.t <= 3:
            self.stop("stale_feedback")
        if s.q.shape != self.low.shape or s.dq.shape != self.speed.shape:
            self.stop("joint_layout")
        if not np.isfinite(s.q).all() or not np.isfinite(s.dq).all():
            self.stop("invalid_encoder")
        if (s.q < self.low - 0.004).any() or (s.q > self.high + 0.004).any():
            self.stop("joint_range")
        if (abs(s.dq) > self.speed * 1.001).any():
            self.stop("joint_speed")
        if (s.switches is not None) != ("switches" in self.channels):
            self.stop("switch_binding")
        if s.switches is not None and (
            s.switches.shape != (6,)
            or not ((s.switches == 0) | (s.switches == 1)).all()
        ):
            self.stop("invalid_switches")
        self.last, self.seq = s.t, s.sequence

    def sight(self, s, now):
        self.require({"rgb", "arm", "hand", "encoders"})
        # A missed or old frame causes reacquisition. Never reuse a prior goal.
        return bool(
            s is not None
            and 0 <= now - s.t <= 100
            and len(set(s.kept)) >= 3
            and 0 <= min(s.kept) <= 2 < max(s.kept) <= 5
            and np.isfinite([s.x, s.y, s.heading, s.rms_mm]).all()
            and 0 <= s.rms_mm <= 1.1
        )

    def reference(self, q):
        if self.latched is not None:
            self.stop(self.latched)
        if q.shape != self.low.shape or not np.isfinite(q).all():
            self.stop("invalid_request")
        if (q < self.low - 1e-8).any() or (q > self.high + 1e-8).any():
            self.stop("reference_out_of_range")


class Executive:
    NEXT: ClassVar = {
        "idle": {"seek"},
        "seek": {"approach", "nudge", "unavailable"},
        "nudge": {"seek", "unavailable"},
        "approach": {"close", "recover"},
        "close": {"probe", "recover"},
        "probe": {"lift", "recover"},
        "lift": {"held", "recover"},
        "held": {"recover", "transfer", "done", "spin", "place"},
        "place": {"recover"},
        "transfer": {"recover", "spin", "held"},
        "spin": {"done", "recover", "held", "retained", "unavailable"},
        "retained": {"spin", "done"},
        "recover": {"seek", "unavailable"},
    }

    def __init__(self, mission):
        self.mission = mission
        self.state = "idle"
        self.events = []
        self.tries = 0
        self.spin_count = 0
        self.nudges = 0

    def enter(self, t, state, **meta):
        if state not in self.NEXT.get(self.state, ()):
            raise Veto("invalid_transition")
        if self.events and t < self.events[-1]["t"]:
            raise Veto("backward_clock")
        if t > self.mission.horizon_ms:
            raise Veto("time_budget")
        if state == "approach":
            if self.tries >= self.mission.pickups:
                raise Veto("pickup_budget")
            self.tries += 1
        if state == "spin":
            if self.spin_count >= self.mission.attempts:
                raise Veto("attempt_budget")
            self.spin_count += 1
        if state == "nudge":
            if self.nudges >= self.mission.nudges:
                raise Veto("nudge_budget")
            self.nudges += 1
        self.state = state
        self.events.append(dict(t=int(t), state=state, **meta))

    def fail(self, t, why):
        self.state = "veto"
        self.events.append({"t": int(t), "state": "veto", "reason": why})


def mix(x):
    a = max(0.0, min(1.0, x))
    return a * a * (3.0 - 2.0 * a)


class Fingers:
    """A stateful local reflex. Input is one hand's sensors, clock and intent."""

    def __init__(self, net, g, initial, *, adapt=True, effort=FORCE, observer=None):
        self.net, self.g = net, g
        self.observer = net if observer is None else observer
        self.effort = effort
        self.pre = initial
        self.target = g.close + g.sag
        self.adapt = adapt
        self.buf = np.empty((40, 13))
        self.last = -1
        self.action = np.zeros(7)
        self.changes = []
        self.quality = np.zeros(4)
        self.window = deque(maxlen=16)
        self.missing = 0
        self.was_secure = False
        self.responses = []

    def contact_phase(self):
        # Skip the soft real-time approach. The hand still has 85 ms
        # to fill its 36 ms history before learned feedback begins.
        if self.last != -1:
            raise Veto("duplicate_close")
        self.last = 199

    def command(self, t, encoders, switches=None):
        if t != self.last + 1:
            raise Veto("finger_clock_gap")
        self.last = t
        self.buf[t % 40] = encoders[:13]
        u = (
            self.pre
            + mix((t - 200) / 140) * (self.target - self.pre)
            + mix((t - 310) / 110) * self.effort * self.g.load
        )
        if t < 285:
            return u
        history = self.buf[(t - np.asarray(HISTORY)) % 40]
        self.quality = read(self.observer, t, self.g, self.effort, history, switches)
        self.window.append(float(self.quality[0]))
        if t in GATES and self.adapt:
            i = GATES.index(t)
            x = feature(self.net, i, self.g, history, switches, self.action)
            action = policy(self.net, i, x)
            delta = correction(
                action - self.action, self.net["basis_" + str(int(self.g.yaw))]
            )
            self.action = action
            self.changes.append(delta)
            self.responses.append(action.copy())
        for i, delta in enumerate(self.changes):
            u += blend(t, i) * delta
        if t >= 510:
            # Demote sustained absence to a local abort. A single missing
            # switch or a brief contact change must not trigger a release.
            absent = self.quality[0] < 0.15 and self.quality[1:].max() < 0.35
            if switches is not None:
                absent = not np.any(switches)
            self.missing = self.missing + 1 if absent else 0
            if self.confidence() > 0.85:
                self.was_secure = True
        return u

    def confidence(self):
        return sum(self.window) / max(1, len(self.window))

    def lost(self):
        return self.was_secure and self.missing >= 12
