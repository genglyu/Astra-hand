"""Causal time allocation for the held-pen experiment. No plant or labels here.

The hand receives a bounded time grant, never a pose, a true outcome or a
future response time. Both positive and negative answers must be associated
with the current request. The caller owns support monitoring on every tick.
"""

import json
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from relook_policy import infer
from thumb_defer_source import CLOCKS, LENSES

STEP = 5
CAP = 5
FULL = 20
EARLY = -20
CAMERA = 10
GATES = ("gain", "risk")
RULES = {
    "scope": "second grip, before release, only when it can still be changed",
    "cohorts": "practice 624/626/628, calibration 630, new 632, split across seeds",
    "decisions_ms": list(CLOCKS),
    "methods": list(LENSES),
    "utility": "0.75 all three + 0.25 nominal - any limit - 2 bad handoff - veto - 0.001/ms",
    "inputs": "first frame/advice, elapsed delay, early calibration, measured pads and encoders through this tick",
    "request": "strictly above calibration cut and positive, at most one, grant time only",
    "time": "ordinary allowance 5 ms, fresh upper grant through 20 ms only, no permission by silence",
    "development": "at most 20 percent of calibration, no ties split, five seed-grouped folds",
    "main": "gain at -20, grant at 0, all three velocities, 0.5 ms versus options at 0 and local 5 ms",
    "sensing": "camera treatment only, captured at 0 when waiting, arrives at 10",
}
TOLL = 0.001


@lru_cache
def frozen(folder):
    model = json.loads((folder / "policy.json").read_text())
    if model["rules"] != RULES or len(model["local"]) != len(CLOCKS):
        raise ValueError("unrecognized held-pen policy")
    return model


def score(model, t, x, view=None):
    k = CLOCKS.index(t)
    if view is None:
        out = infer(model["local"][k], x)
    else:
        if t < CAMERA:
            raise ValueError("image not available yet")
        out = infer(
            model["view"][k], np.concatenate((x, view, view - x[..., :4]), axis=-1)
        )
    return out.reshape(*out.shape[:-1], len(CLOCKS) - k, len(LENSES))


def request(model, at, x, gate):
    """Use the fixed development cut, no sorting or trial counts at run time."""
    if at not in (EARLY, 0) or gate not in GATES:
        raise ValueError("unknown request")
    h = model["ask"][str(at)][gate]
    return infer(h["model"], x)[..., 0] > h["above"]


def choose(prediction, now, through, only_options=False):
    """Choose within CURRENT authority. Exact ties go to the earlier option."""
    k = CLOCKS.index(now)
    last = CLOCKS.index(through)
    if last < k or prediction.shape[-2:] != (len(CLOCKS) - k, len(LENSES)):
        raise ValueError("invalid authorization or candidates")
    usable = prediction[..., : last - k + 1, : 1 if only_options else 2]
    if not np.isfinite(usable).all():
        raise ValueError("invalid prediction")
    best = np.argmax(usable.reshape(*usable.shape[:-2], -1), axis=-1)
    return k * len(LENSES) + best * (len(LENSES) if only_options else 1)


@dataclass(frozen=True)
class Setting:
    """The deadline is local. A simulated supervisor may change the allowance."""

    gate: str = "gain"
    ask_at: int = EARLY
    read_at: int = EARLY
    cap: int = CAP
    once: bool = False
    options: bool = False
    camera: bool = False
    park: bool = False

    def __post_init__(self):
        if (
            self.gate not in (*GATES, "off", "all")
            or self.cap not in CLOCKS
            or self.ask_at not in (EARLY, 0)
            or self.read_at not in (EARLY, 0)
            or self.read_at > self.ask_at
            or (self.once and (self.camera or self.park))
        ):
            raise ValueError("incompatible decision schedule")


@dataclass(frozen=True)
class Response:
    ticket: int
    at: int
    permit: bool


class Supervisor:
    """An external simulator. The hand cannot inspect this object's schedule."""

    def __init__(self, lag=20, permit=True):
        if lag is not None and (type(lag) is not int or lag < 0):
            raise ValueError("latency must be non-negative or absent")
        self.lag, self.permit = lag, permit
        self.message = None
        self.count = 0

    def submit(self, ticket, t):
        if self.count:
            raise ValueError("duplicate reservation")
        self.count += 1
        if self.lag is not None:
            self.message = Response(ticket, t + self.lag, self.permit)

    def take(self, t):
        if self.message is not None and self.message.at <= t:
            m, self.message = self.message, None
            return m
        return None


class Review:
    """One clamped interval. No authority survives release, expiry or veto."""

    def __init__(self, model, setting, ticket):
        self.model, self.setup, self.ticket = model, setting, ticket
        self.sent = self.arrived = self.released = self.intent = None
        self.permit = False
        self.closed = False
        self.last = None
        self.clock = EARLY
        self.cue = None
        self.trace = []
        self.seen = False
        self.captured = False

    def trigger(self, t, signal):
        s = self.setup
        if (
            self.closed
            or t not in (EARLY, 0)
            or t < self.clock
            or self.last is not None
        ):
            raise ValueError("invalid request time")
        self.clock = t
        if t == s.read_at:
            if s.gate in GATES:
                self.cue = bool(request(self.model, t, signal, s.gate))
            else:
                self.cue = s.gate == "all"
        if t == s.ask_at and self.cue:
            if self.sent is not None:
                raise ValueError("already requested")
            self.sent = t
            return True
        return False

    def receive(self, t, message):
        if t < self.clock or self.closed or self.last == t:
            return False
        self.clock = t
        if (
            message is None
            or message.ticket != self.ticket
            or self.sent is None
            or self.arrived is not None
            or not self.sent <= message.at == t <= self.setup.cap
            or type(message.permit) is not bool
        ):
            return False
        self.arrived = t
        self.permit = message.permit
        return True

    def stop(self):
        self.closed = True

    def decide(self, t, signal, view=None):
        s = self.setup
        if (
            self.closed
            or t not in CLOCKS
            or t < self.clock
            or t != (0 if self.last is None else self.last + STEP)
        ):
            raise ValueError("expired or skipped decision")
        self.clock = self.last = t
        cap = FULL if self.permit else s.cap
        if t > cap:
            raise ValueError("no authority for continued hold")
        if view is not None:
            if not (self.captured and t >= CAMERA):
                raise ValueError("unexpected frame")
            self.seen = True
        if not s.once or self.intent is None:
            pred = score(self.model, t, signal, view)
            self.intent = int(choose(pred, t, cap, s.options))
        when, how = divmod(self.intent, len(LENSES))
        wait = CLOCKS[when]
        self.trace.append((t, cap, wait, how))
        if t > wait or wait > cap:
            raise ValueError("choice outside allowance")
        pending = self.sent is not None and self.arrived is None
        if wait == t and not (s.park and pending and t < s.cap):
            self.released = t
            self.closed = True
            return how
        if t == 0 and s.camera:
            self.captured = True
        if t >= cap:
            raise ValueError("wait past authorization")
        return None
