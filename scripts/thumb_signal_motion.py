"""Study a fixed motor correction after an external release signal.

No correction before the authorized launch. No access to the cue time, sensor
readings, physical scores, or outcome after that instant in the pulse itself.
"""

from functools import lru_cache

import numpy as np
from thumb_defer_sim import Held, held_target
from thumb_defer_source import ROOM
from thumb_relook_rust import SCALE, integers, limits
from thumb_room_motion import strike
from thumb_room_policy import decide, finish, frozen, parameters
from thumb_room_sim import EFFECTS, HANDOFF, STEPS, trajectory_length

# 0-based driven axes. Window endpoints are zero, in ms after launch.
WINDOWS = (
    (0, 36, (9, 10, 11, 12), (8, 6, 10, 12)),
    (20, 52, (9, 10, 11, 12), (16, 12, 16, 18)),
    (4, 43, (0, 1, 3), (8, 4, 8)),
    (29, 85, (0, 1, 3), (16, 7, 16)),
)
AMPS = np.array([a for _, _, _, amps in WINDOWS for a in amps])
ZERO = (0.0,) * len(AMPS)
LENGTH = 86
ARMS = ("original", "punctual", "varied")
CONTACT = (
    "thumb_n_ms",
    "index_n_ms",
    "middle_n_ms",
    "index_first_ms",
    "middle_first_ms",
)


@lru_cache(maxsize=256)
def pulse(params):
    x = np.asarray(params, dtype=float)
    if x.shape != AMPS.shape or not np.isfinite(x).all() or (abs(x) > 2 * AMPS).any():
        raise ValueError("invalid correction")
    y = np.zeros((LENGTH, 22))
    start = 0
    for lo, hi, axes, _ in WINDOWS:
        # Angles are stored in mrad, commands in radians.
        w = np.sin(np.pi * np.arange(1, hi - lo) / (hi - lo)) ** 2
        y[lo + 1 : hi, axes] += 0.001 * w[:, None] * x[start : start + len(axes)]
        start += len(axes)
    # Only these axes can change. Their unmodified targets are identical for
    # all seven index settings and for any return trajectory after launch.
    affected = np.flatnonzero(y.any(axis=0))
    original = held_target(100, 0)[-1040 : -1040 + LENGTH]
    z = integers(original + y).astype(np.int64)[:, affected]
    low, high, _, change = limits()
    if (
        (z < low[affected]).any()
        or (z > high[affected]).any()
        or (np.abs(np.diff(z, axis=0)) > change[affected]).any()
    ):
        raise ValueError("outside the original command envelope")
    assert not y[[0, -1]].any() and not y[:, 6].any()
    y.flags.writeable = False
    return y


def correct(targets, params):
    z = targets.copy()
    z[-1040 : -1040 + LENGTH] += pulse(tuple(params))
    return z


def contacts(a):
    """Independent diagnostics, never input. Normal force is not torque."""
    sub = a.sub
    s = a.f.s[a.launch * sub : (a.launch + 70) * sub, 61:64]
    times = []
    for v in s.T[1:]:
        contact = np.flatnonzero(v > 0.005)
        times.append(contact[0] / sub if len(contact) else np.nan)
    return np.r_[s.sum(0) / sub, times]


class Signal(Held):
    target_at = staticmethod(held_target)

    def reset_at(self, w):
        self.program = self.finger = -1
        if not self.release(w):
            return False
        m = frozen(ROOM)
        p, _ = decide(m, "options", self.x)
        self.handoff(parameters(m, p, self.x))
        self.program = p
        self.finger = finish(m, p, self.x, self.late)
        if not self.transition[0]:
            return False
        # Apply the adjustment before the same integer encoding as in Rust.
        self.chosen = strike(self.target, self.finger)
        np.testing.assert_array_equal(
            integers(self.chosen) / SCALE, self.options[self.finger]
        )
        return True

    def compare(self, w, candidates, *, details=False):
        shape = (len(candidates), len(STEPS))
        grid = np.full((*shape, len(EFFECTS)), np.nan)
        grid[..., 0] = 0
        touch = np.full((*shape, len(CONTACT)), np.nan) if details else None
        if self.reset_at(w):
            for i, params in enumerate(candidates):
                self.options[self.finger] = (
                    integers(correct(self.chosen, params)) / SCALE
                )
                for j, delta in enumerate(STEPS):
                    r, path = self.run(self.finger, delta, keep=True)
                    r["ok"] *= self.extended
                    r["travel"] = trajectory_length(path["q"][self.r * self.sub :])
                    grid[i, j] = [r[key] for key in EFFECTS]
                    if details:
                        touch[i, j] = contacts(self)
        result = {"grid": grid}
        if details:
            result.update(
                contacts=touch,
                hold=self.hold,
                x=self.x if self.program >= 0 else np.full(90, np.nan),
                late=self.late if self.program >= 0 else np.full(179, np.nan),
                pad=tuple(
                    self.f.sensor.pad[self.r : self.r + int(self.hold[6]) + 1, 1:].min(
                        axis=0
                    )
                ),
                hand=self.transition
                if self.program >= 0
                else np.full(len(HANDOFF), np.nan),
                picks=(self.program, self.finger),
            )
        return result
