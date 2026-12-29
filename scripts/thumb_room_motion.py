"""A handoff between a 70 ms thumb motion and the existing seven index strikes.

This module specifies joint references only. It has no access to object state.
Times are relative to the start of the second release, angles in mrad.
"""

from functools import lru_cache

import numpy as np
from thumb_pause import RETURN
from thumb_relook_actions import BANK
from thumb_relook_data import EARLY, LATENCY
from thumb_relook_return import UNIVERSAL, regrip

BEGIN = EARLY + LATENCY
LENGTH = RETURN - BEGIN
SHIFTS = tuple(b[2] for b in BANK[1:8])
ZERO = (0.0,) * 15
N = SHIFTS.index(0)


def old(action):
    """Represent the previously selected controller in the same action space."""
    if action not in range(len(BANK)):
        raise ValueError("unknown previous action")
    kind, axis, shift = BANK[action]
    p = list(ZERO)
    if kind == "thumb":
        p[axis] = shift
    return tuple(p), SHIFTS.index(shift) if kind == "flick" else N


@lru_cache
def adjustment(params):
    """Two smooth lobes and a shorter terminal pulse, all zero at the boundary."""
    if len(params) != 15 or not np.isfinite(params).all() or max(map(abs, params)) > 50:
        raise ValueError("expected three finite amplitudes per thumb axis")
    x = np.array(params).reshape(3, 5) * 0.001
    t = np.arange(LENGTH) / LENGTH
    w = np.maximum(0, np.arange(LENGTH) - (LENGTH - 26)) / 26
    y = (
        np.sin(2 * np.pi * t)[:, None] * x[0]
        + np.sin(np.pi * t)[:, None] ** 2 * x[1]
        + np.sin(np.pi * w)[:, None] ** 2 * x[2]
    )
    y.flags.writeable = False
    return y


def prepare(z, params):
    out = z.copy()
    launch = len(z) - 1040
    out[launch - LENGTH : launch, :5] += adjustment(tuple(params))
    return out


def strike(z, finger):
    if finger not in range(len(SHIFTS)):
        raise ValueError("unknown strike")
    out = z.copy()
    out[-1040:-1007, 6] += SHIFTS[finger] * 0.001
    return out


def path(delay, params, finger):
    base = regrip(delay, UNIVERSAL)
    return strike(prepare(base, params), finger)


@lru_cache(maxsize=1024)
def valid(params):
    # Keep the *previous* Rust command bounds. No new limit is learned.
    from thumb_relook_rust import integers, limits

    lo, hi, _, step = limits()
    # Only this window changes. Confirm the last step into the original strike.
    u = integers(path(100, params, N)[-1040 - LENGTH - 1 : -1039, :5]).astype(np.int64)
    return bool(
        (u >= lo[:5]).all()
        and (u <= hi[:5]).all()
        and (np.abs(np.diff(u, axis=0)) <= step[:5]).all()
    )
