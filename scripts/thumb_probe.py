"""Local onset calibration, launch choices and tactile expectations. No simulator inputs."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from thumb_timing import evaluate
from thumb_timing_data import targets

MODEL = Path(__file__).resolve().parents[1] / "controls/thumb_probe.npz"
# Index adduction target reduction (urad), first retraction tick, fraction per early tick.
PULSES = (
    (0, 143, 0),
    (200, 142, 0.001),
    (400, 142, 0.004),
    (50, 141, 0.002),
    (80, 142, 0.002),
    (300, 141, 0.001),
)
CATCHES = (1, 3, 104, 112)


@lru_cache
def command(pulse, probe=True):
    u = targets(112).copy()
    if probe:
        u[20:80, 4] += np.rint(4e6 * np.sin(np.arange(60) * np.pi / 30)).astype(
            np.int32
        )
    change, start, f = PULSES[pulse]
    u[110:143, 6] -= change * 1000
    u[start:143, 6] += round(f * (int(u[143, 6]) - int(u[142, 6])))
    return u


class Estimate:
    def __init__(self, ref):
        self.ref = ref
        self.delta = np.zeros_like(ref)
        self.trim = np.zeros(22)
        self.force = np.zeros(371)

    def read(self, t, enc, pad):
        if t <= 370:
            self.force[t] = pad
        if t < 110:
            self.delta[t] = enc - self.ref[t]
            self.trim = np.clip(self.delta[max(0, t - 11) : t + 1].mean(0), -1000, 1000)

    def pre(self):
        f = self.force
        q = self.delta[:110, :13]
        return np.r_[
            f[40:91].mean(),
            f[40:91].std(),
            f[4:20].max(),
            np.argmax(f[1:20]),
            q[:12].mean(0),
            q[98:110].mean(0),
            q[80:110].mean(0) - q[:30].mean(0),
        ]


SLOTS = (90, 180, 220, 280, 310, 330, 350, 360)


def choose_pulse(tree, x):
    return int(np.argmax(evaluate(tree, x.astype(np.float32))))


def alarm(t, z):
    if t == 90:
        return abs(z[40:91].mean() - 0.13734) > 0.0013 or z[81:91].mean() < 0.08
    if t == 180 and z[140:161].max() > 8:
        return True
    return not 0.07 <= z[t - 19 : t + 1].mean() <= 0.24


def evidence(q, pad, t):
    """Feature columns end at t, including when a longer array is supplied during fitting."""

    def mean(end):
        return q[:, end - 19 : end + 1].mean(1)

    return np.column_stack(
        (
            mean(70),
            mean(t),
            mean(t) - mean(t - 20),
            pad[:, 40:91].mean(1),
            pad[:, 4:20].max(1),
            pad[:, t - 19 : t + 1].mean(1),
            pad[:, t - 19 : t + 1].max(1),
        )
    ).astype(np.float32)


def review(t, force, obs, recheck=False):
    """A supervisor decides whether to permit launch or switch interception strategy."""
    if t == 90:
        supported = 0.12 <= force[81:101].mean() <= 0.155
        centered = (
            obs is not None
            and abs(obs[0] - 310) < 9
            and abs(obs[1] - 244) < 9
            and abs((obs[2] + 90) % 180 - 90) < 6
            and 90 <= obs[3] <= 112
        )
        if recheck and centered and not supported:
            return "support.recheck"
        return "launch.checked" if supported and centered else "hold.replan"
    return (
        "catch.visual" if obs is not None and 80 <= obs[3] <= 115 else "catch.fallback"
    )


@lru_cache
def model():
    with np.load(MODEL, allow_pickle=False) as f:
        return dict(f)
