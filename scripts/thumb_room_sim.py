"""Offline counterfactuals for a regrip. Neither training labels nor the injected
velocity change are part of the live policy's interface.
"""

import json
from copy import copy

import hand
import numpy as np
from thumb_pause import PHOTO
from thumb_pause_online import ready
from thumb_relook_data import REPORT, local, released
from thumb_relook_fast import Fork
from thumb_relook_fit import feature
from thumb_relook_grasp import H, check, regrip, supported
from thumb_relook_pair import observed
from thumb_relook_reflex import LEAD, feedback
from thumb_relook_return import UNIVERSAL
from thumb_relook_rust import SCALE, integers
from thumb_room_motion import LENGTH, SHIFTS, old, prepare, strike, valid

STEPS = (0, -1, 1)
FINGERS = tuple(range(len(SHIFTS)))
DENSE = STEPS + (-0.75, -0.5, -0.25, 0.25, 0.5, 0.75)
EFFECTS = (
    "ok",
    "safe",
    "turn",
    "solo",
    "stable",
    "degrees",
    "coast_deg",
    "depth_mm",
    "speed_ratio",
    "travel",
)
HANDOFF = (
    "ready",
    "restored",
    "dist_mm",
    "tilt_deg",
    "error_mrad",
    "x",
    "y",
    "z",
    "ay",
    "az",
    "vx",
    "vy",
    "vz",
    "wx",
    "wy",
    "wz",
    "travel",
    "target_travel",
    "min_n",
    "max_n",
)


def earlier(stage):
    return [(c, r) for c, r in observed(REPORT, stage) if c[3] <= 2]


def trajectory_length(q):
    return np.abs(np.diff(q[:, :22], axis=0)).sum()


def readout(st, sensor, sub, end):
    """Same 1 kHz quantizer and sensor delay as the online encoder and pads."""
    a = st[sub - 1 : sub * end : sub]
    sl = slice(1, end + 1)
    sensor.pad[sl] = np.round(np.clip(sensor.jitter[sl] + a[:, 65:68], 0, 20), 3)
    sensor.encoder[sl] = np.rint((a[:, :22] * 1e6 + sensor.error[sl]) / 100) * 100


def report(st, launch, sub, command, sensor):
    """State for scoring the handoff only. None of this is input to selection."""
    from thumb_pause import BASE

    i = launch * sub
    a = st[i - 1]
    q, v = a[:29], a[29:57]
    axis = hand.axis(q[25:29])
    dist = np.linalg.norm(q[22:25] * 1e3 - [70.19, 15.37, 135.095])
    tilt = np.degrees(np.arccos(np.clip(axis[0], -1, 1)))
    err = abs(q[:13] - BASE[0, :13]).max() * 1000
    contact = st[i - 5 * sub : i]
    restored = int(
        err < 25
        and dist < 2
        and tilt < 3
        and contact[:, 61].min() > 0.005
        and contact[:, 62:64].max() < 0.005
    )
    run = st[(launch - LENGTH) * sub - 1 : i]
    return np.r_[
        int(ready(sensor.pad[launch - 4 : launch + 1])),
        restored,
        dist,
        tilt,
        err,
        q[22:25] * 1e3,
        axis[1:],
        v[22:25] * 1e3,
        v[25:],
        trajectory_length(run),
        trajectory_length(command[launch - LENGTH - 1 : launch + 1]),
        run[1:, 61].min(),
        run[1:, 61].max(),
    ]


class Start:
    """Reuse the same MuJoCo prefix through the last shared control interval."""

    def __init__(self, case, record):
        self.case = case
        self.record = record
        self.sub = case[3]
        self.reply = PHOTO + case[4]
        self.action = int(record["action"])
        self.raw = regrip(case[4], UNIVERSAL)
        self.launch = len(self.raw) - 1040
        self.begin = self.launch - LENGTH
        f = self.f = Fork(case, integers(self.raw) / SCALE, self.begin)
        self.initial = f.d
        self.before = f.pre
        s = f.sensor
        readout(f.s, s, self.sub, self.begin)
        assert released(s.pad, self.reply + H)
        assert supported(s.pad, self.reply)

        # A good tactile report does not prove physical support. Retain failures.
        def retained(first, end):
            i, j = first * self.sub, end * self.sub
            return f.s[i:j, 62:64].min() > 0.005 and (
                np.linalg.norm(np.ptp(f.s[i - 1 : j, 22:25], axis=0)) * 1000 < 1
            )

        self.history = bool(
            retained(PHOTO, self.reply)
            and retained(self.reply + H - 25, self.reply + H)
        )
        self.x = np.array(json.loads(record["x"]))
        assert self.x.shape == (90,) and self.x[-16:].argmax() == self.action
        # The original image and advice are supplied by the recorded run.
        # Every non-visual channel is independently regenerated here.
        x = feature(local(s, self.reply + H), self.x[-21:-17], self.x[-17])
        np.testing.assert_array_equal(x, self.x[:-16])
        self.old_params, self.old_finger = old(self.action)

    def handoff(self, params, *, pose_only=False):
        params = tuple(params)
        if not valid(params):
            raise ValueError("preparation outside unchanged command envelope")
        f = self.f
        self.target = prepare(self.raw, params)
        cmd = integers(self.target) / SCALE
        assert np.array_equal(self.before, cmd[: self.begin])
        f.d = copy(self.initial)
        f.run(f.d, cmd, self.begin, self.launch)
        f.tick, f.pre = self.launch, cmd[: self.launch]
        readout(f.s, f.sensor, self.sub, self.launch)
        self.v0 = float(f.d.qvel[23])
        self.transition = report(f.s, self.launch, self.sub, cmd, f.sensor)
        if pose_only:
            self.options = None
            return self.transition
        now = self.launch - LEAD
        self.late = feedback(f.sensor.encoder[: now + 1], f.sensor.pad[: now + 1], now)
        self.options = [integers(strike(self.target, i)) / SCALE for i in range(7)]
        return self.transition

    def run(self, finger, delta, keep=False):
        f = self.f
        f.d.qvel[23] = self.v0 + delta / 1000
        r, tr, sides = f.evaluate(self.options[finger], True, 0, True)
        check(r, tr, sides, f.sensor, self.reply, self.sub)
        assert r["sensed"] and r["contact_ok"]
        assert bool(r["again"] and r["clamped"]) == self.history
        assert (r["ready"], r["restored"]) == tuple(self.transition[:2])
        r["travel"] = trajectory_length(tr["q"][self.begin * self.sub :])
        if keep:
            return r, tr
        if not r["ready"]:
            return np.r_[0.0, np.full(len(EFFECTS) - 1, np.nan)]
        return np.array([r[k] for k in EFFECTS])

    def grid(self, params, offsets=STEPS, fingers=FINGERS):
        transition = self.handoff(params)
        if transition[0]:
            grid = np.array([[self.run(i, d) for d in offsets] for i in fingers])
        else:
            grid = np.full((len(fingers), len(offsets), len(EFFECTS)), np.nan)
            grid[:, :, 0] = 0
        return transition, self.late, grid
