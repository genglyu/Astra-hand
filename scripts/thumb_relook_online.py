"""Causal Python/MuJoCo replay. No saved state or action labels are used to control the hand."""

import argparse
import csv
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from thumb_pause import BASE, DECIDE, PHOTO, RETURN, plan, prepare, reference
from thumb_pause_data import SHIFTS, Local, grade, trial, visual, write_csv
from thumb_pause_fit import advise, frame, gate
from thumb_pause_online import Veto, ready
from thumb_relook_actions import BANK, apply
from thumb_relook_data import EARLY, LATE, LATENCY, jobs, local, pool, prior, released
from thumb_relook_early import URGENT, input_at
from thumb_relook_fit import decide, feature, infer, query
from thumb_relook_grasp import H, T, check, eligible, regrip, supported
from thumb_relook_return import UNIVERSAL


@lru_cache
def learned(folder):
    return json.loads((folder / "policy.json").read_text())


class Controller(Local):
    sense_until = 1000

    def __init__(self, case, model, commands, lag=LATENCY):
        seed, group, mode, sub, self.delay, self.eta = case
        super().__init__(seed, mode, sub, group == "mix")
        self.model = model
        self.commands = commands
        self.lag = lag
        self.hold = self.stamp = self.asked = self.action = 0
        self.first = self.image = self.choice = None
        self.risk = self.local_value = None
        self.again = self.used = False
        self.views = True
        self.capture_supplement = True
        self.review = None
        self.cue = None
        self.flick_only = None
        self.diagnostic = False
        self.force_late = False

    def install(self, z, t):
        # The caller allocated the recorded trial length. Only write what is
        # determined now. Readback is confined to the already applied prefix.
        np.testing.assert_array_equal(z[:t], self.commands[:t])
        self.commands[t : len(z)] = z[t:]
        self.base = z
        self.launch = len(z) - 1040

    def update(self, t, img=None):
        self.action = decide(
            self.skill,
            self.summary,
            self.first,
            self.choice,
            self.stamp if img is not None else 0,
            img,
            strike_only=t > self.start + EARLY + LATENCY,
        )
        self.install(apply(self.base, BANK[self.action], self.start), t)

    def forecast(self, sig):
        if self.cue is not None:
            self.risk, self.again, request = self.cue.assess(sig)
            return request
        self.risk = infer(self.model["risk"]["combined"], np.r_[sig, self.first])[0]
        self.again = bool(eligible(self.first) and self.risk > self.model["cutoff"])
        return (
            self.review is not None
            and eligible(self.first)
            and self.review(sig, self.first, self.risk)
        )

    def on_release(self, t):
        self.summary = local(self, self.start)
        if self.flick_only is not None or self.cue is not None:
            if self.flick_only is not None:
                self.action = self.flick_only(
                    self.summary,
                    self.again,
                    self.first,
                    frame(self.image) if self.used else None,
                )
            else:
                self.action = self.cue.flick(self.summary, self.again)
            self.install(apply(self.base, BANK[self.action], self.start), t)
            return
        self.skill = self.model["return" if self.again else "normal"]
        x = feature(self.summary, self.first, self.choice)
        self.local_value = infer(self.skill["heads"][0], x).max()
        if self.force_late:
            self.stamp = LATE
        elif self.views and not self.asked:
            self.stamp = query(self.skill, x)
        else:
            self.stamp = 0
        if not self.stamp:
            self.update(t)

    def __call__(self, t, m, d):
        super().__call__(t, m, d)
        if t < DECIDE:
            return
        if t == DECIDE:
            self.hold = gate(prior(), self.early(self.eta))
            if self.cue is not None and not self.hold:
                raise ValueError("the external cue applies only to a delegated hold")
            self.photo = PHOTO if self.hold else DECIDE
            self.reply = self.photo + self.delay
            self.start = self.reply
            self.launch = self.reply + RETURN if self.hold else max(110, self.reply)
            self.commands[t:] = BASE[0]
            if self.hold:
                self.commands[t:PHOTO] = prepare(60)[t:PHOTO]
                self.commands[PHOTO:] = self.commands[PHOTO - 1]
        if (
            self.hold
            and self.photo <= t <= self.reply
            and self.pad[t, 1:].min() <= 0.02
        ):
            raise Veto("grip")
        if t == self.photo and self.cue is None:
            self.first = visual(d.qpos.copy(), self.seed + 11000000)
        if t == self.reply:
            if self.cue is None:
                if self.first[0] is None:
                    raise Veto("image")
                self.first = frame(self.first)
                self.choice = (
                    0
                    if self.flick_only is not None
                    else advise(prior(), self.hold, self.first)
                )
            else:
                # An external release cue conveys time only. No image or target correction.
                self.choice = 0
            self.install(plan(self.hold, self.delay, SHIFTS[self.choice]), t)
        if self.hold and (self.model is not None or self.cue is not None):
            if t == self.reply + URGENT and ready(self.pad[t - 4 : t + 1]):
                sig = input_at(self, self.reply)
                if self.forecast(sig):
                    self.image = visual(d.qpos.copy(), self.seed + 14000000)
                    self.asked = 1
                    self.diagnostic = True
            if (
                self.diagnostic
                and t == self.reply + T
                and self.lag <= LATENCY
                and self.image[0] is not None
            ):
                self.used = True
                a = frame(self.image)
                sig = input_at(self, self.reply)
                if self.cue is not None:
                    self.again = self.cue.resolve(sig, a)
                else:
                    x = np.r_[sig, self.first, a, a - self.first]
                    self.again = bool(
                        infer(self.model["risk"]["extra"], x)[0] > self.model["cutoff"]
                    )
            if self.again and t == self.reply + T:
                self.start = self.reply + H
                self.install(regrip(self.delay, UNIVERSAL), t)
            if (
                self.again
                and t == self.reply + H
                and not supported(self.pad, self.reply)
            ):
                raise Veto("second_grip")
            if t == self.start + EARLY and released(self.pad, self.start):
                self.on_release(t)
            if self.stamp and self.capture_supplement and t == self.start + self.stamp:
                offset = 12 if self.stamp == EARLY else 13
                self.image = visual(d.qpos.copy(), self.seed + offset * 1000000)
                self.asked = 1
            if self.stamp and t == self.start + self.stamp + LATENCY:
                if (
                    self.lag <= LATENCY
                    and self.image is not None
                    and self.image[0] is not None
                ):
                    self.used = True
                    self.update(t, frame(self.image))
                else:
                    self.update(t)
        if t == self.launch and not ready(self.pad[t - 4 : t + 1]):
            raise Veto("support")


def replay(job, keep=False, *, previous=False, lag=LATENCY, verify=True):
    folder, case, expected = job
    seed, group, _mode, sub, delay, _eta = case
    hold = int(expected["hold"])
    launch = (
        (PHOTO + delay + RETURN if hold else max(110, DECIDE + delay))
        if previous
        else int(expected["launch"])
    )
    z = np.empty((launch + 1040, 22))
    z[:DECIDE] = reference()[:DECIDE]
    sensor = Controller(case, None if previous else learned(folder), z, lag)
    sides = np.zeros((len(z) * sub, 2))
    trace = None
    outcome = {}
    status = "launched"
    try:
        r, trace = trial(
            ("refined", group, seed, sub, -1),
            True,
            targets=z,
            servo=sensor,
            prefix_ms=launch - 110,
            sides=sides,
        )
        outcome = grade(case, hold, SHIFTS[sensor.choice], r, trace, sensor, sides)
        if sensor.again:
            check(outcome, trace, sides, sensor, sensor.reply, sub)
    except Veto as v:
        status = str(v)
    assert hold == sensor.hold and sensor.launch == launch
    row = {
        "seed": seed,
        "sub": sub,
        "status": status,
        "launch": launch,
        "hold": hold,
        "first": int(sensor.first is not None),
        "risk": None if sensor.risk is None else round(sensor.risk, 6),
        "regrip": int(sensor.again),
        "score": None if sensor.local_value is None else round(sensor.local_value, 6),
        "stamp": sensor.stamp,
        "extra": sensor.asked,
        "used": int(sensor.used),
        "action": sensor.action,
        "clamped": outcome.get("clamped"),
        "restored": outcome.get("restored"),
        "safe": outcome.get("safe"),
        "ok": outcome.get("ok", 0),
    }
    for label, obs in [("first", sensor.first), ("extra", sensor.image)]:
        for j, k in enumerate(["x", "y", "angle", "width"]):
            row[label + "_" + k] = None if obs is None else obs[j]
    if verify and not previous and lag == LATENCY:
        if row["status"] != expected["status"]:
            raise ValueError((case, row, expected))
        for k in ("stamp", "action", "used", "regrip", "ok"):
            assert row[k] == int(expected[k]), (case, k, row, expected)
        if trace is not None:
            for k in (
                "ready",
                "restored",
                "passed",
                "turn",
                "solo",
                "stable",
                "safe",
                "degrees",
                "coast_deg",
                "depth_mm",
                "speed_ratio",
            ):
                assert outcome[k] == float(expected[k]), (
                    case,
                    k,
                    outcome[k],
                    expected[k],
                )
    return (row, trace, sensor) if keep else row


def work(folder, split):
    with (folder / f"{split}_decisions.csv").open() as f:
        for case, r in zip(jobs(split), csv.DictReader(f), strict=True):
            assert case[0] == int(r["seed"]) and case[3] == int(r["sub"])
            yield folder, case, r


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("splits", nargs="+")
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    with pool(a.jobs) as w:
        for s in a.splits:
            rows = []
            for i, r in enumerate(w.map(replay, work(a.folder, s))):
                rows.append(r)
                if i % 80 == 0:
                    print(s, i, flush=True)
            write_csv(a.folder / f"{s}_online.csv", rows)
            print(s, len(rows), sum(r["ok"] for r in rows), flush=True)
