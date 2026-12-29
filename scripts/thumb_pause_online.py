"""Replay the frozen policy inside MuJoCo. Veto ends an attempt without a recovery claim."""

import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from thumb_pause import BASE, DECIDE, PHOTO, RETURN, plan, prepare, reference
from thumb_pause_data import SHIFTS, Local, cases, grade, trial, visual, write_csv
from thumb_pause_fit import advise, gate


class Veto(Exception):
    pass


def ready(pads):
    return pads[:, 0].min() > 0.05 and pads[:, 1:].max() < 0.02


class Online(Local):
    def __init__(self, case, model, commands):
        seed, group, mode, sub, self.delay, self.eta = case
        super().__init__(seed, mode, sub, group == "mix")
        self.model = model
        self.commands = commands
        self.hold = None
        self.pixel = None
        self.shift = None

    def __call__(self, t, m, d):
        super().__call__(t, m, d)
        if t < DECIDE:
            return
        if t == DECIDE:
            self.hold = gate(self.model, self.early(self.eta))
            self.photo = PHOTO if self.hold else DECIDE
            self.commands[t:] = BASE[0]
            if self.hold:
                self.commands[t:PHOTO] = prepare(60)[t:PHOTO]
                self.commands[PHOTO:] = self.commands[PHOTO - 1]
            self.reply = self.photo + self.delay
            self.launch = self.reply + RETURN if self.hold else max(110, self.reply)
        if (
            self.hold
            and self.photo <= t <= self.reply
            and self.pad[t, 1:].min() <= 0.02
        ):
            raise Veto("grip")
        if t == self.photo:
            self.pixel = visual(d.qpos.copy(), self.seed + 11000000)
        if t == self.reply:
            if self.pixel[0] is None:
                raise Veto("image")
            self.shift = SHIFTS[advise(self.model, self.hold, self.pixel)]
            z = plan(self.hold, self.delay, self.shift)
            np.testing.assert_array_equal(z[:t], self.commands[:t])
            self.commands[t:] = z[t:]
        if t == self.launch and not ready(self.pad[t - 4 : t + 1]):
            raise Veto("support")


def replay(job, keep=False):
    case, model, record = job
    seed, group, _mode, sub, delay, eta = case
    # Allocate the archived horizon. The gate has no access to this buffer.
    launch = int(record["launch"])
    z = np.empty((launch + 1040, 22))
    z[:DECIDE] = reference()[:DECIDE]
    sensor = Online(case, model, z)
    status = "launched"
    trace = None
    sides = np.zeros((len(z) * sub, 2))
    ok = 0
    try:
        r, trace = trial(
            ("refined", group, seed, sub, -1),
            True,
            targets=z,
            sides=sides,
            servo=sensor,
            prefix_ms=launch - 110,
        )
        result = grade(case, sensor.hold, sensor.shift, r, trace, sensor, sides)
        ok = result["ok"]
        for k in ("ok", "clamped", "contact_ok", "restored", "ready", "passed"):
            assert result[k] == int(record[k])
    except Veto as reason:
        status = str(reason)
        assert not int(record["ok"])
    assert sensor.hold == int(record["hold"]) and sensor.launch == launch
    if sensor.shift is not None:
        assert sensor.shift == float(record["shift"])
    row = {
        "seed": seed,
        "sub": sub,
        "delay": delay,
        "eta": eta,
        "hold": sensor.hold,
        "frame": int(sensor.pixel is not None),
        "status": status,
        "shift": sensor.shift,
        "ok": ok,
    }
    return (row, trace, sensor) if keep else row


def jobs(folder):
    policy = json.loads((folder / "policy.json").read_text())
    with (folder / "decisions.csv").open() as f:
        rows = {
            (int(r["seed"]), int(r["sub"])): r
            for r in csv.DictReader(f)
            if r["split"] in ("test", "shared") and r["policy"] == "full"
        }
    for split in ("test", "shared"):
        for sub in (1, 2):
            key = "shared" if split == "shared" else str(sub)
            for case in cases(split, sub):
                yield case, policy[key], rows[case[0], sub]


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    with ProcessPoolExecutor(4) as pool:
        write_csv(folder / "online.csv", list(pool.map(replay, jobs(folder))))
