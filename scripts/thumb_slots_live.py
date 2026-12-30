"""Live branch check: the hand nominates first. Only the supervisor picks a tick."""

import argparse
import csv
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from thumb_defer_fit import sha
from thumb_defer_live import HeldPort, execute
from thumb_defer_policy import EARLY, FULL
from thumb_defer_render import shared_pool
from thumb_defer_sim import data, evidence
from thumb_defer_source import ROOM, camera
from thumb_relook_audit import rows
from thumb_relook_grasp import H
from thumb_room_census import SUBSTEPS
from thumb_room_live import digest
from thumb_room_policy import frozen
from thumb_room_sim import STEPS
from thumb_signal_live import SAMPLE, External
from thumb_signal_trials import DEST, pairs
from thumb_slots_fit import SLOTS, load, propose

TRIALS = [(side, speed) for side in ("early", "late") for speed in STEPS] + [
    ("absent", 0)
]


class Appointment:
    """The upper layer can choose either nominated slot or withhold the cue."""

    def __init__(self, side):
        if side not in ("early", "late", "absent"):
            raise ValueError("invalid cue condition")
        self.side = side
        self.sent = self.when = None

    def register(self, t, options):
        if self.sent is not None or t != EARLY or options not in SLOTS:
            raise ValueError("repeated, invalid or late proposal")
        self.sent = t
        if self.side != "absent":
            self.when = options[int(self.side == "late")]

    def now(self, t):
        if self.sent != EARLY or t < 0 or t > FULL:
            raise ValueError("cue outside the reserved interval")
        return self.when == t


class Suggest(External):
    def __init__(self, model, register, observe):
        super().__init__(observe)
        self.model, self.register = model, register
        self.selected = self.ratings = self.inputs = None

    def tick(self, s, t, d):
        dt = t - s.reply - H
        if dt == EARLY:
            self.inputs = evidence(s, np.r_[s.first, s.choice], s.reply, t)
            pick, self.ratings = propose(self.model, self.inputs)
            self.selected = int(pick)
            self.register(dt, SLOTS[self.selected])
        super().tick(s, t, d)


def run(c, model, side, delta):
    scheduler = Appointment(side)
    hand = HeldPort(c, frozen(ROOM), "options", revision=501)
    signal = Suggest(model, scheduler.register, scheduler.now)
    hand.intercept = signal
    row = execute(c, hand, "original", delta)
    assert scheduler.sent == EARLY and row["wait"] in (None, scheduler.when)
    return row | {
        "condition": side,
        "proposed_at": scheduler.sent,
        "proposal": signal.selected,
        "preview": digest(signal.inputs),
        "ratings": digest(signal.ratings),
        "planned_cue": scheduler.when,
    }


@lru_cache
def version(folder):
    return sha(folder / "offer.json")


def job(work):
    folder, c, side, delta = work
    camera()
    return run(c, load(folder), side, delta) | {"offer": version(folder)}


def tasks(folder):
    items = pairs(folder)
    for sub in SUBSTEPS:
        use = [c for c, _ in items if c[3] == sub][:SAMPLE]
        if len(use) != SAMPLE:
            raise ValueError("insufficient starts")
        for c in use:
            for side, delta in TRIALS:
                yield folder, c, side, delta


def order(work, row):
    folder, c, side, delta = work
    fields = ("seed", "sub", "condition", "delta", "offer")
    expected = (c[0], c[3], side, delta, version(folder))
    if tuple(str(row[k]) for k in fields) != tuple(map(str, expected)):
        raise ValueError("mismatched order or weights")


def collect(folder, workers):
    todo = list(tasks(folder))
    path = folder / "slot_live.csv"
    old = rows(folder, path.name) if path.exists() else []
    for i, row in enumerate(old):
        order(todo[i], row)
    with shared_pool(workers) as pool, path.open("a") as out:
        writer = None
        for i, row in enumerate(
            pool.map(job, todo[len(old) :], buffersize=3 * workers), len(old)
        ):
            order(todo[i], row)
            if writer is None:
                writer = csv.DictWriter(out, list(row), lineterminator="\n")
                if not out.tell():
                    writer.writeheader()
            writer.writerow(row)
            out.flush()
            if (i + 1) % 28 == 0:
                print("slot replay", i + 1, len(todo), flush=True)


def verify(folder, d):
    paired = {
        tuple(int(r[k]) for k in ("seed", "sub", "cue", "delta")): r
        for r in rows(folder, "live.csv")
        if r["profile"] == "original"
    }
    model = load(folder)
    idx = {(s, a): i for i, (s, a) in enumerate(zip(d["seed"], d["sub"], strict=True))}
    live = rows(folder, "slot_live.csv")
    count = absent = 0
    for work, row in zip(tasks(folder), live, strict=True):
        order(work, row)
        _, c, side, delta = work
        i = idx[c[0], c[3]]
        early = d["preview"][i, 0]
        pick, scores = propose(model, early)
        assert int(row["proposed_at"]) == EARLY and int(row["proposal"]) == pick
        assert row["ratings"] == digest(scores) and row["preview"] == digest(early)
        if side == "absent":
            assert row["planned_cue"] == row["wait"] == ""
            assert row["status"] == "no_signal" and row["ok"] == "0"
            assert int(row["writes"]) == int(row["r"]) + FULL
            assert json.loads(row["trace"]) == [[t, 0] for t in range(FULL + 1)]
            absent += 1
        else:
            expected = SLOTS[pick][int(side == "late")]
            assert int(row["planned_cue"]) == expected
            original = paired[c[0], c[3], expected, delta]
            for key in original.keys() & row.keys():
                if row[key] != original[key]:
                    raise ValueError(("different physical response", c, key))
            count += 1
    assert count == 6 * absent == 6 * SAMPLE * len(SUBSTEPS)
    return {
        "same_as_external": count,
        "no_signal": absent,
        "writes": sum(int(row["writes"]) for row in live),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path, nargs="?", default=DEST)
    p.add_argument("--jobs", type=int, default=3)
    a = p.parse_args()
    collect(a.folder, a.jobs)
    if (a.folder / "cues.npz").is_file() and (a.folder / "live.csv").is_file():
        print(verify(a.folder, data(a.folder / "cues.npz")))
