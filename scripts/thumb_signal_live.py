"""Fresh Rust-controlled trials. A one-bit cue is delivered only on its own tick."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from thumb_defer_audit import same
from thumb_defer_fit import sha
from thumb_defer_live import HeldPort, execute
from thumb_defer_policy import FULL, Review, Setting
from thumb_defer_render import identical, shared_pool
from thumb_defer_sim import data, held_target
from thumb_defer_source import CLOCKS, ROOM, camera
from thumb_pause import PHOTO
from thumb_pause_online import Veto
from thumb_relook_audit import rows
from thumb_relook_grasp import H
from thumb_relook_rust import SCALE, integers
from thumb_room_census import SUBSTEPS
from thumb_room_live import digest
from thumb_room_motion import prepare, strike
from thumb_room_policy import frozen as previous
from thumb_room_policy import parameters
from thumb_room_sim import EFFECTS, STEPS
from thumb_signal_motion import ARMS, correct
from thumb_signal_trials import frozen, pairs

SAMPLE = 12


class External:
    def __init__(self, observe):
        self.observe = observe
        self.review = Review(None, Setting(gate="off", cap=FULL), 1)
        self.chosen = self.view = None
        self.readings = []

    def tick(self, s, t, d):
        r = s.reply + H
        if t < r:
            return
        a = self.review
        if a.closed:
            if t == s.start + 40 and s.x is None:
                raise Veto("release")
            return
        if t != s.start:
            raise ValueError("mismatched external clock")
        elapsed = t - r
        self.readings.append(s.pad[t, 1:].copy())
        if s.pad[t, 1:].min() <= 0.02:
            a.stop()
            raise Veto("extension")
        go = self.observe(elapsed)
        if type(go) is not bool:
            raise ValueError("only a current Boolean signal is valid")
        a.trace.append((elapsed, int(go)))
        if go:
            a.closed = True
            a.released = elapsed
            self.chosen = 0
        elif elapsed == FULL:
            a.stop()
            raise Veto("no_signal")
        else:
            # Commit only one more hold tick. Never read the scheduled delay.
            s.install(held_target(s.delay, elapsed + 1), t)
            s.start = t + 1


class Practiced(HeldPort):
    def __init__(self, c, name, params, observe):
        super().__init__(c, previous(ROOM), "options", revision=401 + ARMS.index(name))
        self.params = params
        self.intercept = External(observe)

    def __call__(self, t, m, d):
        before = self.finger
        super().__call__(t, m, d)
        if before is None and self.finger is not None:
            assert t == self.launch - 10
            self.install(correct(self.base, self.params), t + 1)


def run(c, name, params, observe, delta, keep=False):
    port = Practiced(c, name, params, observe)
    row, s, tr = execute(c, port, name, delta, keep=True)
    pad = np.array(s.intercept.readings).min(0)
    row.update(index_min=pad[0], middle_min=pad[1])
    if tr is not None:
        step = c[3]
        k = slice(s.launch * step, (s.launch + 70) * step)
        forces = np.c_[tr["load"][k, 0], tr["sides"][k]]
        stamps = []
        for series in forces.T[1:]:
            indices = np.flatnonzero(series > 0.005)
            stamps.append(indices[0] / step if len(indices) else np.nan)
        row["contact"] = digest(np.r_[forces.sum(0) / step, stamps])
    else:
        row["contact"] = ""
    row["first"] = digest(np.r_[s.first, s.choice])
    return (row, s, tr) if keep else row


def job(work):
    c, wait, name, params, delta, model = work
    camera()
    r = run(c, name, params, lambda t: t == wait, delta)
    return r | {"cue": wait, "model": model}


def tasks(folder, params, work):
    model = sha(folder / "pulse.json")
    for sub in SUBSTEPS:
        take = [c for c, _ in work if c[3] == sub][:SAMPLE]
        assert len(take) == SAMPLE
        for c in take:
            for t in CLOCKS:
                for name, p in zip(ARMS, params, strict=True):
                    for delta in STEPS:
                        yield c, t, name, p, delta, model


def order(work, row):
    c, wait, name, _, delta, model = work
    if [str(x) for x in (c[0], c[3], wait, name, delta, model)] != [
        str(row[k]) for k in ("seed", "sub", "cue", "profile", "delta", "model")
    ]:
        raise ValueError("wrong order or weights")


def verify_one(row, item, d, i, w, j, delta, params):
    c, original = item
    wms = CLOCKS[w]
    r = PHOTO + c[4] + H
    hold = d["hold"][i, w]
    hand = d["hand"][i, w]
    z = d["grid"][i, w, j, delta]
    x = d["x"][i, w]
    p, finger = d["picks"][i, w]
    if hold[0] <= 0.02:
        status, writes = "extension", r + int(hold[6])
    elif not hold[4]:
        status, writes = "release", r + wms + 40
    elif not hand[0]:
        status, writes = "support", r + wms + 120
    else:
        status, writes = "launched", r + wms + 1160
    launched = status == "launched"
    fields = {
        "r": r,
        "status": status,
        "writes": writes,
        "permit": 0,
        "arrived": None,
        "sent": None,
        "wait": None if status == "extension" else wms,
        "captured": 0,
        "used": 0,
        "method": None if status == "extension" else 0,
        "program": None if p < 0 else p,
        "finger": None if finger < 0 else finger,
        "first": digest(original),
        "early": digest(None if p < 0 else x),
        "late": digest(None if p < 0 else d["late"][i, w]),
        "frame": "",
        "min_n": hold[1] if launched else None,
        "span_mm": hold[2] if launched else None,
        "index_min": d["pad"][i, w, 0],
        "middle_min": d["pad"][i, w, 1],
        "restored": hand[1] if launched else None,
        "contact": digest(d["contacts"][i, w, j, delta]) if launched else "",
    }
    for key, value in fields.items():
        same(row[key], value)
    for key, value in zip(EFFECTS, z, strict=True):
        same(row[key], None if np.isnan(value) else value)
    expected = [[t, 0] for t in range(int(hold[6]))]
    if status != "extension":
        expected.append([wms, 1])
    assert json.loads(row["trace"]) == expected
    u = held_target(c[4], wms)
    if p >= 0:
        u = prepare(u, parameters(previous(ROOM), p, x))
        u = correct(strike(u, finger), params[j])
    same(row["output"], digest(integers(u[:writes]) / SCALE))
    assert writes <= 2000


def verify(folder, d, params, work):
    idx = {(c[0], c[3]): i for i, (c, _) in enumerate(work)}
    records = rows(folder, "live.csv")
    for task, row in zip(tasks(folder, params, work), records, strict=True):
        order(task, row)
        c, wait, name, _, delta, _ = task
        k = idx[c[0], c[3]]
        verify_one(
            row,
            work[k],
            d,
            k,
            CLOCKS.index(wait),
            ARMS.index(name),
            STEPS.index(delta),
            params,
        )
    return {
        "per_step": SAMPLE,
        "trials": len(records),
        "writes": sum(int(r["writes"]) for r in records),
    }


def collect(folder, n, recheck):
    params = frozen(folder)
    todo = list(tasks(folder, params, pairs(folder)))
    p = folder / "live.csv"
    old = rows(folder, p.name) if p.exists() else []
    for i, row in enumerate(old):
        order(todo[i], row)
    with shared_pool(n) as w, p.open("a") as out:
        if recheck:
            for row, result in zip(
                old, w.map(job, todo[: len(old)], buffersize=3 * n), strict=True
            ):
                identical(row, result)
        writer = None
        for i, r in enumerate(w.map(job, todo[len(old) :], buffersize=3 * n), len(old)):
            order(todo[i], r)
            if writer is None:
                writer = csv.DictWriter(out, list(r), lineterminator="\n")
                if not out.tell():
                    writer.writeheader()
            writer.writerow(r)
            out.flush()
            if i % 90 == 0 or i + 1 == len(todo):
                print("signal", i + 1, len(todo), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--recheck", action="store_true")
    a = p.parse_args()
    collect(a.folder, a.jobs, a.recheck)
    if (a.folder / "cues.npz").is_file():
        print(
            verify(
                a.folder, data(a.folder / "cues.npz"), frozen(a.folder), pairs(a.folder)
            )
        )
