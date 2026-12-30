"""Execute a permitted change of plan via the sole Rust writer from initial rest."""

import argparse
import csv
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import thumb_relook_online as online
from thumb_defer_audit import same
from thumb_defer_live import HeldPort, execute
from thumb_defer_policy import Review, Setting
from thumb_defer_sim import data, held_target
from thumb_defer_source import DEST, ROOM
from thumb_interrupt import DUE, LAGS, RESULTS, SAMPLE, cohort, read_prefix, retrace
from thumb_pause import PHOTO
from thumb_pause_online import Veto
from thumb_relook_audit import rows
from thumb_relook_data import pool
from thumb_relook_grasp import H
from thumb_relook_rust import SCALE, integers
from thumb_room_census import SUBSTEPS
from thumb_room_live import digest
from thumb_room_motion import prepare, strike
from thumb_room_policy import frozen, parameters
from thumb_room_sim import EFFECTS, STEPS

NAME = "interrupt_live.csv"


class Change:
    """Only a current signal changes the ordinary release sequence."""

    def __init__(self, receive):
        self.receive = receive
        self.review = Review(None, Setting(gate="off", cap=DUE), 1)
        self.chosen = self.view = self.lag = None
        self.at_arrival = None
        self.readings = []

    def tick(self, s, t, _d):
        r = s.reply + H
        elapsed = t - r
        if elapsed < 0:
            return
        a = self.review
        if a.closed:
            if t == s.start + 40 and s.x is None:
                raise Veto("release")
            return
        self.readings.append(s.pad[t, 1:].copy())
        if self.lag is None:
            change = self.receive(elapsed)
            if type(change) is not bool:
                raise ValueError("expected a Boolean change request")
            a.trace.append((elapsed, int(change)))
            if change:
                self.lag = elapsed
                self.at_arrival = read_prefix(s, r, elapsed)
                if s.pad[r - 24 : t + 1, 1:].min() <= 0.02:
                    raise Veto("decline")
                # The original first k setpoints have already been written.
                # Rejoin at R+20, without changing the resource or delegation.
                s.install(retrace(s.delay, elapsed), t)
                s.start = r + DUE
            elif elapsed == LAGS[-1]:
                # No new request arrived. All original actions remained in force.
                a.closed, a.released, self.chosen = True, 0, 0
            return
        if s.pad[t, 1:].min() <= 0.02:
            raise Veto("interrupted")
        if elapsed == DUE:
            a.closed, a.released, self.chosen = True, DUE, 0


def replay(job):
    (c, first), k, delta = job
    s = HeldPort(c, frozen(ROOM), "options", revision=601)
    s.intercept = Change(lambda now: now == k)
    with patch.object(online, "visual", return_value=first[:4]) as view:
        record = execute(c, s, "interrupt", delta)
        view.assert_called_once()
    assert s.choice == first[4] and k == s.intercept.lag
    return record | {
        "arrival": k,
        "first": digest(first),
        "prefix": s.intercept.at_arrival,
        "after": digest(s.output[s.start : s.writes])
        if record["status"] == "launched"
        else "",
    }


def probes(work):
    for sub in SUBSTEPS:
        items = [p for p in work if p[0][3] == sub][:SAMPLE]
        assert len(items) == SAMPLE
        for item in items:
            for k in (None, *LAGS):
                for delta in STEPS:
                    yield item, k, delta


def order(job, row):
    (c, first), k, delta = job
    for key, expected in (
        ("seed", c[0]),
        ("sub", c[3]),
        ("arrival", k),
        ("delta", delta),
        ("first", digest(first)),
        ("profile", "interrupt"),
    ):
        same(row[key], expected)


def verify_one(job, row, i, b, d, base):
    order(job, row)
    (c, _), k, delta = job
    r = PHOTO + c[4] + H
    check = range(LAGS[-1] + 1 if k is None else k + 1)
    assert json.loads(row["trace"]) == [[t, int(t == k)] for t in check]
    j = STEPS.index(delta)
    if k is None:
        h = d["hand"][base, 0, 0]
        p, finger = d["picks"][base, 0, 0]
        x, late = d["x"][base, 0], d["late"][base, 0, 0]
        score = d["grid"][base, 0, 0, j]
        assert p >= 0 and finger >= 0 and h[0] == 1
        cmd = prepare(held_target(c[4], 0), parameters(frozen(ROOM), p, x))
        q = integers(strike(cmd, finger)) / SCALE
        floor, span = d["hold"][base, 0, 1:3]
        count, status, elapsed = len(q), "launched", 0
        whole, after, prefix = digest(q), digest(q[r:]), ""
        early_receipt, late_receipt = digest(x), digest(late)
    else:
        p, finger = b["picks"][i, k]
        h = b["hand"][i, k]
        score = b["grid"][i, k, j]
        count = b["writes"][i, k]
        status = RESULTS[b["stage"][i, k]]
        elapsed = DUE if b["stage"][i, k] >= 2 else None
        floor, span = b["end_support"][i, k, :2]
        whole, after, prefix = (b[key][i, k] for key in ("output", "after", "prefix"))
        early_receipt, late_receipt = (b[key][i, k] for key in ("early", "late"))
    launched = status == "launched"
    fields = {
        "status": status,
        "r": r,
        "wait": elapsed,
        "writes": count,
        "permit": 0,
        "sent": None,
        "arrived": None,
        "method": 0 if elapsed is not None else None,
        "program": p if p >= 0 else None,
        "finger": finger if finger >= 0 else None,
        "restored": h[1] if launched else None,
        "min_n": floor if launched else None,
        "span_mm": span if launched else None,
        "early": early_receipt,
        "late": late_receipt,
        "frame": "",
        "used": 0,
        "captured": 0,
        "output": whole,
        "after": after,
        "prefix": prefix,
    }
    for key, value in fields.items():
        same(row[key], value)
    for key, value in zip(EFFECTS, score, strict=True):
        same(row[key], None if np.isnan(value) else value)


def verify(folder, parent, work, b, d):
    where = {(c[0], c[3]): i for i, (c, _) in enumerate(work)}
    original = {
        (s, a): i for i, (s, a) in enumerate(zip(d["seed"], d["sub"], strict=True))
    }
    records = rows(folder, NAME)
    for job, row in zip(probes(work), records, strict=True):
        c = job[0][0]
        key = (c[0], c[3])
        verify_one(job, row, where[key], b, d, original[key])
    return {
        "n": len(records),
        "per_step": SAMPLE,
        "writes": sum(int(row["writes"]) for row in records),
        "status": {s: sum(row["status"] == s for row in records) for s in RESULTS},
        "no_change": sum(row["arrival"] == "" for row in records),
    }


def collect(folder, parent, jobs):
    work = cohort(parent)
    todo = list(probes(work))
    file = folder / NAME
    prior = rows(folder, NAME) if file.exists() else []
    assert len(prior) <= len(todo)
    for j, value in enumerate(prior):
        order(todo[j], value)
    with pool(jobs) as workers, file.open("a") as output:
        writer = None
        for i, value in enumerate(workers.map(replay, todo[len(prior) :]), len(prior)):
            if writer is None:
                writer = csv.DictWriter(output, list(value), lineterminator="\n")
                if not output.tell():
                    writer.writeheader()
            writer.writerow(value)
            output.flush()
            if (i + 1) % 36 == 0:
                print("replayed", i + 1, len(todo), flush=True)
    if (folder / "interrupt.npz").is_file():
        print(
            verify(
                folder,
                parent,
                work,
                data(folder / "interrupt.npz"),
                data(parent / "test.npz"),
            )
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--parent", type=Path, default=DEST)
    p.add_argument("--jobs", type=int, default=3)
    args = p.parse_args()
    collect(args.folder, args.parent, args.jobs)
