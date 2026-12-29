"""Replay the same hand with a scheduled time or just a start edge.

The two timing sources do not train the skill, see physics, or send a hand
action. The hidden edge may also arrive later than expected or be absent.
"""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import thumb_relook_online as online
from thumb_pause import PHOTO
from thumb_pause_data import write_csv
from thumb_relook_audit import rows
from thumb_relook_cue import samples
from thumb_relook_data import pool
from thumb_relook_rust import execute

LATER = 25
COUNT = 64


def trials():
    all_cases = samples()
    seeds = [c[0] for c in all_cases if c[3] == 1 and c[4] <= 550 - LATER][:COUNT]
    batch = [c for c in all_cases if c[0] in seeds]
    assert [c[0] for c in batch] == seeds * 3
    return batch


def exercise(job):
    folder, c = job
    hidden = (*c[:4], None, c[-1])
    when = PHOTO + c[4]
    request = (folder, hidden, "cue_blind")

    def forbidden(*args):
        raise AssertionError(
            "the timing source cannot supply a picture or action advice"
        )

    with (
        patch.object(online, "advise", forbidden),
        patch.object(online, "visual", forbidden),
    ):
        a, x, old = execute((folder, c, "cue_blind"), True)
        b, y, edge = execute(request, True, signal=lambda t: t == when)
        late, _, changed = execute(request, True, signal=lambda t: t == when + LATER)
        absent, _, timeout = execute(request, True, signal=lambda t: False)
    if b["reply"] is None:
        # A known schedule still has a planned time even after an early veto.
        # An edge that never arrived supplies neither its time nor its delay.
        assert b["status"] == "grip" and b["writes"] < when
        assert a | {"reply": None, "delay": None} == b
    else:
        assert a == b
    assert edge.writes == old.writes
    if x is not None:
        for k in ("q", "v", "ctrl"):
            np.testing.assert_array_equal(x[k], y[k])
    assert (x is None) == (y is None)
    assert absent["outcome"] == "unknown" and absent["reply"] is None
    assert absent["launch"] == "" and timeout.end is None
    assert absent["status"] in ("missing_cue", "grip")
    if absent["status"] == "missing_cue":
        assert timeout.writes == PHOTO + 550
    prefix = min(when, old.writes)
    for other, ticks in ((edge, old.writes), (changed, prefix), (timeout, prefix)):
        assert other.writes >= ticks
        for k in ("output", "encoder", "pad"):
            np.testing.assert_array_equal(
                getattr(old, k)[:ticks], getattr(other, k)[:ticks]
            )
    for r in (a, b, late, absent):
        assert not (r["first"] or r["stamp"] or r["used"])
    return {
        "seed": c[0],
        "sub": c[3],
        "eta": c[-1],
        "prefix": prefix,
        "scheduled_ms": when,
        "edge_ms": b["reply"],
        "late_ms": late["reply"],
        "edge_writes": edge.writes,
        "late_writes": changed.writes,
        "edge_regrip": b["regrip"],
        "late_regrip": late["regrip"],
        "edge_action": b["action"],
        "late_action": late["action"],
        "edge": b["outcome"],
        "late": late["outcome"],
        "edge_invalid": int(b["restored"] == 0),
        "late_invalid": int(late["restored"] == 0),
        "edge_limits": int(b["safe"] == 0),
        "late_limits": int(late["safe"] == 0),
        "absent": absent["status"],
        "absent_writes": timeout.writes,
    }


def summarize(folder):
    old = {
        (r["seed"], r["sub"]): r
        for r in rows(folder, "cue_rust.csv")
        if r["policy"] == "cue_blind"
    }
    data = rows(folder, "signal_pairs.csv")
    for c, r in zip(trials(), data, strict=True):
        key = r["seed"], r["sub"]
        assert (int(key[0]), int(key[1])) == (c[0], c[3])
        ref = old[key]
        assert int(r["scheduled_ms"]) == PHOTO + c[4]
        assert int(r["prefix"]) == min(int(ref["writes"]), PHOTO + c[4])
        assert r["edge"] == ref["outcome"]
        for field in ("action", "regrip", "writes"):
            assert r["edge_" + field] == ref[field]
        for timing, offset in (("edge", 0), ("late", LATER)):
            if r[timing + "_ms"]:
                assert int(r[timing + "_ms"]) == PHOTO + c[4] + offset
            else:
                assert r[timing] == "unknown"
        assert (
            r["absent"] in ("missing_cue", "grip")
            and int(r["absent_writes"]) <= PHOTO + 550
        )
    for sub in ("1", "2", "4"):
        part = [r for r in data if r["sub"] == sub]
        assert len(part) == COUNT
        out = {
            "sub": sub,
            "n": len(part),
            "no_signal_timeout": sum(r["absent"] == "missing_cue" for r in part),
            "no_signal_grip": sum(r["absent"] == "grip" for r in part),
            "gained": sum(
                r["edge"] != "success" and r["late"] == "success" for r in part
            ),
            "lost": sum(
                r["edge"] == "success" and r["late"] != "success" for r in part
            ),
        }
        for method in ("edge", "late"):
            out[method + "_ok"] = sum(r[method] == "success" for r in part)
            out[method + "_unknown"] = sum(r[method] == "unknown" for r in part)
            for k in ("invalid", "limits", "regrip"):
                out[method + "_" + k] = sum(int(r[method + "_" + k]) for r in part)
        yield out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--run", action="store_true")
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()
    if args.run:
        with pool(args.jobs) as w:
            cases = list(
                w.map(exercise, [(args.folder, c) for c in trials()], buffersize=10)
            )
        write_csv(args.folder / "signal_pairs.csv", cases)
    write_csv(args.folder / "signal.csv", list(summarize(args.folder)))
