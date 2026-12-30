"""Cross-check independent Rust trials, time decisions and physical branches."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from thumb_defer_check import validate
from thumb_defer_compare import NONE, alternatives
from thumb_defer_live import SCENARIOS, TRANSFER, digest, edition, order, tasks
from thumb_defer_policy import CAMERA, EARLY, STEP
from thumb_defer_sim import schedule
from thumb_defer_source import CLOCKS, LENSES, ROOM
from thumb_defer_transfer import DELAY, choices, load
from thumb_pause import PHOTO
from thumb_relook_audit import rows
from thumb_relook_grasp import H
from thumb_relook_rust import SCALE, integers
from thumb_room_motion import prepare, strike
from thumb_room_policy import frozen, parameters
from thumb_room_sim import EFFECTS, STEPS


def traces(row, setting, stop):
    trace = json.loads(row["trace"])
    grant = None if not row["arrived"] or row["permit"] == "0" else int(row["arrived"])
    veto = row["status"] == "extension"
    assert [x[0] for x in trace] == list(range(0, stop + int(not veto), STEP))
    for t, cap, goal, how in trace:
        assert t <= goal <= cap and goal in CLOCKS and how in (0, 1)
        assert cap == (20 if grant is not None and grant <= t else setting)
    if not veto:
        assert trace[-1][2:] == [stop, int(row["method"])]
    return len(trace)


def same(actual, expected):
    if expected is None:
        assert actual == "", actual
    elif isinstance(expected, str):
        assert actual == expected, (actual, expected)
    else:
        assert float(actual) == expected, (actual, expected)


def verify_one(row, c, i, d, v, a, *, transfer=None):
    name = row["profile"]
    delta = STEPS.index(int(row["delta"]))
    r = PHOTO + c[4] + H
    same(row["r"], r)
    if name in TRANSFER:
        assert transfer is not None
        b, pick = transfer
        k, method = DELAY, 0
        j = pick[name][i]
        program = b["program"][i]
        values = b["grid"][i, j, delta]
        cap = CAMERA
        captured = name == "camera"
        seen = captured and j >= 0 and np.isfinite(v["extra"][i]).all()
        sent = arrived = None
        permit = False
    else:
        s = SCENARIOS[name][0]
        z = a[name]
        k, method = divmod(z["action"][i], len(LENSES))
        program, j = d["picks"][i, k, method]
        values = d["grid"][i, k, method, delta]
        cap = s.cap
        captured, seen = z["capture"][i], z["seen"][i]
        sent = s.ask_at if z["asked"][i] else None
        arrived = None if z["arrived"][i] == NONE else z["arrived"][i]
        permit = z["permit"][i]
    held = d["hold"][i, k]
    wait = int(held[6])
    h = d["hand"][i, k, method]
    if held[0] <= 0.02:
        status, writes = "extension", r + wait
    elif not held[4]:
        status, writes = "release", r + wait + 40
    elif not h[0]:
        status, writes = "support", r + wait + 120
    else:
        status, writes = "launched", r + wait + 1160
    sent_fields = {
        "sent": sent,
        "arrived": arrived,
        "permit": permit,
        "wait": wait if status != "extension" else None,
        "method": method if status != "extension" else None,
        "captured": captured,
        "used": seen,
        "status": status,
        "writes": writes,
        "program": None if program < 0 else program,
        "finger": None if j < 0 else j,
    }
    for key, val in sent_fields.items():
        same(row[key], val)
    assert writes <= 2000
    n = traces(row, cap, wait)
    same(row["signal"], digest(d["signal"][i, : n + 1]))
    same(
        row["frame"],
        digest(
            v["extra"][i] if captured and np.isfinite(v["extra"][i]).all() else None
        ),
    )
    x = None if program < 0 else d["x"][i, k]
    same(row["early"], digest(x))
    same(row["late"], digest(None if program < 0 else d["late"][i, k, method]))
    q = schedule(c[4], CLOCKS[k])
    if program >= 0:
        q = strike(prepare(q, parameters(frozen(ROOM), program, x)), j)
    same(row["output"], digest(integers(q[:writes]) / SCALE))
    for key, val in zip(EFFECTS, values, strict=True):
        same(row[key], None if np.isnan(val) else val)
    launched = status == "launched"
    same(row["span_mm"], held[2] if launched else None)
    same(row["min_n"], held[1] if launched else None)
    same(row["restored"], h[1] if launched else None)


def verify(folder, d, v, a, transfer=False):
    index = {t: i for i, t in enumerate(zip(d["seed"], d["sub"], strict=True))}
    assert len(index) == len(d["seed"])
    if transfer:
        b, _, _ = load(folder, "test")
        pick = choices(edition(folder, "practiced")[0], b, v)
        extra = (b, pick)
    else:
        extra = None
    reads = rows(folder, "live_transfer.csv" if transfer else "live.csv")
    count = Counter()
    earlier = Counter()
    commands = {}
    for work, row in zip(tasks(folder, transfer), reads, strict=True):
        order(work, row)
        _, c, name, _ = work
        key = (c[0], c[3])
        if key not in index:
            assert (
                not transfer
                and name in ("gain", "excluded")
                and row["status"] == "second_grip"
            )
            assert int(row["writes"]) == PHOTO + c[4] + H
            assert (
                row["sent"] in ("", str(EARLY)) and row["wait"] == row["arrived"] == ""
            )
            if row["sent"]:
                earlier[f"{name}:{c[3]}"] += 1
        else:
            verify_one(row, c, index[key], d, v, a, transfer=extra)
            # All impulses are injected AFTER the final choice.
            k = (*key, name)
            assert commands.setdefault(k, row["output"]) == row["output"]
        count[name] += 1
    print("live", dict(count), "pre-veto", dict(earlier), flush=True)
    return {
        "trials": len(reads),
        "writes": sum(int(row["writes"]) for row in reads),
        "profiles": dict(count),
        "pre_veto_requests": dict(earlier),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--transfer", action="store_true")
    args = p.parse_args()
    d, v = validate(args.folder, "test")
    a = alternatives(args.folder, d, v)
    print(verify(args.folder, d, v, a, args.transfer))
