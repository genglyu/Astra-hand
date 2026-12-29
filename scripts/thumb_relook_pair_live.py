"""Re-run all compared joint and additive decisions from the start, through Rust.

Check commands and observations against the offline score table. A failed
check remains a failed verification. It never changes the fitted model.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from thumb_pause import PHOTO
from thumb_relook_audit import rows
from thumb_relook_data import pool
from thumb_relook_grasp import H, regrip
from thumb_relook_pair import GRID, compose, observed
from thumb_relook_return import UNIVERSAL
from thumb_relook_rust import PAIR, SCALE, execute, integers


def run(job):
    folder, c, mode, delta = job
    r, _, s = execute((folder, c, mode), True, velocity_change=delta)
    x, thumb, finger, which, _ = s.composition
    cmd = compose(regrip(c[4], UNIVERSAL), PHOTO + c[4] + H, thumb, finger, which)
    np.testing.assert_array_equal(
        s.output[: s.writes], integers(cmd[: s.writes]) / SCALE
    )
    assert (
        not r["stamp"] and not r["used"] and r["first"] == r["hold"] == r["regrip"] == 1
    )
    return r | {
        "delta": delta,
        "x": json.dumps(x.tolist(), separators=(",", ":"), allow_nan=False),
    }


def verification(folder):
    decisions = rows(folder, "pair_choices.csv")
    data = list(observed(folder, "assessment"))
    grid = rows(folder, "pair_assessment_grid.csv")
    assert len(grid) == len(decisions) * 4 * len(GRID)
    for i, ((c, prior), choice) in enumerate(zip(data, decisions, strict=True)):
        assert (int(choice["seed"]), int(choice["sub"])) == (c[0], c[3])
        for mode in PAIR:
            a = int(choice[mode.removeprefix("pair_")])
            for j, delta in enumerate(GRID):
                row = grid[(i * 4 + a) * len(GRID) + j]
                yield (folder, c, mode, delta), (prior, row)


def check(job, expected, row):
    _, c, mode, delta = job
    prior, ref = expected
    for k in ("seed", "sub", "variant", "delta"):
        assert str(row[k]) == ref[k], (c, k, row[k], ref[k])
    assert (c[0], c[3], delta) == tuple(int(ref[k]) for k in ("seed", "sub", "delta"))
    assert row["policy"] == mode and str(row["previous_action"]) == prior["action"]
    for k in (
        "x",
        "thumb",
        "index",
        "reply",
        "risk",
        "first",
        "hold",
        "regrip",
        "stamp",
        "used",
    ):
        assert str(row[k]) == prior[k], (c, k)
    assert (row["status"] == "launched") == (ref["ready"] == "1")
    if ref["ready"] == "1":
        assert (
            int(row["launch"]) == PHOTO + c[4] + H + 120
            and int(row["writes"]) == int(row["launch"]) + 1040
        )
    else:
        assert row["status"] == "support" and row["outcome"] == "unknown"
    for k in (
        "ok",
        "restored",
        "safe",
        "turn",
        "solo",
        "stable",
        "degrees",
        "depth_mm",
        "coast_deg",
    ):
        assert str(row[k]) == ref[k], (c, k, row[k], ref[k])


def audit(folder):
    results = rows(folder, "pair_live.csv")
    for (job, expected), row in zip(verification(folder), results, strict=True):
        check(job, expected, row)
    print("matched", len(results))


def collect(folder, n):
    table = list(verification(folder))
    path = folder / "pair_live.csv"
    done = rows(folder, path.name) if path.exists() else []
    for i, r in enumerate(done):
        check(*table[i], r)
    with pool(n) as w, path.open("a") as f:
        writer = None
        for i, r in enumerate(
            w.map(run, (job for job, _ in table[len(done) :]), buffersize=3 * n),
            len(done),
        ):
            check(*table[i], r)
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(r), lineterminator="\n")
                if not f.tell():
                    writer.writeheader()
            writer.writerow(r)
            f.flush()
            if i % 100 == 0:
                print(i, len(table), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--run", action="store_true")
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    if a.run:
        collect(a.folder, a.jobs)
    audit(a.folder)
