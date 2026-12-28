"""Hold out mixed conditions for an arm trajectory selected with the earlier grid."""

import argparse
import io
import json
from concurrent.futures import ProcessPoolExecutor
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from catch_arm import NAME
from magic_model import OUT
from peek_trials import conditions, entry, totals, trial, verify

REPORT = OUT / "catch_trials.json"
METHODS = ("peek", "advance_hold", "advance")
SEED = 104678
N = 32


def new_cases():
    rng = np.random.default_rng(SEED)
    for i in range(N):
        yield (
            f"new{i:02d}",
            {
                "mu": 0.20 + 0.80 * (i + rng.random()) / N,
                "mass": rng.uniform(0.0055, 0.0105),
                "bevel": rng.uniform(0.36, 0.60),
                "angle": rng.uniform(3.0, 17.0),
                "preload": rng.uniform(0.27, 0.50),
            },
        )


def jobs():
    for name, opts in conditions():
        yield name, opts, "advance"
    for name, opts in new_cases():
        for policy in METHODS:
            yield name, opts, policy
    for key in ("loss", "last"):
        yield key, {}, "advance"


def group(rows):
    old = rows[: len(conditions())]
    fresh = rows[len(old) : -2]
    heldout = totals(fresh, METHODS)
    for method, result in heldout.items():
        ok = [r for r in fresh if "decision" in r and r["policy"] == method]
        result["mean_hand_j"] = float(np.mean([r["hand_abs_work_j"] for r in ok]))
        result["mean_arm_j"] = float(np.mean([r["arm_abs_work_j"] for r in ok]))
    delta = {"both": 0, "advance_only": 0, "baseline_only": 0, "neither": 0}
    for i in range(0, len(fresh), 3):
        a, b, c = fresh[i : i + 3]
        assert a["options"] == b["options"] == c["options"]
        assert (
            a.get("pre_motion_hash")
            == b.get("pre_motion_hash")
            == c.get("pre_motion_hash")
        )
        assert b.get("prefix_hash") == c.get("prefix_hash")
        v = bool(a.get("success"))
        w = bool(c.get("success"))
        delta[
            ("neither", "baseline_only", "advance_only", "both")[int(v) + 2 * int(w)]
        ] += 1
    return {
        "retest": totals(old, ["advance"])["advance"],
        "new": heldout,
        "paired": delta,
    }


def check(*, images=True):
    data = json.loads(REPORT.read_text())
    rows = data["trials"]
    assert data["origin"] == "simulation" and data["seed"] == SEED
    assert [(x["name"], x["options"], x["policy"]) for x in rows] == list(jobs())
    assert (
        rows[0]["state_sha256"]
        == json.loads((OUT / (NAME + ".json")).read_text())["state_sha256"]
    )
    assert all(x["status"] == "withheld" and x["stable"] for x in rows[-2:])
    assert group(rows) == data["summary"]
    if images:
        with np.load(REPORT.with_suffix(".npz")) as frames:
            for row in rows:
                verify(row, frames)
    print(data["summary"], flush=True)


def execute(job):
    return trial(job, compare_arm=True)


def collect(workers):
    rows = []
    temp = REPORT.with_suffix(".part.npz")
    # Store each group of six raw frames immediately. Keeping all of them and
    # a large queue of completed render jobs in RAM would waste over 1 GB.
    with (
        ZipFile(temp, "w", ZIP_DEFLATED, allowZip64=True) as output,
        ProcessPoolExecutor(workers) as pool,
    ):
        for row, rgb in pool.map(execute, jobs(), buffersize=2 * workers):
            rows.append(row)
            if rgb is not None:
                f = io.BytesIO()
                np.save(f, rgb, allow_pickle=False)
                output.writestr(
                    entry(row["name"], row["policy"]) + ".npy", f.getvalue()
                )
    temp.replace(REPORT.with_suffix(".npz"))
    packet = {
        "origin": "simulation",
        "seed": SEED,
        "summary": group(rows),
        "trials": rows,
    }
    REPORT.write_text(json.dumps(packet, allow_nan=False, indent=2) + "\n")
    check()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if args.check:
        check()
    else:
        collect(args.workers)
