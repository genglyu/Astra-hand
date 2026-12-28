"""Compare timed approach and optical refitting on original and held-out transfers."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

from dual_pass import BALANCED_EMPTY_MM, aperture_ok
from dual_trial import SIDES
from magic_model import OUT
from pass_trials import FILE as BASE
from pass_trials import conditions, one
from pass_trials import jobs as original

REPORT = OUT / "pass_compare.json"
HOLDOUT = 142804
POLICY = {"balanced": True, "refine": True}


def jobs():
    for n, opt, s in original():
        yield n, opt | ({"balanced": True} if n == "empty" else POLICY), s
    for name, dt in (("empty_coarse", 0.00025), ("empty_fine", 0.0000625)):
        for s in SIDES:
            yield name, {"balanced": True, "dt": dt}, s
    for n, opt in conditions(HOLDOUT):
        if n.startswith("mixed"):
            for s in SIDES:
                for key, extra in (("before", {}), ("after", POLICY)):
                    yield key + n[-2:], opt | extra, s


def summary(rows):
    for row, (tag, opt, s) in zip(rows, jobs(), strict=True):
        assert (row["name"], row["settings"], row["receiver"]) == (tag, opt, s)
        if tag.startswith("empty"):
            assert not row["released"] and not aperture_ok(
                *row["empty_gap_mm"], BALANCED_EMPTY_MM
            )
        elif tag.startswith(("missing", "frozen", "shift", "cut", "no_compensation")):
            assert not row["released"] and row["stage"] == "release"
        if row["stage"] == "end":
            assert row["passed"] == (row["actuator_checks"] and row["completed"])
            if row["passed"]:
                assert (
                    not row["other_contacts"]
                    and row["unsupported_steps"] == 0
                    and row["peak_digit_n"] < 3.0
                )
                assert (
                    row["donor_clear"]
                    and row["shared_load_ms"] > 100.0
                    and row["receiving_pair_min_n"] > 0.05
                )

    def tally(cases):
        ok = [v for v in cases if v["passed"]]
        return {
            "n": len(cases),
            "passed": len(ok),
            "stopped_before_release": sum(not v["released"] for v in cases),
            "stopped_after_release": sum(
                v["stage"] in ("separate", "hold") for v in cases
            ),
            "failed_final_checks": sum(
                v["stage"] == "end" and not v["passed"] for v in cases
            ),
            "peak_n_passed": max((v["peak_digit_n"] for v in ok), default=None),
            "min_overlap_ms_passed": min(
                (v["shared_load_ms"] for v in ok), default=None
            ),
            "max_drift_mm_passed": max(
                (v["last_300ms_drift_mm"] for v in ok), default=None
            ),
        }

    base = json.loads(BASE.read_text())["trials"]
    out = {}
    for key in ["mixed", "offset", "holdout"]:
        out[key] = {}
        for side in SIDES:

            def subset(data, prefix, side=side):
                return [
                    r
                    for r in data
                    if r["receiver"] == side and r["name"].startswith(prefix)
                ]

            before, after = (
                (subset(rows, "before"), subset(rows, "after"))
                if key == "holdout"
                else (subset(base, key), subset(rows, key))
            )
            for a, b in zip(before, after, strict=True):
                assert a["name"][-2:] == b["name"][-2:]
                assert a["settings"] | POLICY == b["settings"]
            out[key][side] = {
                "before": tally(before),
                "after": tally(after),
                "gained": [
                    a["name"][-2:]
                    for a, b in zip(before, after, strict=True)
                    if b["passed"] and not a["passed"]
                ],
                "lost": [
                    a["name"][-2:]
                    for a, b in zip(before, after, strict=True)
                    if a["passed"] and not b["passed"]
                ],
            }
    return out


def record(check=False, workers=5):
    if check:
        data = json.loads(REPORT.read_text())
        assert data["summary"] == summary(data["trials"])
    else:
        temp = REPORT.with_suffix(".part.jsonl")
        rows = []
        with ProcessPoolExecutor(workers) as pool, temp.open("w") as log:
            for row in pool.map(one, jobs(), buffersize=workers * 2):
                rows.append(row)
                log.write(json.dumps(row, allow_nan=False) + "\n")
                log.flush()
        data = {
            "origin": "simulation",
            "holdout_seed": HOLDOUT,
            "trials": rows,
            "summary": summary(rows),
        }
        REPORT.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        temp.unlink()
    for key, groups in data["summary"].items():
        for side, v in groups.items():
            print(
                key,
                side,
                v["before"]["passed"],
                v["after"]["passed"],
                "/",
                v["after"]["n"],
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--check", action="store_true")
    record(**vars(p.parse_args()))
