"""Measure where the disk ends up after regrasp. Keep the approach test paired."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from magic_model import OUT
from pass_trials import conditions
from roundtrip_trials import FILE, SEED, run

REPORT = OUT / "return_study.json"
BIAS_SEED = 873421
VARIANTS = {
    "fixed": {"correction": False},
    "stay": {"correction": True},
    "unwind": {"correction": True, "finish": "unwind"},
    "optical": {"correction": True, "finish": "optical"},
}


def design():
    for key, args in conditions(SEED):
        if key.startswith("mixed"):
            for name in ("unwind", "optical"):
                yield key, name, args
    # Held out from the motor and camera tuning. Bias only the right arm
    # on its second approach, with no displacement sent to the estimator.
    for key, args in conditions(BIAS_SEED):
        if key.startswith("offset"):
            for name in VARIANTS:
                yield key, name, {"return_bias": args["arm_bias"]}


def tasks():
    for key, name, config in design():
        yield key + "_" + name, config | VARIANTS[name], None


def summary(rows):
    original = json.loads(FILE.read_text())
    results = {}
    for r in original["trials"]:
        if r["name"].startswith("mixed"):
            name = "stay" if r["settings"]["correction"] else "fixed"
            results.setdefault(r["name"], {})[name] = r
    for row, (key, name, params) in zip(rows, design(), strict=True):
        assert (
            row["name"] == key + "_" + name
            and row["settings"] == params | VARIANTS[name]
        )
        if row["passed"]:
            assert row["stage"] == "end" and not row["other_contacts"]
            assert (
                row["actuator_checks"]
                and row["unsupported_steps"] == 0
                and min(row["shared_ms"]) > 100
                and row["return_error_mm"] < 1.5
            )
        results.setdefault(key, {})[name] = row
    for by_mode in results.values():
        assert set(by_mode) == set(VARIANTS)
        for key in ("unwind", "optical"):
            row = by_mode[key]
            if row["stage"] == by_mode["stay"]["stage"] == "end":
                assert row["shared_ms"] == by_mode["stay"]["shared_ms"]
    output = {}
    for group in ("mixed", "offset"):
        selected = [m for k, m in results.items() if k.startswith(group)]
        common = [v for v in selected if all(t["passed"] for t in v.values())]
        output[group] = {}
        for mode in VARIANTS:
            trials = [m[mode] for m in selected]
            ok = [r for r in trials if r["passed"]]
            common_errors = [v[mode]["return_error_mm"] for v in common]

            def median(items):
                return float(np.median(items)) if items else None

            output[group][mode] = {
                "n": len(trials),
                "passed": len(ok),
                "stops": {
                    k: sum(r["stage"] == k for r in trials)
                    for k in sorted({r["stage"] for r in trials} - {"end"})
                },
                "failed_final_checks": sum(
                    r["stage"] == "end" and not r["passed"] for r in trials
                ),
                "median_return_mm_passed": median([r["return_error_mm"] for r in ok]),
                "maximum_return_mm_passed": max(
                    (r["return_error_mm"] for r in ok), default=None
                ),
                "median_overlap_ms_passed": median([r["shared_ms"][1] for r in ok]),
                "maximum_load_n_passed": max(
                    (r["peak_digit_n"] for r in ok), default=None
                ),
                "common_n": len(common),
                "common_median_return_mm": median(common_errors),
            }
    return output


def record(workers=5, check=False):
    if check:
        data = json.loads(REPORT.read_text())
        assert data["summary"] == summary(data["trials"])
    else:
        temp = REPORT.with_suffix(".part.jsonl")
        rows = []
        with ProcessPoolExecutor(workers) as pool, temp.open("w") as log:
            for row in pool.map(run, tasks(), buffersize=workers * 2):
                log.write(json.dumps(row, allow_nan=False) + "\n")
                log.flush()
                rows.append(row)
        data = {
            "origin": "simulation",
            "seed": SEED,
            "bias_seed": BIAS_SEED,
            "trials": rows,
            "summary": summary(rows),
        }
        REPORT.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        temp.unlink()
    for name, items in data["summary"].items():
        for k, v in items.items():
            print(
                name,
                k,
                v["passed"],
                v["n"],
                v["median_return_mm_passed"],
                v["common_median_return_mm"],
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--workers", type=int, default=5)
    record(**vars(p.parse_args()))
