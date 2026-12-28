"""Paired physical trials on new table placements, with all refusals in the denominator."""

import argparse
import functools
import hashlib
import json
import multiprocessing as mp
import operator
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import mujoco
import numpy as np
import scipy
from skill_drive import Eyes
from skill_entry import run, save
from skill_world import OUT, Sample

SEED = 78360411
MODES = ("fixed", "predict")
KINDS = ("card", "coin")
PROTOCOL = {"random": 24, "slippery": 8}


def cases(seed=SEED, sizes=PROTOCOL):
    for suite, count in sizes.items():
        for index in range(count):
            for kind in KINDS:
                # One independent stream per condition so that parallelism
                # and pilot runs cannot change the held-out placements.
                slippery = suite == "slippery"
                card = kind == "card"
                rng = np.random.default_rng([seed, int(slippery), int(card), index])
                sample = Sample(
                    kind=kind,
                    x=float(rng.uniform(57 if card else 17, 195)),
                    y=float(rng.uniform(-90, 90)),
                    yaw=float(rng.uniform(-180, 180)),
                    surface=float(
                        rng.uniform(0.42, 0.58) if slippery else rng.uniform(0.20, 0.46)
                    ),
                    pad=float(
                        rng.uniform(0.36, 0.65) if slippery else rng.uniform(0.65, 0.95)
                    ),
                    modulus=float(rng.uniform(2, 4)) if card else 3.0,
                    mass_ratio=float(rng.uniform(0.85, 1.15)),
                    height=float(rng.uniform(-3, 3)),
                    offset_x=float(rng.uniform(-2, 2)),
                    offset_y=float(rng.uniform(-2, 2)),
                    rgb_sigma=float(rng.uniform(0.5, 1.25)),
                    seed=int(rng.integers(1, 2**31)),
                )
                yield f"{suite}_{kind}_{index:02d}", sample


def compact(case, report):
    policy = report["policy"]
    return {
        "id": case,
        "sample": report["sample"],
        "mode": policy["mode"],
        "outcome": policy["outcome"],
        "ms": report["times_ms"]["end"],
        "adjustments": sum(any(u["adjust_mm"]) for u in policy["updates"]),
        "reference_sha256": report["reference_sha256"],
        "score": report["score"],
    }


def materialize(job):
    items, base = job
    eyes = Eyes()
    result = []
    try:
        for key, sample in items:
            for mode in MODES:
                report, tape = run(sample, eyes, mode=mode)
                row = compact(key, report)
                result.append(row)
                score = row["score"]
                # Keep full traces for failures, and the first pair as a
                # preselected visual example regardless of its outcome.
                keep = not score["passed"] or key.endswith("_00")
                save(base / f"{key}_{mode}", report, tape if keep else None)
                del tape
                print(
                    key,
                    mode,
                    score["passed"],
                    score["failures"],
                    round(score.get("edge_error_mm", -1), 3),
                    round(score.get("final_error_mm", -1), 3),
                    flush=True,
                )
    finally:
        eyes.close()
    return result


def statistics(rows):
    measurements = {
        "edge_error_mm",
        "final_error_mm",
        "height_error_mm",
        "start_error_mm",
        "peak_digit_n",
        "tilt_final_deg",
        "settling_mm",
        "drag_duty_ms",
        "both_duty",
        "speed_ratio",
        "final_lift_mm",
        "camera_offset_error_mm",
    }
    out = {
        "n": len(rows),
        "passed": sum(r["score"]["passed"] for r in rows),
        "confirmed": sum(r["outcome"] == "confirmed" for r in rows),
        "failures": dict(Counter(f for r in rows for f in r["score"]["failures"])),
        "adjusted": sum(bool(r["adjustments"]) for r in rows),
    }
    for field in sorted(measurements):
        v = [
            abs(r["score"][field]) if field == "height_error_mm" else r["score"][field]
            for r in rows
            if field in r["score"]
        ]
        if v:
            out[field] = {
                "n": len(v),
                "min": min(v),
                "median": float(np.median(v)),
                "max": max(v),
            }
    return out


def summary(rows, seed, sizes):
    by = {(r["id"], r["mode"]): r for r in rows}
    assert len(rows) == len(by) == 2 * len(KINDS) * sum(sizes.values())
    for k, sample in cases(seed, sizes):
        for mode in MODES:
            row = by[k, mode]
            assert row["sample"] == asdict(sample)
            assert row["score"]["passed"] == (not row["score"]["failures"])
            assert not row["score"]["passed"] or row["outcome"] == "confirmed"
            assert mode == "predict" or row["adjustments"] == 0
    result = {}
    for suite in sizes:
        for name in KINDS:
            label = f"{suite}_{name}"
            group = [r for r in rows if r["id"].startswith(label)]
            result[label] = {
                mode: statistics([r for r in group if r["mode"] == mode])
                for mode in MODES
            }
            pairs = [
                (r["score"], by[r["id"], "predict"]["score"])
                for r in group
                if r["mode"] == "fixed"
            ]
            result[label]["changes"] = {
                "gained": [
                    r["id"]
                    for r in group
                    if r["mode"] == "fixed"
                    and not r["score"]["passed"]
                    and by[r["id"], "predict"]["score"]["passed"]
                ],
                "lost": [
                    r["id"]
                    for r in group
                    if r["mode"] == "fixed"
                    and r["score"]["passed"]
                    and not by[r["id"], "predict"]["score"]["passed"]
                ],
                "lower_edge_error": sum(
                    b["edge_error_mm"] < a["edge_error_mm"]
                    for a, b in pairs
                    if "edge_error_mm" in a and "edge_error_mm" in b
                ),
            }
    return result


def write(report_dir, rows, seed, sizes):
    payload = "".join(
        json.dumps(r, allow_nan=False, separators=(",", ":")) + "\n" for r in rows
    )
    result = {
        "seed": seed,
        "size_per_object": sizes,
        "mujoco": mujoco.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "rows_sha256": hashlib.sha256(payload.encode()).hexdigest(),
        "summary": summary(rows, seed, sizes),
    }
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "trials.jsonl").write_text(payload)
    (report_dir / "metrics.json").write_text(
        json.dumps(result, allow_nan=False, indent=2) + "\n"
    )


def check(report_dir):
    result = json.loads((report_dir / "metrics.json").read_text())
    payload = (report_dir / "trials.jsonl").read_text()
    assert result["rows_sha256"] == hashlib.sha256(payload.encode()).hexdigest()
    rows = [json.loads(line) for line in payload.splitlines()]
    check = summary(rows, result["seed"], result["size_per_object"])
    assert check == result["summary"]
    for key, record in check.items():
        print(
            key, [(mode, record[mode]["passed"], record[mode]["n"]) for mode in MODES]
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--out", type=Path, default=OUT / "validation")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3, 4), default=3)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--random", type=int, default=PROTOCOL["random"])
    parser.add_argument("--slippery", type=int, default=PROTOCOL["slippery"])
    args = parser.parse_args()
    report_dir = args.report or args.out / "summary"
    if not args.check:
        sizes = {"random": args.random, "slippery": args.slippery}
        if min(sizes.values()) < 0 or not sum(sizes.values()):
            parser.error("At least one case and nonnegative counts are required")
        cases_list = list(cases(args.seed, sizes))
        # One card and one coin per block to distribute solver cost.
        pairs = [
            cases_list[i : i + len(KINDS)]
            for i in range(0, len(cases_list), len(KINDS))
        ]
        batches = [
            (functools.reduce(operator.iadd, pairs[j :: args.jobs], []), args.out)
            for j in range(args.jobs)
        ]
        with ProcessPoolExecutor(
            max_workers=args.jobs, mp_context=mp.get_context("spawn")
        ) as pool:
            rows = [r for block in pool.map(materialize, batches) for r in block]
        rows.sort(key=lambda r: (r["id"], r["mode"]))
        write(report_dir, rows, args.seed, sizes)
    check(report_dir)


if __name__ == "__main__":
    main()
