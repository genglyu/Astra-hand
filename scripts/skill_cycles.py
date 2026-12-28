"""Fresh dual-Wave trials from a randomly placed coin to the donor's old start."""

import argparse
import hashlib
import json
import multiprocessing as mp
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import mujoco
import numpy as np
import scipy
from skill_coins import SUITES, conditions
from skill_entry import save
from skill_exchange import run
from skill_return import BothEyes
from skill_world import OUT

SEED = 5270281
COUNT = 16


def compact(key, record):
    log = record["policy"]
    score = record["score"]
    first = score.get("handoff", score)
    extra = {}
    if log.get("refine"):
        extra["refit_frames"] = sum(
            observation.get("restart", False)
            for row in log["return"]
            for observation in row["reading"].values()
        )
    return {
        **extra,
        "id": key,
        "sample": record["sample"],
        "outcome": log["outcome"],
        "times_ms": record["times_ms"],
        "reference_sha256": record["reference_sha256"],
        "offset_mm": log.get("return_shift_mm"),
        "residual_mm": log.get("return_residual_mm"),
        "gap_mm": [row["gap_mm"] for row in log["return"] if row["stage"] == "ret_rim"],
        "pickup_passed": first["pickup"]["passed"],
        "handoff_passed": first["passed"],
        "right_released": "open" in record["times_ms"],
        "left_released": "ret_open" in record["times_ms"],
        "score": score,
    }


def worker(task):
    selected, out, resume, refine = task
    eyes = BothEyes()
    try:
        for key, sample in selected:
            stem = out / key
            log = stem.with_suffix(".json")
            if resume and log.exists():
                saved = json.loads(log.read_text())
                assert saved["sample"] == asdict(sample) and saved["policy"]["correct"]
                assert saved["policy"].get("refine", False) == refine
                assert (
                    "return" in saved["policy"]
                    and "demo" not in saved["policy"]
                    and "standoff_mm" not in saved["policy"]
                )
                if saved["score"]["passed"] and not key.endswith("_00"):
                    continue
                if stem.with_suffix(".npz").exists():
                    with np.load(stem.with_suffix(".npz")) as src:
                        assert len(src["qpos"]) == saved["score"]["steps"] + 1
                    continue
            record, tape = run(sample, eyes, cycle=True, refine=refine)
            score = record["score"]
            save(
                stem,
                record,
                tape if key.endswith("_00") or not score["passed"] else None,
            )
            del tape
            print(
                key,
                score["passed"],
                score["failures"],
                record["times_ms"]["end"],
                flush=True,
            )
    finally:
        eyes.close()


def summary(rows, seed, count):
    assert len(rows) == len(SUITES) * count
    for row, (key, sample) in zip(rows, conditions(seed, count), strict=True):
        assert row["id"] == key and row["sample"] == asdict(sample)
        score = row["score"]
        first = score.get("handoff", score)
        t = row["times_ms"]
        assert score["passed"] == (not score["failures"])
        assert score["steps"] * sample.step_us == t["end"] * 1000
        assert (
            row["handoff_passed"] == first["passed"]
            and row["pickup_passed"] == first["pickup"]["passed"]
        )
        assert row["right_released"] == ("open" in t) and row["left_released"] == (
            "ret_open" in t
        )
        if score["passed"]:
            assert (
                "handoff" in score
                and first["passed"]
                and first["pickup"]["passed"]
                and row["outcome"] == "confirmed"
            )
            assert t["end"] == t["ready"] + 200
            assert (
                score["unsupported_steps"] == 0
                and score["shared_ms"] >= 100
                and first["shared_ms"] >= 100
            )
            assert score["right_min_n"] > 0.03 and score["left_max_n"] == 0
            assert (
                score["error_mm"] <= 2.5
                and score["normal_deg"] <= 8
                and score["settling_mm"] <= 0.35
            )
            assert (
                score["body_error_rad"] <= 0.002
                and score["hand_command_error_rad"] <= 1e-13
            )
    results = {}
    for suite in SUITES:
        group = [r for r in rows if r["id"].startswith(suite + "_")]
        passed = [r for r in group if r["score"]["passed"]]
        values = {
            k: sum(r[k] for r in group)
            for k in (
                "pickup_passed",
                "handoff_passed",
                "right_released",
                "left_released",
            )
        }
        values.update(
            n=len(group),
            passed=len(passed),
            ready=sum("ready" in r["times_ms"] for r in group),
            confirmed=sum(r["outcome"] == "confirmed" for r in group),
            failures=dict(Counter(k for r in group for k in r["score"]["failures"])),
        )
        if passed:
            for field in (
                "error_mm",
                "normal_deg",
                "shared_ms",
                "right_min_n",
                "body_error_rad",
                "peak_digit_n",
            ):
                x = [r["score"][field] for r in passed]
                values[field] = {
                    "min": min(x),
                    "median": float(np.median(x)),
                    "max": max(x),
                }
        results[suite] = values
    return results


def compare(raw, refined):
    result = {"changed": [], "new_pass": [], "lost_pass": [], "same": 0}
    for base, new in zip(raw, refined, strict=True):
        assert base["sample"] == new["sample"] and base["id"] == new["id"]
        a, b = base["score"], new["score"]
        assert a.get("handoff", a) == b.get("handoff", b)
        if a == b:
            result["same"] += 1
        else:
            assert not a["passed"] and new["refit_frames"] > 0
            result["changed"].append(new["id"])
        if a["passed"] != b["passed"]:
            result["new_pass" if b["passed"] else "lost_pass"].append(new["id"])
    return result


def check(dest, refine=False):
    name = "cycles_refined" if refine else "cycles"
    meta = json.loads((dest / (name + ".json")).read_text())
    text = (dest / (name + ".jsonl")).read_text()
    assert hashlib.sha256(text.encode()).hexdigest() == meta["rows_sha256"]
    rows = [json.loads(line) for line in text.splitlines()]
    assert meta["summary"] == summary(rows, meta["seed"], meta["count"])
    assert all(("refit_frames" in r) == refine for r in rows)
    for k, s in meta["summary"].items():
        print(k, s["pickup_passed"], s["handoff_passed"], s["passed"], "/", s["n"])
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument(
        "--refine",
        action="store_true",
        help="repeat the same conditions with the alternate contour detector",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="continue an interrupted run using identical trial conditions",
    )
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--count", type=int, default=COUNT)
    p.add_argument("--jobs", type=int, choices=(1, 2, 3, 4), default=3)
    p.add_argument("--out", type=Path)
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    name = "cycles_refined" if args.refine else "cycles"
    if not args.out:
        args.out = OUT / name
    dest = args.report or args.out / "summary"
    if not args.check:
        if args.count <= 0 or args.seed < 0:
            p.error("positive count and nonnegative seed required")
        cases = list(conditions(args.seed, args.count))
        ordered = sorted(cases, key=lambda z: z[0].rsplit("_", 1)[1])
        tasks = [
            (ordered[j :: args.jobs], args.out, args.resume, args.refine)
            for j in range(args.jobs)
        ]
        with ProcessPoolExecutor(
            max_workers=args.jobs, mp_context=mp.get_context("spawn")
        ) as pool:
            list(pool.map(worker, tasks))
        rows = [
            compact(key, json.loads((args.out / f"{key}.json").read_text()))
            for key, sample in cases
        ]
        text = "".join(
            json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n"
            for row in rows
        )
        result = {
            "seed": args.seed,
            "count": args.count,
            "mujoco": mujoco.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "rows_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "summary": summary(rows, args.seed, args.count),
        }
        dest.mkdir(exist_ok=True, parents=True)
        (dest / (name + ".jsonl")).write_text(text)
        (dest / (name + ".json")).write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )
    check(dest, args.refine)


if __name__ == "__main__":
    main()
