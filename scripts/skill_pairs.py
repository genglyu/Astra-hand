"""Fresh paired table-to-rim trials. Keep early stops and all physical failures."""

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
from skill_handoff import PairEyes
from skill_world import OUT

SEED = 69160827
COUNT = 24
MODES = ("still", "servo")


def compact(key, report):
    log = report["policy"]
    score = report["score"].copy()
    entry = score.pop("pickup")
    return {
        "id": key,
        "sample": report["sample"],
        "mode": "servo" if log["correct"] else "still",
        "outcome": log["outcome"],
        "reference_sha256": report["reference_sha256"],
        "ms": report["times_ms"]["end"],
        "shift_mm": log.get("shift_mm"),
        "residual_mm": log.get("residual_mm"),
        "gaps_mm": [r["gap_mm"] for r in log["wrist"] if r["stage"] == "rim"],
        "released": "open" in report["times_ms"],
        "pickup": {
            k: entry[k]
            for k in (
                "passed",
                "failures",
                "state_sha256",
                "control_sha256",
                "camera_sha256",
                "final_lift_mm",
            )
        },
        "score": score,
    }


def worker(task):
    source, out = task
    rows = []
    eyes = PairEyes()
    try:
        for key, sample in source:
            for mode in MODES:
                report, tape = run(sample, eyes, correct=mode == "servo")
                row = compact(key, report)
                result = row["score"]
                keep = not result["passed"] or key.endswith("_00")
                save(out / f"{key}_{mode}", report, tape if keep else None)
                del tape
                rows.append(row)
                print(
                    key,
                    mode,
                    result["passed"],
                    result["failures"],
                    result.get("error_mm"),
                    flush=True,
                )
    finally:
        eyes.close()
    return rows


def metrics(rows):
    result = {
        "n": len(rows),
        "pickup": sum(r["pickup"]["passed"] for r in rows),
        "released": sum(r["released"] for r in rows),
        "confirmed": sum(r["outcome"] == "confirmed" for r in rows),
        "passed": sum(r["score"]["passed"] for r in rows),
        "failures": dict(
            Counter(reason for r in rows for reason in r["score"]["failures"])
        ),
    }
    for field in (
        "shift_mm",
        "residual_mm",
        "peak_digit_n",
        "peak_receiver_n",
        "speed_ratio",
        "error_mm",
        "normal_deg",
        "shared_ms",
        "settling_mm",
        "solo_travel_mm",
        "left_min_n",
        "unsupported_steps",
    ):
        if field in ("shift_mm", "residual_mm"):
            vals = [np.linalg.norm(r[field]) for r in rows if r[field] is not None]
        else:
            vals = [r["score"][field] for r in rows if field in r["score"]]
        if vals:
            result[field] = {
                "n": len(vals),
                "min": float(min(vals)),
                "median": float(np.median(vals)),
                "max": float(max(vals)),
            }
    return result


def summary(rows, seed, count):
    by = {(r["id"], r["mode"]): r for r in rows}
    assert len(rows) == len(by) == count * len(SUITES) * len(MODES)
    for key, sample in conditions(seed, count):
        a, b = (by[key, mode] for mode in MODES)
        assert a["sample"] == b["sample"] == asdict(sample)
        assert a["pickup"] == b["pickup"] and a["shift_mm"] == b["shift_mm"]
        for row in (a, b):
            score = row["score"]
            assert score["passed"] == (not score["failures"])
            assert score["steps"] * sample.step_us == row["ms"] * 1000
            if score["passed"]:
                assert (
                    row["pickup"]["passed"]
                    and row["outcome"] == "confirmed"
                    and row["released"]
                )
                assert score["shared_ms"] >= 100 and score["unsupported_steps"] == 0
                assert score["error_mm"] <= 2.5 and score["normal_deg"] <= 8
                assert score["left_min_n"] > 0.03 and score["right_max_n"] == 0
    result = {}
    for suite in SUITES:
        keys = sorted(
            k for k, mode in by if k.startswith(suite + "_") and mode == "still"
        )
        group = {mode: metrics([by[k, mode] for k in keys]) for mode in MODES}
        wins = {
            mode: {k for k in keys if by[k, mode]["score"]["passed"]} for mode in MODES
        }
        pair = {}
        for mode in MODES:
            other = MODES[1 - MODES.index(mode)]
            pair[mode + "_only"] = sorted(wins[mode] - wins[other])
        pair["both"] = len(wins["still"] & wins["servo"])
        pair["neither"] = count - len(wins["still"] | wins["servo"])
        for field in ("residual_mm", "error_mm", "normal_deg", "peak_receiver_n"):
            values = []
            for k in keys:
                a, b = (by[k, mode] for mode in MODES)
                if field == "residual_mm":
                    p, q = a[field], b[field]
                    if p is not None and q is not None:
                        values.append([np.linalg.norm(p), np.linalg.norm(q)])
                elif field in a["score"] and field in b["score"]:
                    values.append([a["score"][field], b["score"][field]])
            if values:
                p, q = np.array(values).T
                pair[field] = {
                    "n": len(p),
                    "medians": np.median(values, axis=0).tolist(),
                    "lower_with_servo": int(np.sum(q < p)),
                }
        result[suite] = group | {"pairs": pair}
    return result


def check(dest):
    report = json.loads((dest / "exchange.json").read_text())
    text = (dest / "exchange_pairs.jsonl").read_text()
    assert hashlib.sha256(text.encode()).hexdigest() == report["rows_sha256"]
    rows = [json.loads(line) for line in text.splitlines()]
    assert report["summary"] == summary(rows, report["seed"], report["count"])
    for key, record in report["summary"].items():
        print(
            key, [(name, record[name]["passed"], record[name]["n"]) for name in MODES]
        )
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--jobs", type=int, choices=(1, 2, 3, 4), default=3)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument(
        "--count", type=int, default=COUNT, help="paired cases in each friction regime"
    )
    p.add_argument("--out", type=Path, default=OUT / "exchange")
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    dest = args.report or args.out / "summary"
    if not args.check:
        if args.count < 1:
            p.error("positive count required")
        selected = sorted(
            conditions(args.seed, args.count),
            key=lambda pair: pair[0].rsplit("_", 1)[1],
        )
        tasks = [(selected[j :: args.jobs], args.out) for j in range(args.jobs)]
        with ProcessPoolExecutor(
            max_workers=args.jobs, mp_context=mp.get_context("spawn")
        ) as pool:
            rows = sorted(
                (r for group in pool.map(worker, tasks) for r in group),
                key=lambda r: (r["id"], r["mode"]),
            )
        text = "".join(
            json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n"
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
        (dest / "exchange_pairs.jsonl").write_text(text)
        (dest / "exchange.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )
    check(dest)


if __name__ == "__main__":
    main()
