"""Paired holdout for single-index traction checks and two-finger rim pushes."""

import argparse
import hashlib
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import mujoco
import numpy as np
import scipy
from skill_drive import Eyes
from skill_entry import run, save
from skill_trials import cases, compact, statistics
from skill_world import OUT

SEED = 135027217
MODES = ("guard", "push")
SUITES = ("random", "slippery")


def conditions(seed, count):
    for name, sample in cases(seed, dict.fromkeys(SUITES, count)):
        if sample.kind == "coin":
            yield name, sample


def row_for(key, report):
    row = compact(key, report)
    policy = report["policy"]
    row["relock"] = policy.get("relock")
    row["windows_ms"] = policy.get("push_windows_ms")
    row["frames"] = len(policy["images"])
    return row


def batch(job):
    source, out = job
    rows = []
    eyes = Eyes()
    try:
        for key, sample in source:
            for mode in MODES:
                report, tape = run(sample, eyes, mode=mode)
                row = row_for(key, report)
                rows.append(row)
                result = row["score"]
                keep = (
                    not result["passed"]
                    or key.endswith("_00")
                    or row["relock"] is not None
                )
                save(out / f"{key}_{mode}", report, tape if keep else None)
                del tape
                print(
                    key,
                    mode,
                    result["passed"],
                    result["failures"],
                    bool(row["relock"]),
                    flush=True,
                )
    finally:
        eyes.close()
    return rows


def summary(rows, seed, count):
    by = {(r["id"], r["mode"]): r for r in rows}
    assert len(by) == len(rows) == len(SUITES) * len(MODES) * count
    for key, sample in conditions(seed, count):
        for mode in MODES:
            rec = by[key, mode]
            score = rec["score"]
            assert rec["sample"] == asdict(sample)
            assert score["passed"] == (not score["failures"])
            assert not score["passed"] or rec["outcome"] == "confirmed"
            if mode == "push" and score["passed"]:
                windows = rec["windows_ms"]
                assert len(windows) == 1 + int(rec["relock"] is not None)
                assert min(score["stroke_duty"]) >= 0.85 and min(score["push_ms"]) >= 30
                assert score["both_duty"] >= 0.995 and score["final_error_mm"] <= 2.5
                if len(windows) > 1:
                    assert windows[0][1] < rec["relock"]["ms"] < windows[1][0]
                    assert score["unloaded_ms"] >= 120
    results = {}
    for prefix in SUITES:
        group = [r for r in rows if r["id"].startswith(prefix + "_")]
        data = {}
        wins = {}
        for mode in MODES:
            subset = [r for r in group if r["mode"] == mode]
            d = statistics(subset)
            relock = [r for r in subset if r["relock"]]
            d.update(
                relocked=len(relock),
                relocked_passed=sum(r["score"]["passed"] for r in relock),
            )
            selected = [r for r in subset if r["score"]["passed"]]
            wins[mode] = {r["id"] for r in selected}
            if selected:
                d["successful_median_ms"] = float(
                    np.median([r["ms"] for r in selected])
                )
                d["successful_median_error_mm"] = float(
                    np.median([r["score"]["final_error_mm"] for r in selected])
                )
                if mode == "push":
                    d["shortest_simultaneous_push_ms"] = min(
                        r["score"]["push_together_ms"] for r in selected
                    )
            data[mode] = d
        data["push_only"] = sorted(wins["push"] - wins["guard"])
        data["guard_only"] = sorted(wins["guard"] - wins["push"])
        data["both"] = len(wins["guard"] & wins["push"])
        data["neither"] = count - len(wins["guard"] | wins["push"])
        results[prefix] = data
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, choices=(1, 2, 3, 4), default=3)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument(
        "--count", type=int, default=24, help="conditions in each friction regime"
    )
    p.add_argument("--out", type=Path, default=OUT / "coins")
    p.add_argument("--report", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    dest = a.report or a.out / "summary"
    path = dest / "coin_pairs.jsonl"
    if not a.check:
        if a.count < 1:
            p.error("positive sample count required")
        source = list(conditions(a.seed, a.count))
        jobs = [(source[j :: a.jobs], a.out) for j in range(a.jobs)]
        with ProcessPoolExecutor(
            max_workers=a.jobs, mp_context=mp.get_context("spawn")
        ) as pool:
            rows = sorted(
                (r for part in pool.map(batch, jobs) for r in part),
                key=lambda r: (r["id"], r["mode"]),
            )
        text = "".join(
            json.dumps(r, allow_nan=False, separators=(",", ":")) + "\n" for r in rows
        )
        result = {
            "seed": a.seed,
            "n_per_regime": a.count,
            "rows_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "mujoco": mujoco.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "summary": summary(rows, a.seed, a.count),
        }
        dest.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        (dest / "coins.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )
    check(dest)


def check(dest):
    path = dest / "coin_pairs.jsonl"
    result = json.loads((dest / "coins.json").read_text())
    text = path.read_text()
    assert result["rows_sha256"] == hashlib.sha256(text.encode()).hexdigest()
    rows = [json.loads(t) for t in text.splitlines()]
    assert result["summary"] == summary(rows, result["seed"], result["n_per_regime"])
    for name, data in result["summary"].items():
        print(name, [(mode, data[mode]["passed"], data[mode]["n"]) for mode in MODES])
    return rows


if __name__ == "__main__":
    main()
