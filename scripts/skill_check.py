"""Cross-check compact evidence without the local MuJoCo trajectories."""

import argparse
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
import skill_coins
import skill_trials
from skill_audit import FAULTS
from skill_entry import automatic
from skill_guard import compare


def audit_matches(row, audit):
    score, digests = row["score"], audit["sha256"]
    assert audit["steps"] * row["sample"]["step_us"] == row["ms"] * 1000
    assert row["reference_sha256"] == digests["reference"]
    for key, field in (("ctrl", "control"), ("rgb", "camera"), ("qpos", "state")):
        assert score[field + "_sha256"] == digests[key]
    assert {k: (v["stage"], v["outcome"]) for k, v in audit["faults"].items()} == (
        FAULTS if row["outcome"] == "confirmed" else {}
    )


def check(root):
    primary = skill_trials.check(root)
    coins = skill_coins.check(root)
    before = [r for r in primary if r["mode"] == "predict"]
    by_id = {r["id"]: r for r in before}
    metadata = json.loads((root / "metrics.json").read_text())
    guards = json.loads((root / "guard.json").read_text())
    assert guards["paired_to"] == metadata["rows_sha256"]
    assert guards["summary"] == compare(before, guards["results"])
    audits = json.loads((root / "audit.json").read_text())
    assert [a["id"] for a in audits] == [
        "random_card_00_predict",
        "random_coin_00_predict",
    ]
    for audit in audits:
        audit_matches(by_id[audit["id"].removesuffix("_predict")], audit)
    recovery = json.loads((root / "recovery.json").read_text())
    development = [
        json.loads(line)
        for line in (root / "push_development.jsonl").read_text().splitlines()
    ]
    recorded = {
        "guard": next(r for r in guards["results"] if r["id"] == recovery["case"]),
        "push": next(
            r["score"]
            for r in development
            if r["id"] == recovery["case"] and r["development"] == "push_relock"
        ),
    }
    for mode in skill_coins.MODES:
        report = recovery[mode]["report"]
        row = skill_trials.compact(recovery["case"], report)
        assert row["mode"] == mode
        assert row["sample"] == by_id[row["id"]]["sample"]
        for k in ("state_sha256", "control_sha256", "camera_sha256"):
            assert row["score"][k] == recorded[mode][k]
        audit_matches(row, recovery[mode]["audit"])
    resolution = json.loads((root / "resolution.json").read_text())
    for key, values in resolution.items():
        base = by_id[key.removesuffix("_predict")]
        matches = [
            r
            for r in values
            if r["step_us"] == base["sample"]["step_us"]
            and r["panels"] == base["sample"]["panels"]
        ]
        assert (
            len(matches) == 1
            and matches[0]["state_sha256"] == base["score"]["state_sha256"]
        )

    # IDs are local to each experiment. Compare the physical conditions.
    conditions = {json.dumps(r["sample"], sort_keys=True) for r in before + coins}
    assert len(conditions) == len(before) + len(coins) // 2
    rows = [json.loads(line) for line in (root / "auto.jsonl").read_text().splitlines()]
    assert len(rows) == 12
    for seed, row in enumerate(rows):
        key, sample = automatic(seed)
        assert row["id"] == key and row["sample"] == asdict(sample)
        assert row["mode"] == "push" and row["observations"] >= 2
        assert row["rim_push"] == (row["detected"] == "coin")
        score = row["score"]
        assert score["passed"] == (not score["failures"])
        if score["passed"]:
            assert row["detected"] == sample.kind and row["outcome"] == "confirmed"
            assert score["both_duty"] >= 0.995 and score["final_lift_mm"] >= 68
            assert score["final_error_mm"] <= 2.5 and score["settling_mm"] <= 1.5
        condition = json.dumps(row["sample"], sort_keys=True)
        assert condition not in conditions
        conditions.add(condition)
    passed = [row["score"] for row in rows if row["score"]["passed"]]
    print(
        "auto", dict(Counter(r["detected"] for r in rows)), len(passed), "/", len(rows)
    )
    if passed:
        print(
            "median final error (mm)", np.median([r["final_error_mm"] for r in passed])
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("reports/skills"))
    check(parser.parse_args().report)
