"""Locate losses between matched load reading and autonomous completion.

Read completed traces only. These stage counts never influence the policy.
The report distinguishes an early failed attempt from a failed episode.
"""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

STUDY = "sweep/sensor"
MODEL = "8fb2ad4b79345347053e210676dca39e1dc97c9ad01491cb3fcf7524c8ddb42f"
FORECAST = (
    "predicted_turns",
    "readable",
    "min_radius",
    "low_confidence",
    "motion_confidence",
    "brake_contact",
)
STAGES = ("assigned", "steady_hold", "started", "safe", "five", "braked", "confirmed")
INPUTS = ("episodes.csv", "paired_load.csv", "opposite_attempts.csv")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def gate_failures(f):
    # Mirror the frozen decision() thresholds. No search or fitting.
    checks = {
        "predicted_turns": abs(float(f["predicted_turns"]) - 5.0) < 0.06,
        "readable": float(f["readable"]) >= 8,
        "min_radius": float(f["min_radius"]) > 0.08,
        "low_confidence": float(f["low_confidence"]) >= 0.55,
        "motion_confidence": float(f["motion_confidence"]) >= 0.98,
        "brake_contact": float(f["brake_contact"]) > 0.95,
    }
    return [k for k in FORECAST if not checks[k]]


def phase(name):
    if name == "catch_radius":
        return "settle", 0, 240
    if name.startswith("brake_") or name == "com_span":
        return "brake", 2640, 3360
    rule, number = name.rsplit("_", 1)
    if (
        rule not in ("arc", "total", "radius", "mean", "support")
        or not 1 <= int(number) <= 5
    ):
        raise ValueError(f"Unknown scoring reason {name}")
    t = 240 + (int(number) - 1) * 480
    return f"turn_{number}", t, t + 480


def first_phase(reasons):
    # Per-circle summaries identify an interval, not the first crossing time.
    if not reasons:
        return "pass", "", ""
    return min((phase(k) for k in reasons), key=lambda stage: stage[1])


def stage_at(offset):
    if offset < 0:
        return "probe"
    if offset <= 240:
        return "settle"
    if offset <= 2640:
        return f"turn_{1 + (offset - 241) // 480}"
    return "brake"


def extract(row):
    turns = [e for e in row["events"] if e["state"] == "spin"]
    for j, (e, metric) in enumerate(zip(turns, row["spin"], strict=True), 1):
        begin = e["t"] + e["probe_ms"]
        violation = min(row["violations_ms"].values(), default=0)
        at = violation - begin if e["t"] < violation <= begin + 3360 else None
        forecast = e["forecast"]
        failed = gate_failures(forecast)
        assert bool(forecast["approved"]) == (not failed)
        reasons = metric["reasons"]
        earliest, lo, hi = first_phase(reasons)
        assert metric["success"] == (not reasons)
        assert metric["five"] == all(phase(r)[0] == "brake" for r in reasons)
        yield {
            "id": row["id"],
            "group": row["case"]["group"],
            "pair": row["case"]["pair"],
            "sign": row["case"]["sign"],
            "attempt": j,
            "probe_ms": e["probe_ms"],
            "score_origin_ms": begin,
            "first_local_failure": earliest,
            "phase_begin_ms": lo,
            "phase_end_ms": hi,
            "physical_reasons": "|".join(reasons),
            "physical_first_turn_min_radius": metric["cycles"][0][2],
            "physical_min_radius": metric["min_radius"],
            "physical_min_radius_ms": metric["critical_ms"],
            "physical_final_turns": metric["net"],
            "valid_turns": metric["valid"],
            "five": int(metric["five"]),
            "local_pass": int(metric["success"]),
            "first_limit_offset_ms": at,
            "first_limit_stage": stage_at(at) if at is not None else "",
            "prefix_safe": int(metric["prefix_safe"]),
            "retained": int(e["retained"]),
            **{k: forecast[k] for k in FORECAST},
            "forecast_rejections": "|".join(failed),
            "sensor_permit": int(forecast["approved"] and e["retained"]),
        }


def table(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def analysis(folder):
    meta = read(folder / "summary.json")
    episodes, pairs, attempts = [table(folder / name) for name in INPUTS]
    episodes = [r for r in episodes if r["run"] == STUDY and r["group"] == "opposite"]
    pairs = [r for r in pairs if r["group"] == "opposite"]
    assert len(episodes) == 48 and len(pairs) == 24
    assert all(r["status_800ms"] == "correct" for r in pairs)
    assert all(r["group"] == "opposite" for r in attempts)
    assert {r["id"] for r in attempts} == {r["id"] for r in episodes}
    outcomes, witnesses = [], []
    counts = Counter()
    for e in episodes:
        trials = [r for r in attempts if r["id"] == e["id"]]
        n = int(e["spin_attempts"])
        assert [int(r["attempt"]) for r in trials] == list(range(1, n + 1))
        assert "".join(r["local_pass"] for r in trials) == e["turn_pass"]
        assert "".join(r["prefix_safe"] for r in trials) == e["prefix_safe"]
        assert "".join(r["sensor_permit"] for r in trials) == e["sensor_votes"]
        for j, r in enumerate(trials, 1):
            assert r["sign"] == e["sign"] and r["pair"] == e["pair"]
            assert int(r["probe_ms"]) == (80 if j == 1 else 0)
            assert int(r["score_origin_ms"]) + (n - j + 1) * 3360 == int(
                e["elapsed_ms"]
            )
            why = r["physical_reasons"].split("|") if r["physical_reasons"] else []
            assert int(r["local_pass"]) == (not why)
            assert int(r["five"]) == (int(r["valid_turns"]) == 5)
            assert int(r["five"]) == all(phase(k)[0] == "brake" for k in why)
            assert (
                r["first_local_failure"],
                r["phase_begin_ms"],
                r["phase_end_ms"],
            ) == tuple(map(str, first_phase(why)))
            failed = gate_failures(r)
            assert r["forecast_rejections"] == "|".join(failed)
            assert int(r["sensor_permit"]) == (not failed and r["retained"] == "1")
            if r["first_limit_offset_ms"]:
                offset = int(r["first_limit_offset_ms"])
                assert int(r["score_origin_ms"]) + offset == int(
                    e["first_violation_ms"]
                )
                assert r["first_limit_stage"] == stage_at(offset)
            if r["local_pass"] == "1" and e["confirmed"] == "0" and e["success"] == "1":
                counts.update(failed)
        sequence = (
            True,
            bool(int(e["acquired"])),
            bool(int(e["transfer_gate"])),
            bool(int(e["full_safe"])),
            bool(int(e["five_before_brake"])),
            bool(int(e["success"])),
            bool(int(e["confirmed"])),
        )
        assert tuple(sorted(sequence, reverse=True)) == sequence
        outcomes.append(sequence)
        misses = [
            j
            for j, r in enumerate(trials, 1)
            if r["local_pass"] == "1" and r["sensor_permit"] == "0"
        ]
        if not sequence[-1]:
            witnesses.append(
                {
                    "pair": int(e["pair"]),
                    "id": int(e["id"]),
                    "sign": int(e["sign"]),
                    "first_excluded_at": STAGES[sequence.index(False)],
                    "first_limit_ms": int(e["first_violation_ms"])
                    if e["first_violation_ms"]
                    else None,
                    "physical_passes_without_permit": misses,
                    "initial_attempt_first_failure": trials[0]["first_local_failure"],
                }
            )
    stages = {}
    for j, name in enumerate(STAGES):
        keep = [r[j] for r in outcomes]
        both = [a and b for a, b in zip(keep[::2], keep[1::2], strict=True)]
        stages[name] = {
            "episodes": sum(keep),
            "pairs": sum(both),
            "excluded_pairs": [
                int(pairs[i]["pair"]) for i, ok in enumerate(both) if not ok
            ],
        }
    assert stages["confirmed"]["pairs"] == sum(int(p["both_confirmed"]) for p in pairs)
    first_errors = [r for r in attempts if r["attempt"] == "1" and r["phase_end_ms"]]
    by_origin = {
        "ending_by_720ms_including_probe": [],
        "window_crossing_720ms_including_probe": [],
    }
    for r in first_errors:
        start = int(r["probe_ms"]) + int(r["phase_begin_ms"])
        end = int(r["probe_ms"]) + int(r["phase_end_ms"])
        if end <= 720:
            by_origin["ending_by_720ms_including_probe"].append(int(r["id"]))
        elif start <= 720 < end:
            by_origin["window_crossing_720ms_including_probe"].append(int(r["id"]))
    return {
        "study": STUDY,
        "group": "opposite",
        "results_sha256": meta["sources"][STUDY]["results_sha256"],
        "observer_sha256": MODEL,
        "attempts_sha256": sha(folder / "opposite_attempts.csv"),
        "stages": stages,
        "attempts": len(attempts),
        "retained": sum(int(r["retained"]) for r in attempts),
        "five": sum(int(r["five"]) for r in attempts),
        "local_pass": sum(int(r["local_pass"]) for r in attempts),
        "approved": sum(int(r["sensor_permit"]) for r in attempts),
        "missed_on_all_valid_attempts": sum(
            r["sensor_permit"] == "0" and r["local_pass"] == "1" for r in attempts
        ),
        "gates_in_missed_episodes": dict(counts),
        "first_attempt_failed_by_720ms_after_probe": [
            int(r["id"])
            for r in attempts
            if r["attempt"] == "1"
            and r["phase_end_ms"]
            and int(r["phase_end_ms"]) <= 720
        ],
        **by_origin,
        "unconfirmed": witnesses,
    }


def export(root):
    folder = root / "evidence"
    source = root / STUDY / "results.jsonl"
    metadata = read(folder / "summary.json")
    assert sha(source) == metadata["sources"][STUDY]["results_sha256"]
    assert sha(Path(__file__).resolve().parents[2] / "models/turn_sense.npz") == MODEL
    rows = [
        a
        for r in map(json.loads, source.read_text().splitlines())
        if r["case"]["group"] == "opposite"
        for a in extract(r)
    ]
    with (folder / "opposite_attempts.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        out = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    report = analysis(folder)
    (folder / "opposite_funnel.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(report["stages"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Funnel audit requires verification")
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("outputs/v5"))
    export(parser.parse_args().root)
