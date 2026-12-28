"""Paired agreement of the *first* stop decisions in the frozen replication.

This descriptive diagnostic never changes a decision. It excludes repeat
turns and reads exclusively from the two completed arms of seed 39103561.
"""

import argparse
import csv
import json
import statistics
from collections import Counter
from pathlib import Path

from opposite_funnel import FORECAST, MODEL, gate_failures, read, sha, table

ARMS = ("adaptive", "relieve")


def first(row):
    e = next((s for s in row["events"] if s["state"] == "spin"), None)
    if e is None:
        assert not row["spin"]
        return {}
    s = row["spin"][0]
    assert e["probe_ms"] == 80 and "min_radius" in s
    forecast = e["forecast"]
    assert forecast["approved"] == (not gate_failures(forecast))
    return {
        "retained": int(e["retained"]),
        "actual_min_radius": s["min_radius"],
        **{k: forecast[k] for k in FORECAST},
    }


def extract(a, b):
    assert a["case"] == b["case"] and a["id"] == b["id"]
    item = {"id": a["id"], **{k: a["case"][k] for k in ("group", "pair", "sign")}}
    for name, row in zip(ARMS, (a, b), strict=True):
        metrics = first(row)
        for key in ("retained", "actual_min_radius", *FORECAST):
            item[f"{name}_{key}"] = metrics.get(key)
    return item


def agreement(a, b):
    return {
        "n": len(a),
        "both": sum(x and y for x, y in zip(a, b, strict=True)),
        "adaptive_only": sum(x and not y for x, y in zip(a, b, strict=True)),
        "relieve_only": sum(y and not x for x, y in zip(a, b, strict=True)),
        "neither": sum(not x and not y for x, y in zip(a, b, strict=True)),
    }


def detail(items, arm):
    counts = Counter()
    actual, forecast, accepted = [], [], []
    for entry in items:
        current = entry[arm]
        counts.update(current["failed"])
        actual.append(float(current["actual_min_radius"]))
        forecast.append(float(current["min_radius"]))
        accepted.append(current["vote"])
    return {
        "accepted": sum(accepted),
        "rejections": dict(sorted(counts.items())),
        "actual_radius_median": statistics.median(actual) if actual else None,
        "forecast_radius_median": statistics.median(forecast) if forecast else None,
        "radius_mae": statistics.mean(
            abs(x - y) for x, y in zip(actual, forecast, strict=True)
        )
        if actual
        else None,
    }


def group(items):
    starts = [x for x in items if x["matched"] and all(x[k]["started"] for k in ARMS)]
    valid = [x for x in starts if all(x[k]["valid"] for k in ARMS)]
    return {
        "n": len(items),
        "matched": sum(x["matched"] for x in items),
        "both_started": len(starts),
        "both_first_valid_ids": [x["id"] for x in valid],
        "first_valid": agreement(*[[x[k]["valid"] for x in starts] for k in ARMS]),
        "permit_if_both_valid": agreement(
            *[[x[k]["vote"] for x in valid] for k in ARMS]
        ),
        **{k: detail(valid, k) for k in ARMS},
    }


def novelty(current, previous):
    """Compare assigned tabletop poses and material tuples at CSV precision."""

    def compare(keys):
        def value(row):
            return tuple(
                abs(float(row[k])) if k == "com_mm" else float(row[k]) for k in keys
            )

        first = {value(r) for r in current}
        baseline = {value(r) for r in previous}
        return {
            "unique": len(first),
            "previous_unique": len(baseline),
            "exact_overlap": len(first & baseline),
        }

    return {
        "table_xy_yaw": compare(("x_mm", "y_mm", "yaw_rad")),
        "mass_absolute_offset_friction": compare(("mass_g", "com_mm", "mu")),
    }


def analysis(folder):
    meta = read(folder / "summary.json")
    sources = {k: meta["sources"]["relief/" + k] for k in ARMS}
    assert all(item["seed"] == 39103561 for item in sources.values())
    episodes = table(folder / "episodes.csv")
    cohorts = [[r for r in episodes if r["run"] == "relief/" + k] for k in ARMS]
    rows = table(folder / "relief_first.csv")
    assert len(rows) == 160
    data = []
    prefix = (
        "first_action_ms",
        "pre_action_motor_sha256",
        "pre_action_position_sha256",
    )
    for i, (a, b, raw) in enumerate(zip(*cohorts, rows, strict=True)):
        assert int(a["id"]) == i
        assert all(a[k] == b[k] == raw[k] for k in ("id", "group", "pair", "sign"))
        entry = {
            "id": i,
            "group": a["group"],
            "matched": all(a[k] == b[k] for k in prefix),
        }
        for arm, r in zip(ARMS, (a, b), strict=True):
            obs = {
                k: raw[f"{arm}_{k}"]
                for k in ("retained", "actual_min_radius", *FORECAST)
            }
            started = bool(r["turn_pass"])
            valid = r["turn_pass"].startswith("1") and r["prefix_safe"].startswith("1")
            vote = r["sensor_votes"].startswith("1")
            failed = []
            if started:
                failed = gate_failures(obs)
                if not int(obs["retained"]):
                    failed.append("retained")
                assert vote == (not failed)
                if valid:
                    assert float(obs["actual_min_radius"]) > 0.08
            else:
                assert not any(obs.values())
            entry[arm] = {
                **obs,
                "started": started,
                "valid": valid,
                "vote": vote,
                "failed": failed,
            }
        data.append(entry)
    for arm in ARMS:
        first_stats = meta["relief"]["first_decisions"][arm]
        assert first_stats["started"] == sum(r[arm]["started"] for r in data)
        assert first_stats["prefix_pass"] == sum(r[arm]["valid"] for r in data)
        assert first_stats["voted_prefix_pass"] == sum(
            r[arm]["valid"] and r[arm]["vote"] for r in data
        )
    result = {
        name: group([r for r in data if name == "all" or r["group"] == name])
        for name in ("all", "hardware", "recovery")
    }
    assert result["all"]["matched"] == meta["relief"]["onset"]["identical_prefix"]
    return {
        "seed": 39103561,
        "novelty_csv_precision": novelty(
            cohorts[0],
            [r for r in episodes if not r["run"].startswith("relief/")]
            + table(folder / "pickup.csv"),
        ),
        "results_sha256": {k: v["results_sha256"] for k, v in sources.items()},
        "observer_sha256": MODEL,
        "first_sha256": sha(folder / "relief_first.csv"),
        "groups": result,
    }


def publish(root):
    folder = root / "evidence"
    meta = read(folder / "summary.json")
    assert sha(Path(__file__).resolve().parents[2] / "models/turn_sense.npz") == MODEL
    samples = []
    for arm in ARMS:
        source = root / "relief" / arm / "results.jsonl"
        assert sha(source) == meta["sources"]["relief/" + arm]["results_sha256"]
        samples.append(list(map(json.loads, source.read_text().splitlines())))
    rows = [extract(a, b) for a, b in zip(*samples, strict=True)]
    with (folder / "relief_first.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    doc = analysis(folder)
    (folder / "relief_first.json").write_text(
        json.dumps(doc, indent=2, allow_nan=False) + "\n"
    )
    print(
        "First stop votes on paired valid attempts",
        doc["groups"]["all"]["permit_if_both_valid"],
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Diagnostic requires assertions")
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("outputs/v5"))
    publish(p.parse_args().root)
