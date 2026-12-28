"""Summarize signed load estimates for preassigned, opposite-ballast pairs.

Consumes the already scored CSV in a separate process. The numerical pose
differences here are privileged diagnostics and never reach a controller.
Only the independent randomized tabletop sensor-stop cohort is included.
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

STUDY = "sweep/sensor"
SIZES = {"opposite": 24, "area": 24, "rim": 24, "hardware": 12, "drop": 12}
STATUSES = ("no_pair", "abstained", "wrong", "correct")
COORDINATES = ["start_" + k + "_mm" for k in "xyz"]
AXIS = ["start_n" + k for k in "xyz"]


def quantiles(values):
    values = sorted(v for v in values if v is not None)
    if not values:
        return None

    def at(p):
        a, b = divmod(p * (len(values) - 1), 1)
        i = int(a)
        return round(values[i] * (1 - b) + b * values[min(i + 1, len(values) - 1)], 5)

    return [at(0.5), at(0.95)]


def angle(a, b):
    cosine = sum(x * y for x, y in zip(a, b, strict=True)) / (
        math.hypot(*a) * math.hypot(*b)
    )
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def status(values):
    if None in values:
        return "no_pair"
    if 0.0 in values:
        return "abstained"
    return "correct" if values[0] < 0 < values[1] else "wrong"


def row(negative, positive):
    assert negative["sign"] == "-1" and positive["sign"] == "1"
    assert float(negative["com_mm"]) == -float(positive["com_mm"]) < 0
    assert int(negative["id"]) + 1 == int(positive["id"])
    for key in negative:
        if key.startswith("target_") or key in (
            "group",
            "pair",
            "x_mm",
            "y_mm",
            "yaw_rad",
            "mass_g",
            "mu",
        ):
            assert negative[key] == positive[key] != ""
    pair = (negative, positive)
    metrics = {
        "group": negative["group"],
        "pair": int(negative["pair"]),
        "negative_id": int(negative["id"]),
        "positive_id": int(positive["id"]),
        "com_abs_mm": float(positive["com_mm"]),
        "center_separation_mm": None,
        "axis_separation_deg": None,
    }
    complete = all(r["start_x_mm"] for r in pair)
    if complete:
        xyz = [[float(r[k]) for k in COORDINATES] for r in pair]
        axes = [[float(r[k]) for k in AXIS] for r in pair]
        metrics.update(
            center_separation_mm=round(math.dist(*xyz), 5),
            axis_separation_deg=round(angle(*axes), 5),
        )
    for ms in (80, 800):
        k = f"com_{ms}ms_mm"
        estimates = [float(r[k]) if r[k] else None for r in pair]
        label = status(estimates)
        assert (label != "no_pair") == complete
        metrics[f"negative_{ms}ms_mm"], metrics[f"positive_{ms}ms_mm"] = estimates
        metrics[f"status_{ms}ms"] = label
    metrics["both_passed"] = int(all(r["success"] == "1" for r in pair))
    metrics["both_confirmed"] = int(all(r["confirmed"] == "1" for r in pair))
    metrics["both_confirmed_with_extra_pickups"] = int(
        all(
            r["confirmed"] == "1"
            and int(r["pickup_attempts"]) + int(r["spin_attempts"]) - 1 <= 3
            for r in pair
        )
    )
    return metrics


def group(rows):
    state = {}
    for ms in (80, 800):
        k = f"status_{ms}ms"
        counts = {label: sum(r[k] == label for r in rows) for label in STATUSES}
        assert sum(counts.values()) == len(rows)
        exact = [r for r in rows if r[k] == "correct"]
        state[f"at_{ms}ms"] = counts | {
            "correct_and_both_passed": sum(r["both_passed"] for r in exact),
            "correct_and_both_confirmed": sum(r["both_confirmed"] for r in exact),
        }
    return {
        "pairs": len(rows),
        "both_started": sum(r["status_80ms"] != "no_pair" for r in rows),
        "initial_center_delta_mm_p50_p95": quantiles(
            r["center_separation_mm"] for r in rows
        ),
        "initial_axis_delta_deg_p50_p95": quantiles(
            r["axis_separation_deg"] for r in rows
        ),
        "both_passed": sum(r["both_passed"] for r in rows),
        "both_confirmed": sum(r["both_confirmed"] for r in rows),
        "both_confirmed_with_extra_pickups": sum(
            r["both_confirmed_with_extra_pickups"] for r in rows
        ),
        **state,
        "from_80ms_to_800ms": {
            k: {
                j: sum(r["status_80ms"] == k and r["status_800ms"] == j for r in rows)
                for j in STATUSES
            }
            for k in STATUSES
        },
    }


def analyze(folder):
    data = folder / "episodes.csv"
    meta = json.loads((folder / "summary.json").read_text())
    assert (
        meta["tables"]["episodes.csv"] == hashlib.sha256(data.read_bytes()).hexdigest()
    )
    with data.open(newline="") as f:
        samples = [r for r in csv.DictReader(f) if r["run"] == STUDY]
    assert len(samples) == 2 * sum(SIZES.values())
    assert [int(r["id"]) for r in samples] == list(range(len(samples)))
    pairs = [row(a, b) for a, b in zip(samples[::2], samples[1::2], strict=True)]
    report = {
        "study": STUDY,
        "results_sha256": meta["sources"][STUDY]["results_sha256"],
        "groups": {},
    }
    for key, n in {"all": len(pairs), **SIZES}.items():
        rows = [r for r in pairs if key == "all" or r["group"] == key]
        stats = group(rows)
        scores = meta["groups"][STUDY][key]
        assert stats["pairs"] == n == scores["n"] // 2
        assert stats["both_passed"] == scores["both"]
        assert stats["both_confirmed"] == scores["confirmed_budgets"]["both"]
        report["groups"][key] = stats
    return report, pairs


def check(folder):
    report, rows = analyze(folder)
    assert report == json.loads((folder / "paired_load.json").read_text())
    with (folder / "paired_load.csv").open(newline="") as f:
        published = list(csv.DictReader(f))
    assert published == [
        {k: "" if v is None else str(v) for k, v in r.items()} for r in rows
    ]


def publish(folder):
    report, rows = analyze(folder)
    (folder / "paired_load.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    with (folder / "paired_load.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    check(folder)
    for label, s in report["groups"].items():
        print(
            label,
            s["pairs"],
            s["both_started"],
            s["at_80ms"]["correct"],
            s["at_800ms"]["correct"],
            s["both_confirmed"],
        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use Python with assertions enabled")
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    publish(args.folder)
