"""Check published evidence with standard Python. Raw replay uses hand_audit.py."""

import argparse
import csv
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path

DESK = {
    "desk": 640,
    "forget": 352,
    "slow": 352,
    "pulse": 352,
    "stop": 352,
    "response/adaptive": 288,
    "response/calibrate": 288,
    "response/lead": 92,
    "response/relieve": 92,
    "grips/nominal": 96,
    "grips/random": 96,
    "probe/default": 96,
    "probe/fused": 96,
    "corner_spin/base": 48,
    "corner_spin/guard": 48,
}
PICKUP = {
    "pickup": 800,
    "guidance/predict": 384,
    "guidance/last": 384,
    "guidance/long": 384,
    "guidance/loose": 384,
    "guidance/fixed": 384,
    "corners/base": 96,
    "corners/guard": 96,
}


def table(path, meta):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == meta["tables"][path.name], (
        path
    )
    runs = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            runs[r["run"]].append(r)
    for label, rows in runs.items():
        assert [int(r["id"]) for r in rows] == list(range(len(rows))), label
        seen = set()
        for a, b in zip(rows[::2], rows[1::2], strict=True):
            assert (a["sign"], b["sign"]) == ("-1", "1")
            assert float(a["com_mm"]) == -float(b["com_mm"]) < 0
            for key in ("mass_g", "mu", "x_mm", "y_mm", "yaw_rad", "group", "pair"):
                assert a[key] == b[key], (label, key)
            for key in a:
                if key.startswith("target_"):
                    assert a[key] == b[key] and bool(a[key]) == (
                        label == "grips/random"
                        or label.startswith(("probe/", "corner_spin/"))
                    )
            token = a["group"], a["pair"]
            assert token not in seen
            seen.add(token)
    return runs


def count(rows, scores):
    assert scores["n"] == len(rows) > 0
    passed = [int(r["success"]) for r in rows]
    assert scores["success"] == sum(passed)
    if "final_height_mm" in rows[0]:
        assert scores["ended_below_desk"] == sum(
            float(r["final_height_mm"]) < 0 for r in rows
        )
    assert scores["both"] == sum(
        x * y for x, y in zip(passed[::2], passed[1::2], strict=True)
    )


def check_desk(label, rows, stats):
    for r in rows:
        passes, prefix, votes = (
            r[k] for k in ("turn_pass", "prefix_safe", "sensor_votes")
        )
        assert set(passes + prefix + votes) <= {"0", "1"}
        assert len(passes) == len(prefix) == len(votes) == int(r["spin_attempts"]) <= 3
        assert "01" not in prefix
        assert 0 <= int(r["pickup_attempts"]) <= 3 and 0 <= int(r["nudges"]) <= 5
        safe = not r["violations"]
        assert safe == bool(int(r["full_safe"])) == (not r["first_violation_ms"])
        assert 0 < int(r["elapsed_ms"]) <= 60000
        assert (passes.find("1") + 1) == int(r["first_local_pass"] or 0)
        assert (votes.find("1") + 1) == int(r["first_vote"] or 0)
        if safe:
            assert prefix == "1" * len(passes)
        approved = bool(int(r["transfer_gate"]))
        assert not approved or (int(r["acquired"]) and passes)
        passed = safe and approved and "1" in passes
        assert int(r["success"]) == passed
        assert not passed or int(r["five_before_brake"])
        stop = (
            label == "stop"
            or label.startswith(("response/", "grips/", "probe/", "corner_spin/"))
        ) and "1" in votes
        assert stop == int(r["sensor_stop"])
        if stop:
            assert votes.index("1") == len(votes) - 1
        assert int(r["confirmed"]) == (stop and passed and passes[-1] == "1")
    assert set(stats) == {"all", *(r["group"] for r in rows)}
    for group, s in stats.items():
        a = [r for r in rows if group == "all" or r["group"] == group]
        count(a, s)
        assert s["by_sign"] == [
            sum(int(r["success"]) for r in a if int(r["sign"]) == sign)
            for sign in (-1, 1)
        ]
        if "success_no_placement" in s:
            assert s["success_no_placement"] == sum(
                int(r["success"]) and not int(r["placements"]) for r in a
            )
            assert s["success_first_pick_no_nudge"] == sum(
                int(r["success"])
                and int(r["pickup_attempts"]) == 1
                and not int(r["placements"])
                and not int(r["nudges"])
                for r in a
            )
        assert (
            s["median_s"] == statistics.median(int(r["elapsed_ms"]) for r in a) / 1000
        )
        assert s["within_full_safe"] == [
            sum(int(r["success"]) and "1" in r["turn_pass"][:j] for r in a)
            for j in (1, 2, 3)
        ]
        assert s["within_prefix_safe"] == [
            sum(
                any(
                    x == p == "1"
                    for x, p in zip(r["turn_pass"][:j], r["prefix_safe"][:j])
                )
                for r in a
            )
            for j in (1, 2, 3)
        ]
        for field, key in (
            ("full_safe", "safety_ok"),
            ("transfer_gate", "transfer_gate"),
            ("sensor_stop", "sensor_stop"),
            ("confirmed", "confirmed"),
        ):
            assert sum(int(r[field]) for r in a) == s[key]


def check_probe(runs, scores):
    baseline, candidate = (runs["probe/" + name] for name in ("default", "fused"))
    assert len(baseline) == len(candidate) == scores["n"]
    for a, b in zip(baseline, candidate, strict=True):
        for key in a:
            if key.startswith(("start_", "target_")) or key in (
                "id",
                "pair",
                "group",
                "sign",
                "mass_g",
                "com_mm",
                "mu",
                "x_mm",
                "y_mm",
                "yaw_rad",
                "probe_frames",
            ):
                assert a[key] == b[key]
        if a["com_80ms_mm"] and int(a["probe_frames"]) >= 2:
            assert a["com_80ms_mm"] == b["com_80ms_mm"]
    for name, rows in (("default", baseline), ("fused", candidate)):
        samples = [r for r in rows if r["com_80ms_mm"]]
        assert len(samples) == scores["paired_samples"]
        for view in ("all", "missing"):
            group = [r for r in samples if view == "all" or int(r["probe_frames"]) < 2]
            for direction, key in ((0, "both_signs"), (-1, "minus"), (1, "plus")):
                x = [r for r in group if direction == 0 or int(r["sign"]) == direction]
                vals = [int(r["sign"]) * float(r["com_80ms_mm"]) for r in x]
                s = scores[name][view][key]
                assert len(vals) == s["n"]
                assert sum(v > 0 for v in vals) == s["correct"]
                assert sum(v < 0 for v in vals) == s["wrong"]
                assert vals.count(0) == s["abstained"]
                assert sum(int(r["success"]) for r in x) == s["success"]
                if vals:
                    mae = statistics.mean(
                        abs(float(r["com_80ms_mm"]) - float(r["com_mm"])) for r in x
                    )
                    assert abs(mae - s["mae_mm"]) < 6e-6


def validate(folder, partial=False):
    if not __debug__:
        raise RuntimeError("Enable assertions for evidence checks")
    meta = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    runs = table(folder / "episodes.csv", meta)
    pickup = table(folder / "pickup.csv", meta)
    assert set(meta["sources"]) == set(runs) | set(pickup)
    assert set(meta["groups"]) == set(runs)
    if not partial:
        assert meta["scope"] in ("core", "extended")
        desk_expected, pickup_expected = DESK, PICKUP
        if meta["scope"] == "core":
            desk_expected = {k: v for k, v in DESK.items() if "/" not in k}
            pickup_expected = {
                k: v for k, v in PICKUP.items() if not k.startswith("corners/")
            }
        assert {k: len(v) for k, v in runs.items()} == desk_expected
        assert {
            k: len(v) for k, v in pickup.items() if k != "extensions"
        } == pickup_expected
    assert len(pickup["extensions"]) == 2 * sum(
        n
        for group in ("area", "rim", "mixed")
        for route, n in meta["pickup"]["coverage"][group]["routes"].items()
        if route not in ("direct", "regrip")
    )
    for label, rows in runs.items():
        check_desk(label, rows, meta["groups"][label])
    if "probe" in meta:
        check_probe(runs, meta["probe"])
    elif not partial:
        assert "probe/fused" not in runs
    for label, rows in pickup.items():
        scores = meta["pickup"][label]
        count(rows, scores)
        for r in rows:
            assert int(r["success"]) == all(
                int(r[k]) for k in ("safe", "held", "declared")
            )
        assert scores["within"] == [
            sum(int(r["success"]) and int(r["tries"]) <= j for r in rows)
            for j in (1, 2, 3)
        ]
    print(
        sum(map(len, runs.values())),
        "desk scenes,",
        sum(map(len, pickup.values())),
        "pickup scenes",
    )
    print(
        "Full-safe cumulative successes",
        meta["groups"]["desk"]["all"]["within_full_safe"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path, nargs="?", default=Path("reports/pen"))
    p.add_argument("--partial", action="store_true")
    opt = p.parse_args()
    validate(opt.folder, opt.partial)
