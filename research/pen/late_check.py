"""Validate the three-arm timing test separately from the primary evaluation."""

import csv
import hashlib
import json
from collections import Counter

MODES = ("ontime", "late", "preview")


def desk_key(row):
    return tuple(float(row[k]) for k in ("x_mm", "y_mm", "yaw_rad"))


def inspect(row):
    mode = row["run"]
    if not row["turn_pass"]:
        assert row["decision"] == "no_spin"
        assert not row["frame3_delivered_ms"] and not row["sensor_max_error"]
        return
    flags = row["visible_at_80"]
    assert len(flags) == 3 and set(flags) <= {"0", "1"}
    assert (
        flags.count("1") == int(row["probe_frames"]) <= int(row["exposed_valid"]) <= 3
    )
    assert int(row["frame3_delivered_ms"]) == (80 if mode == "ontime" else 111)
    if mode != "ontime":
        assert flags[2] == "0"
    assert 0 <= float(row["sensor_max_error"]) <= 1e-10
    if mode != "preview":
        assert row["decision"] == "disabled"
    else:
        assert row["decision"] in (
            "used",
            "untrusted",
            "missing",
            "edge",
            "short",
            "orientation",
            "scale",
            "jump",
        )
        if row["decision"] == "used":
            assert flags == "110" and row["trusted_1"] == row["trusted_2"] == "1"
            for j in (1, 2):
                rings = set(row[f"rings_{j}"].split("|"))
                assert len(rings) >= 5 or {"0", "5"} <= rings
                assert float(row[f"fit_{j}_px"]) <= 0.50
    direction = int(row["direction"])
    assert abs(direction) == 1
    for key, t in (("before", 80), ("after", 800)):
        expected = float(row[key + "_axis_mm"]) * direction
        assert round(expected, 5) == float(row[f"com_{t}ms_mm"])
    for baseline in ("ontime", "late"):
        for kind in ("request", "motor", "angle"):
            key = f"vs_{baseline}_{kind}_"
            if not row[key + "first_deg"]:
                continue
            spans = [
                float(row[key + t + "_deg"])
                for t in ("first", "prearrival", "settle", "turn")
            ]
            assert 0 <= spans[0] and spans == sorted(spans)
            assert 0 <= int(row[key + "joint"]) < 22
            assert 80 <= int(row[key + "turn_ms"]) <= 3440
            if mode == baseline:
                assert spans[-1] == 0.0


def trace_check(path, meta, late):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == meta["trace_sha256"]
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [int(r["t_ms"]) for r in rows] == list(range(80, 3441))
    for key in ("request", "motor", "angle"):
        values = rows[1:] if key == "angle" else rows[:-1]
        for n, field in (
            (1, "first"),
            (31, "prearrival"),
            (240, "settle"),
            (3360, "turn"),
        ):
            peak = max(float(r[key + "_deg"]) for r in values[:n])
            assert peak == float(late[f"vs_ontime_{key}_{field}_deg"])
        maximum = max(values, key=lambda r: float(r[key + "_deg"]))
        assert maximum["t_ms"] == late[f"vs_ontime_{key}_turn_ms"]
        assert maximum[key + "_joint"] == late[f"vs_ontime_{key}_joint"]
        assert all(
            0 <= int(r[key + "_joint"]) < 22 and float(r[key + "_deg"]) >= 0
            for r in values
        )
    if late["prefix_match"] == "1":
        assert float(rows[0]["angle_deg"]) == 0.0
    assert not rows[-1]["request_deg"] and not rows[-1]["motor_deg"]


def validate_late(folder, runs, pickup, same_initial, check_desk, check_contrast):
    meta = json.loads((folder / "late_probe.json").read_text())
    path = folder / "late_probe.csv"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == meta["table_sha256"]
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 99 and meta["seed"] == 39103913
    assert len(meta["sources"]) == 9
    for key, source in meta["sources"].items():
        shard, mode = key.split("/")
        assert shard in ("original", "even", "odd") and mode in MODES
        expected = 1 if shard == "original" else 16
        assert (
            source["raw_archives_checked"] == len(source["motor_replays"]) == expected
        )
        assert source["max_abs_error"] <= 1e-9
        assert (
            sum(
                int(r["elapsed_ms"])
                for r in rows
                if r["shard"] == shard and r["run"] == mode
            )
            == source["audit_ms"]
        )
    for row in rows:
        inspect(row)
    origin = meta["historical_match"]
    pilot = [r for r in rows if r["shard"] == "original"]
    assert [r["run"] for r in pilot] == list(MODES) and all(
        r["id"] == "81" for r in pilot
    )
    trace_check(folder / "late_probe_trace.csv", meta, pilot[1])
    reference = runs["response/relieve"][81]
    for row in pilot:
        same_initial(row, reference)
    if origin["available"] and not any(origin["signals"].values()):
        assert origin["events_except_fit_time_equal"]
        for k in (
            "turn_pass",
            "prefix_safe",
            "sensor_votes",
            "elapsed_ms",
            "confirmed",
            "success",
        ):
            assert reference[k] == pilot[0][k]
    groups = {}
    for mode in MODES:
        current = sorted(
            [r for r in rows if r["run"] == mode and r["shard"] != "original"],
            key=lambda r: int(r["id"]),
        )
        groups[mode] = current
        assert [int(r["id"]) for r in current] == list(range(32))
        for i, r in enumerate(current):
            assert r["shard"] == ("even" if (i // 2) % 2 == 0 else "odd")
            assert r["group"] == "opposite" and int(r["pair"]) == i // 2
            assert float(r["mass_g"]) == 14 and float(r["mu"]) == 0.7
            assert int(r["sign"]) == (-1 if i % 2 == 0 else 1)
            assert float(r["com_mm"]) == 14 * int(r["sign"])
            assert desk_key(r) == desk_key(current[i ^ 1])
        data = meta["independent"][mode]
        check_desk(
            "late/" + mode, current, {"all": data["counts"], "opposite": data["counts"]}
        )
        diag = data["timing"]
        assert diag["n"] == 32 and diag["started"] == sum(
            bool(r["turn_pass"]) for r in current
        )
        assert diag["decision"] == dict(Counter(r["decision"] for r in current))
        active = [r for r in current if r["turn_pass"]]
        assert diag["two_earlier_fits"] == sum(
            r["visible_at_80"].startswith("11") for r in active
        )
        assert diag["two_trusted_fits"] == sum(
            r["trusted_1"] == r["trusted_2"] == "1" for r in active
        )
        assert diag["third_fitted"] == sum(bool(r["rings_3"]) for r in active)
        assert diag["third_absent_ids"] == [
            int(r["id"]) for r in active if not r["rings_3"]
        ]
        assert diag["preview_errors_px"] == [
            float(r["preview_mean_error_px"])
            for r in active
            if r.get("preview_mean_error_px")
        ]
        assert diag["changed_first_request"] == [
            int(r["id"])
            for r in active
            if r["prefix_match"] == "1"
            and float(r["vs_ontime_request_first_deg"]) > 1e-9
        ]
        assert diag["prefix_match"] == sum(int(r["prefix_match"]) for r in current)
        for key, test in (
            ("id_unconfirmed", lambda r: r["confirmed"] == "0"),
            ("id_failed", lambda r: r["success"] == "0"),
            ("id_used", lambda r: r["decision"] == "used"),
        ):
            assert diag[key] == [int(r["id"]) for r in current if test(r)]
        for t in (80, 800):
            estimates = [
                float(r[f"com_{t}ms_mm"]) * int(r["sign"])
                for r in current
                if r["turn_pass"]
            ]
            assert sum(x > 0 for x in estimates) == diag[str(t)]["signed_correct"]
            assert estimates.count(0) == diag[str(t)]["abstained"]
            correct = [
                (float(r[f"com_{t}ms_mm"] or 0) * int(r["sign"]) > 0) for r in current
            ]
            assert diag[str(t)]["correct_by_sign"] == [
                sum(correct[::2]),
                sum(correct[1::2]),
            ]
            assert diag[str(t)]["both_signs_correct"] == sum(
                a and b for a, b in zip(correct[::2], correct[1::2], strict=True)
            )
    for bundle in [pilot, *zip(*(groups[m] for m in MODES), strict=True)]:
        a, b, c = bundle
        for alt in (b, c):
            same_initial(a, alt)
            same = all(
                a[k] == alt[k]
                for k in (
                    "first_action_ms",
                    "pre_action_motor_sha256",
                    "pre_action_position_sha256",
                )
            )
            assert int(alt["prefix_match"]) == same
        if c["decision"] != "used" and b["prefix_match"] == c["prefix_match"] == "1":
            assert b["motor_prefix_sha256"] == c["motor_prefix_sha256"]
            assert b["position_prefix_sha256"] == c["position_prefix_sha256"]
    assert set(meta["contrasts"]) == {
        "late_minus_ontime",
        "preview_minus_late",
        "preview_minus_ontime",
    }
    for key, scores in meta["contrasts"].items():
        candidate, reference = key.split("_minus_")
        check_contrast(groups[candidate], groups[reference], scores)
    here = {desk_key(r) for r in groups["ontime"]}
    before = {
        desk_key(r) for src in (runs, pickup) for group in src.values() for r in group
    }
    assert len(here) == 16
    assert meta["novelty_csv_precision"] == {
        "unique": 16,
        "previous_unique": len(before),
        "exact_overlap": len(here & before),
    }
    print(
        "Third-frame timing verified separately on one historical case and 16 new pairs in three arms"
    )
