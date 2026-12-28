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
    "sweep/planned": 192,
    "sweep/sensor": 192,
    "relief/adaptive": 160,
    "relief/relieve": 160,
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
                        or label.startswith(("probe/", "corner_spin/", "sweep/"))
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
            label in ("stop", "sweep/sensor")
            or label.startswith(
                (
                    "response/",
                    "grips/",
                    "probe/",
                    "corner_spin/",
                    "relief/",
                    "late/",
                    "hold/",
                )
            )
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
        if "confirmed_budgets" in s:
            check_budgets(a, s["confirmed_budgets"])
        if "tip_draw_scenes" in s:
            assert s["tip_draw_scenes"] == sum(
                "tip_draw" in r["adjustment_actions"].split("|") for r in a
            )
            assert s["with_reposition"] == sum(int(r["placements"]) > 0 for r in a)
            assert s["with_nudge"] == sum(int(r["nudges"]) > 0 for r in a)
            for r in a:
                steps = (
                    r["adjustment_actions"].split("|")
                    if r["adjustment_actions"]
                    else []
                )
                assert len(steps) == int(r["nudges"])
                assert "tip_draw" not in steps or label in (
                    "corner_spin/guard",
                    "sweep/planned",
                    "sweep/sensor",
                )
        if label.startswith(("sweep/", "relief/", "late/", "hold/")):
            check_landings(a, s["landing"])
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


def check_budgets(rows, stats):
    ok = [r for r in rows if r["confirmed"] == "1"]
    assert stats["n"] == len(rows)
    assert stats["fraction"] == len(ok) / len(rows)
    assert stats["by_sign"] == [
        sum(int(r["sign"]) == side for r in ok) for side in (-1, 1)
    ]
    assert stats["no_placement"] == sum(int(r["placements"]) == 0 for r in ok)
    assert stats["first_pick_no_nudge"] == sum(
        int(r["pickup_attempts"]) == 1
        and int(r["placements"]) == 0
        and int(r["nudges"]) == 0
        for r in ok
    )
    for key in ("spin_attempts", "pickup_attempts", "spin_plus_extra_pickups"):
        for limit in (1, 2, 3):
            passed = []
            for r in rows:
                cost = (
                    int(r["spin_attempts"]) + int(r["pickup_attempts"]) - 1
                    if key == "spin_plus_extra_pickups"
                    else int(r[key])
                )
                passed.append(r["confirmed"] == "1" and 1 <= cost <= limit)
            assert stats[key]["scenes"][limit - 1] == sum(passed)
            assert stats[key]["both"][limit - 1] == sum(
                a and b for a, b in zip(passed[::2], passed[1::2], strict=True)
            )
    assert stats["both"] == stats["spin_attempts"]["both"][-1]


def check_landings(rows, scores):
    seen = 0
    recovered = 0
    unrecovered = 0
    failed = 0
    passed = 0
    confirmed = 0
    for r in rows:
        elapsed = int(r["elapsed_ms"])
        assert 0 < int(r["decision_prefix_ms"]) <= elapsed
        for key in ("motor_prefix_sha256", "position_prefix_sha256"):
            assert len(bytes.fromhex(r[key])) == 32
        drops, holds = (
            [int(x) for x in r[k].split("|") if x]
            for k in ("drops_ms", "verified_holds_ms")
        )
        for events in (drops, holds):
            assert events == sorted(set(events)) and all(
                0 < t <= elapsed for t in events
            )
        if holds:
            assert int(r["declared"])
        after = any(d < max(holds, default=0) for d in drops)
        last = any(d > max(holds, default=0) for d in drops)
        assert after == int(r["recovered_drop"])
        assert last == int(r["last_drop_unrecovered"])
        seen += bool(drops)
        recovered += after
        unrecovered += last
        failed += bool(drops) and not int(r["success"])
        passed += after and int(r["success"])
        confirmed += after and int(r["confirmed"])
    assert scores == {
        "returned": seen,
        "recovered": recovered,
        "unrecovered_last": unrecovered,
        "drop_failure": failed,
        "recovered_and_passed": passed,
        "recovered_and_confirmed": confirmed,
    }


def same_initial(a, b):
    for k in a:
        if k.startswith("target_") or k in (
            "id",
            "group",
            "pair",
            "sign",
            "mass_g",
            "com_mm",
            "mu",
            "x_mm",
            "y_mm",
            "yaw_rad",
        ):
            assert a[k] == b[k]


def check_contrast(candidate, reference, scores):
    """Recount changes directly from paired trial rows, without NumPy."""

    def measurements(rows):
        passed = [int(r["success"]) for r in rows]
        return {
            "success": passed,
            "both": [x * y for x, y in zip(passed[::2], passed[1::2], strict=True)],
            "confirmed": [int(r["confirmed"]) for r in rows],
            "safe": [int(r["full_safe"]) for r in rows],
            "first_full": [
                r["success"] == "1" and r["turn_pass"].startswith("1") for r in rows
            ],
            "second_prefix": [
                r["turn_pass"][1:2] == r["prefix_safe"][1:2] == "1" for r in rows
            ],
            "shaft_violation": ["shaft" in r["violations"].split("|") for r in rows],
            "elapsed_ms": [int(r["elapsed_ms"]) for r in rows],
        }

    a, b = map(measurements, (candidate, reference))
    assert set(a) == set(b) == set(scores)
    for name, stats in scores.items():
        x, y = a[name], b[name]
        n = len(x)
        assert n == len(y) == stats["n"]
        d = sum(x) - sum(y)
        if name == "elapsed_ms":
            assert [sum(x) / n, sum(y) / n] == stats["values"]
            assert d / n == stats["mean_difference"]
        else:
            assert [sum(x), sum(y)] == stats["values"]
            assert sum(i > j for i, j in zip(x, y, strict=True)) == stats["gains"]
            assert sum(i < j for i, j in zip(x, y, strict=True)) == stats["losses"]
            assert 100 * d / n == stats["mean_difference"]
        assert stats["ci95"][0] <= stats["ci95"][1]


def check_sweep(runs, scores):
    planned, sensor = runs["sweep/planned"], runs["sweep/sensor"]
    mismatch = []
    for a, b in zip(planned, sensor, strict=True):
        same_initial(a, b)
        assert b["decision_prefix_ms"] == b["elapsed_ms"]
        keys = ("decision_prefix_ms", "motor_prefix_sha256", "position_prefix_sha256")
        if any(a[k] != b[k] for k in keys):
            mismatch.append(int(a["id"]))
    assert scores["prefix"] == {
        "n": len(planned),
        "identical_prefix": len(planned) - len(mismatch),
        "mismatched_ids": mismatch,
    }
    assert scores["pose_seed"] == 39103382 and scores["grip_seed"] == 39103383
    if "decision_paths" in scores:
        paths = scores["decision_paths"]
        checks = {key: [] for key in paths}
        for i, (a, b) in enumerate(zip(planned, sensor, strict=True)):
            if i in mismatch:
                continue
            assert a["turn_pass"].startswith(b["turn_pass"])
            if b["sensor_stop"] == "1":
                if int(a["elapsed_ms"]) > int(b["elapsed_ms"]):
                    checks["shortened"].append(i)
                if b["full_safe"] == "0":
                    checks["stopped_after_violation"].append(i)
                if b["turn_pass"].endswith("0"):
                    checks["stopped_without_local_pass"].append(i)
            elif b["success"] == "1":
                checks["passed_without_stop"].append(i)
            if b["success"] > a["success"]:
                assert int(a["first_violation_ms"]) > int(b["elapsed_ms"])
                checks["avoided_later_violation"].append(i)
            if a["success"] > b["success"]:
                assert "1" in a["turn_pass"][len(b["turn_pass"]) :]
                checks["missed_later_pass"].append(i)
        assert checks == paths
    check_contrast(sensor, planned, scores["contrast"])


def check_probe(runs, scores):
    baseline, candidate = (runs["probe/" + name] for name in ("default", "fused"))
    assert len(baseline) == len(candidate) == scores["n"]
    check_contrast(candidate, baseline, scores["contrast"])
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


def check_first_decisions(rows, scores):
    first = [r for r in rows if r["turn_pass"]]
    valid = [r for r in first if r["turn_pass"][0] == r["prefix_safe"][0] == "1"]
    assert len(first) == scores["started"]
    assert sum(r["turn_pass"][0] == "1" for r in first) == scores["local_pass"]
    assert sum(r["sensor_votes"][0] == "1" for r in first) == scores["first_vote"]
    assert len(valid) == scores["prefix_pass"]
    assert (
        sum(r["sensor_votes"][0] == "1" for r in valid) == scores["voted_prefix_pass"]
    )


def check_intervention(rows, result):
    assert result["logged"] == sum(bool(r["max_advance_ms"]) for r in rows)
    assert result["advance_scenes"] == sum(
        int(r["max_advance_ms"] or 0) > 0 for r in rows
    )
    assert result["relief_scenes"] == sum(int(r["relief_ms"] or 0) > 0 for r in rows)
    assert result["relief_ms"] == sum(int(r["relief_ms"] or 0) for r in rows)


def check_response(runs, result):
    for group, select in (
        ("fault", lambda r: r["group"] in ("hardware", "recovery")),
        ("nominal", lambda r: r["group"] not in ("hardware", "recovery")),
        ("all", lambda r: True),
    ):
        both = [r for r in runs["response/calibrate"] if select(r)]
        old = [r for r in runs["response/adaptive"] if select(r)]
        stats = result[group]
        count(both, stats["calibrate"])
        count(old, stats["adaptive"])
        check_contrast(both, old, stats["contrast"])
        check_intervention(both, stats["applied"])
        check_first_decisions(both, stats["first_decisions"]["calibrate"])
        check_first_decisions(old, stats["first_decisions"]["adaptive"])
        if group == "all":
            continue
        keys = {
            (r["group"], r["pair"], r["sign"])
            for r in runs["response/lead"]
            if select(r)
        }
        for name, arm in result["factorial_" + group].items():
            rows = [
                r
                for r in runs["response/" + name]
                if (r["group"], r["pair"], r["sign"]) in keys
            ]
            assert len(rows) == len(keys)
            count(rows, arm["counts"])
            check_intervention(rows, arm["applied"])
            check_first_decisions(rows, arm["first_decisions"])


def check_relief(runs, scores):
    original, candidate = runs["relief/adaptive"], runs["relief/relieve"]
    mismatch = []
    for a, b in zip(original, candidate, strict=True):
        same_initial(a, b)
        for r in (a, b):
            assert r["decision_prefix_ms"] == r["elapsed_ms"]
            assert 0 < int(r["first_action_ms"]) <= int(r["elapsed_ms"])
            for k in ("pre_action_motor_sha256", "pre_action_position_sha256"):
                assert len(bytes.fromhex(r[k])) == 32
        keys = (
            "first_action_ms",
            "pre_action_motor_sha256",
            "pre_action_position_sha256",
        )
        if any(a[k] != b[k] for k in keys):
            mismatch.append(int(a["id"]))
    assert scores["onset"] == {
        "n": len(original),
        "identical_prefix": len(original) - len(mismatch),
        "mismatched_ids": mismatch,
    }
    check_contrast(candidate, original, scores["contrast"])
    check_intervention(candidate, scores["applied"])
    assert scores["applied"]["advance_scenes"] == 0
    check_first_decisions(original, scores["first_decisions"]["adaptive"])
    check_first_decisions(candidate, scores["first_decisions"]["relieve"])


def check_relief_receipt(path, source):
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["protocol_sha256"] == source["protocol_sha256"]
    assert (
        doc["eligible_archives"] == len(doc["rows"]) == source["raw_archives_checked"]
    )
    assert len({r["id"] for r in doc["rows"]}) == len(doc["rows"])
    assert set(doc["channels"]) == {
        "opening_request",
        "opening_angles",
        "direction",
        "exposure_ms",
        "near_rgb",
        "angles",
    }
    assert doc["maximum_absolute_error"] <= 1e-10
    samples = [r for r in doc["rows"] if r["status"] == "first_spin"]
    assert len(samples) == doc["first_spins"]
    assert len(samples) * 3440 == doc["commands_22d"]
    assert len(samples) * 86 == doc["close_frames"]
    for row in samples:
        assert row["opening_ms"] + 360 < row["spin_ms"]
        assert set(row["max_abs"]) == {
            "response",
            "calibration",
            "commands",
            "forecast",
            "state",
        }
        assert max(row["max_abs"].values()) <= doc["maximum_absolute_error"]
    times = doc.pop("timing")
    for key, count in (
        ("packet", 3440),
        ("turn_update", 3440),
        ("near_rgb", 86),
        ("packet_with_rgb", 86),
        ("opening", 1),
        ("forecast", 1),
    ):
        t = times[key]
        assert t["n"] == count * len(samples) and 0 <= t["over_ms"] <= t["n"]
        assert 0 <= t["median_us"] <= t["p99_us"] <= t["max_us"]
    return doc


def check_diagnostics(folder, meta):
    for batch in ("response", "relief"):
        key = batch + "/relieve"
        receipt = folder / f"{batch}_edge.json"
        if key in meta["sources"] and receipt.exists():
            source = meta["sources"][key]
            doc = check_relief_receipt(receipt, source)
            assert doc["batch"] == batch
            first = folder / f"{batch}_edge_trial1.json"
            if first.exists():
                assert doc == check_relief_receipt(first, source)
    clock = folder / "response_clock.json"
    if clock.exists():
        record = json.loads(clock.read_text(encoding="utf-8"))
        baseline = json.loads(
            (folder / "response_edge.json").read_text(encoding="utf-8")
        )
        assert record["manifest_sha256"] == baseline["manifest_sha256"]
        assert record["raw_after_ms"] == 15 and record["accepted_after_ms"] == 20
        assert (
            hashlib.sha256((folder / "response_clock.npz").read_bytes()).hexdigest()
            == record["traces_sha256"]
        )
        assert len(record["rows"]) == 2 * baseline["first_spins"]
        for mode in ("serial", "parallel"):
            items = [r for r in record["rows"] if r["mode"] == mode]
            assert [r["id"] for r in items] == [r["id"] for r in baseline["rows"]]
            assert max(r["max_abs"] for r in items) <= 1e-10
            assert record[mode]["n"] == baseline["commands_22d"]
            assert record[mode]["frame_slots"] == baseline["close_frames"]
            for key in (
                "n",
                "frame_slots",
                "image_done_after_target",
                "rgb_missed",
                "all_missed",
            ):
                assert record[mode][key] == sum(r[key] for r in items)
    files = [folder / "load_probe.json", folder / "load_release.json"]
    if any(p.exists() for p in files) and "probe" in meta:
        for p, ms in zip(files, (0, 175), strict=True):
            diag = json.loads(p.read_text(encoding="utf-8"))
            assert diag["probe_ms"] == 80 and diag["reversal_ms_before_probe"] == ms
            assert diag["model_sha256"] == meta["probe"]["model_sha256"]
            seen = set()
            for name, g in diag["groups"].items():
                source = meta["sources"][name]
                assert source["seed"] == g["seed"]
                assert g["n"] == len(g["rows"])
                for row in g["rows"]:
                    assert (
                        source["motor_replays"][row["archive"]] == row["archive_sha256"]
                    )
                    assert row["reference_position_max_abs"] <= 1e-9
                    seen.add(row["pose_sha256"])
                deltas = [
                    r["estimated_plus_mm"] - r["estimated_minus_mm"] for r in g["rows"]
                ]
                assert sum(d > 0 for d in deltas) == g["paired_difference"]["correct"]
                assert (
                    sum(
                        r["estimated_minus_mm"] < 0 < r["estimated_plus_mm"]
                        for r in g["rows"]
                    )
                    == g["both_correct"]
                )
            assert (
                len(seen)
                == diag["distinct_poses"]
                == sum(g["n"] for g in diag["groups"].values())
            )
    single = folder / "custom_pair.json"
    if single.exists():
        doc = json.loads(single.read_text(encoding="utf-8"))
        raw = (folder / "custom_pair.csv").read_bytes()
        assert doc["csv_sha256"] == hashlib.sha256(raw).hexdigest()
        assert (
            doc["verified"]["raw_archives_checked"] == 2
            and doc["verified"]["max_abs_error"] <= 1e-9
        )
        custom = list(csv.DictReader(raw.decode("utf-8").splitlines()))
        assert len(custom) == 2
        for case, row in zip(doc["protocol"]["cases"], custom, strict=True):
            assert case["sign"] == int(row["sign"])
            assert abs(case["z"][1] - float(row["com_mm"])) <= 1e-6
            assert int(row["success"]) == int(
                int(row["full_safe"])
                and int(row["transfer_gate"])
                and "1" in row["turn_pass"]
            )


def check_wrist(folder, meta, runs):
    path = folder / "wrist.json"
    if not path.exists():
        return
    report = json.loads(path.read_text(encoding="utf-8"))
    assert (
        report["summary_sha256"]
        == hashlib.sha256((folder / "summary.json").read_bytes()).hexdigest()
    )
    assert set(report["runs"]) == set(report["by_run"]) == set(runs)

    def check_block(items, total):
        holds = [hold for item in items for hold in item["holds"]]
        assert len(items) == total["archives"] and len(holds) == total["holds"]
        assert sum(not e["holds"] for e in items) == total["no_hold"]
        assert sum(len(h["interrupted_ms"]) for h in holds) == total["interrupted"]
        for k in (
            "attempts",
            "local_pass",
            "lost_in_moving_frame",
            "gained_in_moving_frame",
        ):
            assert sum(h[k] for h in holds) == total[k]
        for k in (
            "target_mrad",
            "joint_mrad",
            "wrist_mm",
            "palm_mm",
            "rotation_mrad",
            "max_pass_turn_delta",
        ):
            values = [h[k] for h in holds if h[k] is not None]
            assert all(0 <= v < float("inf") for v in values)
            assert max(values, default=None) == total[k]

    all_rows = []
    for key, rows in report["runs"].items():
        assert len({r["id"] for r in rows}) == len(rows)
        assert {r["archive"] for r in rows} == set(
            meta["sources"][key]["motor_replays"]
        )
        for row in rows:
            ref = runs[key][row["id"]]
            expected = f"{ref['group']}_{ref['pair']}_{int(ref['sign']):+d}.npz"
            assert row["archive"] == expected
            assert sum(h["attempts"] for h in row["holds"]) == int(ref["spin_attempts"])
            assert sum(h["local_pass"] for h in row["holds"]) == ref["turn_pass"].count(
                "1"
            )
            prev = 0
            for h in row["holds"]:
                assert prev <= h["start_ms"] < h["end_ms"] <= int(ref["elapsed_ms"])
                prev = h["end_ms"]
                if not h["interrupted_ms"]:
                    assert prev - h["start_ms"] == 80 + h["attempts"] * 3360
                assert 0 <= h["lost_in_moving_frame"] <= h["local_pass"]
                assert (
                    0 <= h["gained_in_moving_frame"] <= h["attempts"] - h["local_pass"]
                )
        check_block(rows, report["by_run"][key])
        all_rows += rows
    check_block(all_rows, report["all_archives"])


def validate(folder, partial=False):
    if not __debug__:
        raise RuntimeError("Enable assertions for evidence checks")
    meta = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    runs = table(folder / "episodes.csv", meta)
    pickup = table(folder / "pickup.csv", meta)
    assert set(meta["sources"]) == set(runs) | set(pickup)
    assert set(meta["groups"]) == set(runs)
    if not partial:
        assert meta["scope"] in ("core", "survey", "extended")
        desk_expected, pickup_expected = DESK, PICKUP
        if meta["scope"] == "survey":
            desk_expected = {
                k: v for k, v in DESK.items() if not k.startswith("relief/")
            }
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
    if "grips" in meta:
        check_contrast(
            runs["grips/random"], runs["grips/nominal"], meta["grips"]["contrast"]
        )
    if "corner_spin" in meta:
        check_contrast(
            runs["corner_spin/guard"],
            runs["corner_spin/base"],
            meta["corner_spin"]["contrast"],
        )
    check_diagnostics(folder, meta)
    check_wrist(folder, meta, runs)
    if (folder / "late_probe.csv").exists() or (folder / "late_probe.json").exists():
        from late_check import validate_late

        validate_late(folder, runs, pickup, same_initial, check_desk, check_contrast)
    if any(folder.glob("hold_*.*")):
        from hold_check import validate_hold

        validate_hold(
            folder,
            runs,
            pickup,
            same_initial,
            check_desk,
            check_contrast,
            check_first_decisions,
        )
    if "response" in meta:
        check_response(runs, meta["response"])
    if "corner_spin" in meta:
        for a, b in zip(
            runs["corner_spin/base"], runs["corner_spin/guard"], strict=True
        ):
            same_initial(a, b)
    if "relief" in meta:
        check_relief(runs, meta["relief"])
        if (folder / "relief_first.json").exists() or (
            folder / "relief_first.csv"
        ).exists():
            from relief_diagnostic import analysis as first_analysis

            assert first_analysis(folder) == json.loads(
                (folder / "relief_first.json").read_text(encoding="utf-8")
            )
    elif not partial:
        assert "relief/relieve" not in runs
    if "sweep" in meta:
        check_sweep(runs, meta["sweep"])
        if (folder / "paired_load.json").exists() or (
            folder / "paired_load.csv"
        ).exists():
            from paired_load import check

            check(folder)
        if (folder / "opposite_funnel.json").exists() or (
            folder / "opposite_attempts.csv"
        ).exists():
            from opposite_funnel import analysis

            assert analysis(folder) == json.loads(
                (folder / "opposite_funnel.json").read_text(encoding="utf-8")
            )
    elif not partial:
        assert "sweep/sensor" not in runs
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
