"""Check the human measurements, static solve, RGB rollouts, contacts and paired trials."""

import csv
import json

import chop_chain
import chop_cues
import chop_design
import chop_human
import chop_loads
import chop_mat
import chop_mat_pause
import chop_mat_test
import chop_mat_trials
import chop_pickup
import chop_pickup_trials
import chop_record
import chop_registered
import chop_release
import chop_repeat
import chop_slip
import chop_sort
import chop_sort_trials
import chop_tail
import chop_turn
import chop_yaw
import numpy as np
from chop_diagram import extract
from chop_model import OUT


def check_bench(name):
    path = OUT / (name + ".json")
    report = json.loads(path.read_text())
    groups = {}
    n = report["samples"]
    for r in report["results"]:
        groups.setdefault(r["mode"], []).append(r)
        if r["passed"]:
            assert (
                r["physical_limits_ok"]
                and r["human_grip_criteria"]
                and r["continuous_grip_above_1mm"]
            )
            assert r["above_1mm_ms"] >= 1500.0 and r["goal_error_mm"] < 6.0
            if "table_ms" in r:
                assert r["table_ms"] <= r["last_grip_ms"]
    assert set(groups) == set(report["stats"])
    common = None
    for k, rows in groups.items():
        rows.sort(key=lambda r: r["index"])
        info = report["stats"][k]
        assert info["tests"] == n == len(rows)
        assert [r["index"] for r in rows] == list(range(n))
        positions = [r["start_offset_mm"] for r in rows]
        if common is None:
            common = positions
        assert positions == common
        assert np.max(np.abs(positions)) <= report["xy_uniform_plus_minus_mm"]
        assert info["success"] == sum(r["passed"] for r in rows)
        assert info["rejected"] == sum("reason" in r for r in rows)
        if "pose_success" in info:
            assert info["pose_success"] == sum(
                r["passed"] and r["max_rotation_deg"] <= 20.0 for r in rows
            )
        assert info["lift65"] == sum(r.get("rise_mm", 0) > 65.0 for r in rows)
    if name == "balance":
        for k in ("mixed", "2mm", "3mm"):
            for a, b in zip(groups["landing_" + k], groups["balanced_" + k]):
                assert a.get("coefficient") == b.get("coefficient")
                assert a.get("command_shift_m") == b.get("command_shift_m")
        assert report["stats"]["balanced_mixed"]["pose_success"] >= 0.90 * n
    if name == "paired":
        assert report["mask_accepted"] == 0 and report["mask_challenges"] == n
        assert (
            report["stats"]["left_rgb"]["success"] > report["stats"]["blind"]["success"]
        )
    print(
        name,
        len(report["results"]),
        "rollouts, starting positions and metrics checked.",
        flush=True,
    )


def check_tabletop():
    """Recompute all optical decisions and every 2 kHz state of the pickups."""
    import chop_forward
    import chop_scan
    import chop_scan_trials
    import chop_wrist
    import chop_wrist_test

    for profile in chop_pickup.NAMES:
        chop_pickup.record(profile, check=True)
    hard = chop_registered.record(check=True)
    chop_mat.record(check=True)
    padded = chop_mat.record(check=True, guided=True)
    sorted_trial = chop_sort.record(check=True)
    assert sorted_trial["sorting"]["index_only"]
    assert sorted_trial["registration"]["time_ms"] == 9100
    chop_mat_test.check()
    chop_pickup_trials.check()
    chop_mat_trials.check()
    chop_mat_pause.check()
    chop_sort_trials.check()
    chop_scan.record(check=True)
    chop_scan_trials.check()
    chop_wrist.record(check=True)
    chop_wrist_test.check()
    chop_forward.record(check=True)
    for trial, path, key in (
        (hard, chop_pickup_trials.OUTPUT, "registered_flick"),
        (padded, chop_mat_trials.OUTPUT, "rgb_flick"),
    ):
        case = json.loads(path.read_text())["cases"][0]
        note = trial["registration"]
        assert all(case[k] == v for k, v in note["source"].items())
        assert note["command_mm_deg"] == case.get("revised_pinch", case)["correction"]
        assert case[key]["free_ms"] == trial["flick"]["free_ms"]
        for metric in ("goal_error_mm", "clearance_mm", "max_rotation_deg"):
            assert case[key][metric] == trial["transfer"][metric]


def check():
    chop_human.check()
    chop_design.check()
    for plan in chop_record.PLANS:
        chop_record.check(True, plan)
    for plan in ("pick", "balanced", "tail"):
        chop_loads.audit(True, plan)
    expected, _ = extract()
    with (OUT / "force_components.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == len(expected)
    for row, sample in zip(rows, expected):
        for k, v in sample.items():
            if isinstance(v, str):
                assert v == row[k]
            else:
                np.testing.assert_allclose(float(row[k]), v, atol=1.0e-9)
    for name in (
        "paired",
        "friction",
        "sensitivity",
        "validation",
        "balance",
        "ablation",
        "supports",
        "retraction",
        "envelope",
    ):
        check_bench(name)
    chop_turn.record(True)
    chop_yaw.check()
    chop_tail.check()
    chop_slip.record(check=True)
    chop_chain.record(check=True)
    chop_chain.record(check=True, cycle=chop_chain.BRISK)
    chop_chain.record(check=True, cycle=chop_chain.PLACED)
    chop_release.audit(check=True)
    chop_repeat.check()
    chop_repeat.check(fresh=True)
    chop_repeat.check(physics=True)
    chop_repeat.check(placed=True)
    chop_repeat.check(placed=True, physics=True)
    chop_repeat.check(placed=True, mixed=True)
    chop_cues.check()
    check_tabletop()


if __name__ == "__main__":
    check()
