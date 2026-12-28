"""Cross-check compact evidence without the local MuJoCo trajectories."""

import argparse
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
import skill_coins
import skill_cycles
import skill_incidents
import skill_pairs
import skill_pause
import skill_probe
import skill_timestep
import skill_timing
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


def check_handoff(root):
    from skill_handoff import finger_ok
    from skill_world import Sample

    record = json.loads((root / "handoff.json").read_text())
    report = record["report"]
    score = report["score"]
    assert report["sample"] == asdict(Sample(kind="coin"))
    assert score["passed"] and not score["failures"] and score["pickup"]["passed"]
    assert score["steps"] == 8 * report["times_ms"]["end"]
    assert score["unsupported_steps"] == 0 and score["shared_ms"] >= 100
    a, b = score["shared_window_ms"]
    assert b - a == score["shared_ms"] and a < report["times_ms"]["open"] < b
    assert score["left_min_n"] > 0.03 and score["right_max_n"] == 0
    assert score["error_mm"] <= 2.5 and score["normal_deg"] <= 8
    assert record["audit"]["reconstructed"]["qpos"] == score["state_sha256"]
    assert record["audit"]["reconstructed"]["rgb"] == score["camera_sha256"]
    tests = record["audit"]["faults"]
    assert sorted(k for k, v in tests.items() if not v["opened"]) == [
        "align_left_wrist",
        "rim_encoders",
        "rim_wrist",
        "trim_wrist",
    ]
    assert sorted(k for k, v in tests.items() if v["opened"]) == [
        "back_wrist",
        "restore_wrist",
    ]
    closed = [s for s in report["policy"]["wrist"] if s["stage"] == "rim"]
    assert [s["ms"] - report["times_ms"]["rim"] for s in closed] == [700, 760]
    assert finger_ok([s["gap_mm"] for s in closed])
    empty = json.loads((root / "empty.json").read_text())
    assert [r["step_us"] for r in empty] == [250, 125, 62.5]
    for test in empty:
        assert not finger_ok([test["gap_mm"][k] for k in ("700", "760")])
    print(
        "handoff",
        score["steps"],
        "steps",
        score["shared_ms"],
        "ms shared",
        len(tests),
        "faults",
    )


def check_return(root):
    from skill_handoff import finger_ok
    from skill_pairs import COUNT, SEED, conditions

    first = json.loads((root / "handoff.json").read_text())["report"]
    record = json.loads((root / "return.json").read_text())
    report = record["report"]
    score = report["score"]
    t = report["times_ms"]
    assert report["sample"] == first["sample"] and first["score"] == score["handoff"]
    assert score["passed"] and not score["failures"] and score["unsupported_steps"] == 0
    assert t["ret_wait"] == first["times_ms"]["end"] and t["ready"] + 200 == t["end"]
    assert (
        score["steps"] == t["end"] * 8
        and score["frames"] == first["score"]["frames"] + score["wrist_pairs"]
    )
    a, b = score["shared_window_ms"]
    assert b - a == score["shared_ms"] >= 100 and a < t["ret_open"] < b
    assert score["right_min_n"] > 0.03 and score["left_max_n"] == 0
    assert score["body_error_rad"] <= 0.002 and score["hand_command_error_rad"] <= 1e-13
    assert (
        score["normal_deg"] <= 8
        and score["error_mm"] <= 2.5
        and score["settling_mm"] <= 0.35
    )
    assert score["peak_digit_n"] <= 2.75 and max(score["overlap_mm"][1:]) <= 0.16
    rows = report["policy"]["return"]
    assert len(rows) == score["wrist_pairs"] and all(
        r["used_ms"] - r["ms"] >= 40 for r in rows
    )
    assert [r["ms"] - t["ready"] for r in rows[-2:]] == [80, 150]
    assert all(
        r["fit"]["accepted"] and r["comparison"]["accepted"] for r in rows if "fit" in r
    )
    assert finger_ok([r["gap_mm"] for r in rows if r["stage"] == "ret_rim"])
    empty = json.loads((root / "empty_right.json").read_text())
    assert [r["step_us"] for r in empty] == [250, 125, 62.5]
    for test in empty:
        assert not finger_ok([test["gap_mm"][k] for k in ("700", "760")])
    audit = record["audit"]
    for key, label in (("qpos", "state"), ("rgb", "camera")):
        assert audit["reconstructed"][key] == score[label + "_sha256"]
    tests = audit["faults"]
    assert len(tests) == 11
    assert {k for k, r in tests.items() if r["left_opened"]} == {
        "ready_wrist",
        "ready_frozen",
    }
    for key in ("ret_align_wrist", "ret_rim_wrist", "ret_rim_encoders"):
        assert tests[key]["opened"] and not tests[key]["left_opened"]
    dev = [
        json.loads(line)
        for line in (root / "approach_development.jsonl").read_text().splitlines()
    ]
    source = dict(conditions(SEED, COUNT))
    assert [row["id"] for row in dev] == ["nominal", "random_coin_00", "random_coin_04"]
    for row in dev:
        assert row["sample"] == (
            first["sample"] if row["id"] == "nominal" else asdict(source[row["id"]])
        )
        assert row["standoff_mm"] == 40 and row["score"]["passed"] == (
            not row["score"]["failures"]
        )
    print(
        "return",
        score["steps"],
        "steps",
        score["shared_ms"],
        "ms shared",
        len(tests),
        "faults",
    )


def check_continuation(root, name="continuation", source="return"):
    from dual_pass import BALANCED_EMPTY_MM, aperture_ok
    from skill_handoff import finger_ok

    baseline = json.loads((root / (source + ".json")).read_text())["report"]
    data = json.loads((root / (name + ".json")).read_text())
    r = data["report"]
    audit = data["audit"]
    score = r["score"]
    t = r["times_ms"]
    assert r["sample"] == baseline["sample"] and score["return"] == baseline["score"]
    assert (
        score["steps"] == 8 * t["end"]
        and t["demo_align"] == baseline["times_ms"]["end"]
    )
    assert score["frames"] == len(r["policy"]["demo"]) + baseline["score"]["frames"]
    assert score["passed"] == (not score["failures"])
    assert score["within_old_0.08_mm"] == (score["demo_overlap_mm"] < 0.08)
    assert audit["demo_references"]["duration_ms"] == 4600
    for key, label in (("qpos", "state"), ("rgb", "camera")):
        assert audit["reconstructed"][key] == score[label + "_sha256"]
    tests = audit["faults"]
    if score["passed"]:
        assert (
            score["duration_ms"]
            == 4600 + score["extra_fit_ms"] + score["extra_hold_ms"]
        )
        assert score["unsupported_steps"] == 0 and score["donor_min_n"] > 0.05
        a, b = score["shared_window_ms"]
        assert b - a == score["shared_ms"] > 100 and a < t["demo_open"] < b
        assert score["left_min_n"] > 0.05 and score["right_max_n"] == 0
        assert (
            score["error_mm"] < 1.5
            and score["settling_mm"] < 0.2
            and score["translation_mm"] > 80
        )
        assert score["peak_digit_n"] <= 2.75 and max(score["overlap_mm"][1:]) <= 0.16
        assert {k for k, r in tests.items() if r["last_opened"]} == {
            "demo_open_wrist",
            "demo_show_wrist",
        }
        assert all(
            not tests[k]["last_opened"]
            for k in ("demo_align_wrist", "demo_rim_wrist", "demo_rim_encoders")
        )
        assert all(row["used_ms"] - row["ms"] >= 40 for row in r["policy"]["demo"])
    empty = json.loads((root / "empty_brake.json").read_text())
    assert [r["step_us"] for r in empty] == [250, 125, 62.5]
    for row in empty:
        gap = row["gap_mm"]
        assert not row["early_accept"] and not aperture_ok(
            gap["520"], gap["600"], BALANCED_EMPTY_MM
        )
        assert not row["late_accept"] and not finger_ok([gap["700"], gap["760"]])
    print(
        name,
        score["steps"],
        "steps",
        score["shared_ms"],
        "ms shared",
        len(tests),
        "faults",
    )


def check_progression(root):
    import skill_closure
    import skill_continue

    rows = [
        json.loads(line)
        for line in (root / "continuation_development.jsonl").read_text().splitlines()
    ]
    assert [r["mode"] for r in rows] == ["original", "wait", "track", "hold", "brake"]
    base = json.loads((root / "return.json").read_text())["report"]
    for row in rows:
        assert row["sample"] == base["sample"] and row["prefix"] == {
            k: base["score"][k]
            for k in ("state_sha256", "camera_sha256", "control_sha256")
        }
        t = row["times_ms"]
        assert (
            t["ready"] == base["times_ms"]["ready"]
            and t["demo_align"] == base["times_ms"]["end"]
        )
        assert (
            row["released"] == ("demo_open" in t)
            and row["score"]["steps"] == t["end"] * 8
        )
        assert row["score"]["passed"] == (not row["score"]["failures"])
    data = json.loads((root / "continuation.json").read_text())
    skill_closure.check(json.loads((root / "closure.json").read_text()), rows)
    assert rows[3] == skill_continue.compact(data["report"])
    brake = json.loads((root / "continuation_brake.json").read_text())["report"]
    assert rows[4] == skill_continue.compact(brake)
    assert rows[4]["score"]["peak_receiver_n"] < rows[3]["score"]["peak_receiver_n"]
    assert not rows[0]["released"] and rows[0]["outcome"] == "demo_rim_gap"
    assert rows[1]["outcome"] == rows[2]["outcome"] == "demo_show_gap"


def check_alignment(root, fusion):
    import skill_alignment

    data = json.loads((root / "alignment.json").read_text())
    example = json.loads((root / "orient_first.json").read_text())
    report = example["report"]
    before = next(r for r in fusion if r["id"] == skill_alignment.CASE)
    after = skill_cycles.compact(skill_alignment.CASE, report)
    skill_alignment.check(data, (before, after))
    verify = example["audit"]
    score = report["score"]
    assert verify["reconstructed"]["force"] == data["curves"][1]["force_sha256"]
    assert verify["reconstructed"]["qpos"] == score["state_sha256"]
    assert verify["reconstructed"]["rgb"] == score["camera_sha256"]
    assert report["policy"]["orient"] and report["policy"]["fusion"]
    assert (
        score["steps"] == 8 * report["times_ms"]["end"]
        and score["unsupported_steps"] == 0
    )
    assert score["shared_ms"] >= 100 and score["normal_deg"] <= 8
    assert score["left_max_n"] == 0 and score["right_min_n"] > 0.03
    faults = verify["faults"]
    assert len(faults) == 11
    assert {k for k, v in faults.items() if v["left_opened"]} == {
        "ready_wrist",
        "ready_frozen",
    }
    return after


def check_follow(root, rows):
    import skill_readback
    import skill_separation
    from skill_gap import Settings
    from skill_handoff import finger_ok

    source = {r["id"]: r for r in rows}
    original = json.loads((root / "continuation_brake.json").read_text())["audit"][
        "demo_references"
    ]
    evidence = []
    # Additional filmed example selected after evaluation. It is the only
    # successful full run in which the optical correction rotated the wrist.
    turned = [
        r["id"] for r in rows if r["score"]["passed"] and r["tilt"]["applied_deg"]
    ]
    assert turned == ["slippery_coin_08"]
    for case in (*skill_separation.CASES, *turned):
        data = json.loads((root / f"follow_{case}.json").read_text())
        if case in skill_separation.CASES:
            evidence.append(data)
        elif case == skill_readback.CASE:
            skill_readback.check(
                json.loads((root / "follow_readback.json").read_text()), data
            )
        r = data["report"]
        audit = data["audit"]
        assert skill_cycles.compact(case, r) == source[case]
        assert audit["demo_references"] == original
        assert r["policy"]["left_brake"] == Settings()._asdict()
        s, t = r["score"], r["times_ms"]
        for key, name in (("qpos", "state"), ("rgb", "camera")):
            assert audit["reconstructed"][key] == s[name + "_sha256"]
        assert all(
            len(audit["reconstructed"][name]) == 64
            for name in ("qvel", "force", "depth_mm")
        )
        assert s["unsupported_steps"] == 0
        assert s["left_min_n"] > 0.05 and s["right_max_n"] == 0
        for score, stage in (
            (s["return"]["handoff"], "open"),
            (s["return"], "ret_open"),
            (s, "demo_open"),
        ):
            lo, hi = score["shared_window_ms"]
            assert hi - lo == score["shared_ms"] > 100
            assert lo < t[stage] < hi
        frames = r["policy"]["demo"]
        assert all(row["used_ms"] - row["ms"] >= 40 for row in frames)
        if "demo_settle" in t:
            assert finger_ok(
                [r["gap_mm"] for r in frames if r["stage"] == "demo_settle"]
            )
        tests = audit["faults"]
        if not s["passed"]:
            assert not tests and "demo_show" not in t
        else:
            assert s["passed"] and len(tests) == 17 + ("demo_settle" in t)
            assert {k for k, v in tests.items() if v["last_opened"]} == {
                "demo_open_wrist",
                "demo_show_wrist",
            }
        print("fresh audit", case, s["steps"], s["frames"], len(tests), s["failures"])
    skill_separation.check(json.loads((root / "separation.json").read_text()), evidence)


def check_plane_response():
    """Known input planes, including reversed signs and rejected inter-frame motion."""
    from scipy.spatial.transform import Rotation
    from skill_policy import Stop
    from skill_return import receiver_angle
    from wrist_profile import CHAMFER, DIAMETER, disk

    axes = Rotation.from_rotvec([0.7, -0.2, 0.4]).as_matrix()
    diameter, transverse, normal = (axes @ disk()).T

    def reading(unit):
        return {"fit": {"normal_world": unit.tolist()}}

    for angle in (0, -1, 1, -4, 4, -11, 11):
        observed = (
            Rotation.from_rotvec(transverse * np.radians(angle)).as_matrix() @ normal
        )
        delta, stats = receiver_angle(axes, [reading(observed), reading(-observed)])
        after = Rotation.from_rotvec(delta).as_matrix() @ diameter
        assert abs(after @ observed) <= abs(diameter @ observed) + 1e-10
        assert abs(np.sin(np.linalg.norm(delta))) * DIAMETER / 2 <= 1.5 + 1e-10
        if CHAMFER < abs(stats["rim_error_mm"]) < 1.5:
            assert abs(after @ observed) < 1e-10
        elif abs(stats["rim_error_mm"]) <= CHAMFER:
            assert stats["applied_deg"] == 0
    try:
        receiver_angle(axes, [reading(normal), reading(observed)])
    except Stop as exc:
        assert str(exc) == "ret_tilt_drift"
    else:
        raise AssertionError("unsteady attitude accepted")


def check(root):
    check_plane_response()
    check_handoff(root)
    check_return(root)
    check_continuation(root)
    check_continuation(root, "continuation_brake")
    check_continuation(root, "continuation_random", "return_random")
    check_progression(root)
    skill_timestep.check(root, json.loads((root / "timestep.json").read_text()))
    skill_timestep.check(
        root, json.loads((root / "alignment_timestep.json").read_text()), alignment=True
    )
    skill_timing.check(root, json.loads((root / "timing.json").read_text()))
    primary = skill_trials.check(root)
    coins = skill_coins.check(root)
    pairs = skill_pairs.check(root)
    cycles = skill_cycles.check(root)
    refined = skill_cycles.check(root, refine=True)
    print("alternate contour fit", skill_cycles.compare(cycles, refined))
    balanced = skill_cycles.check(root, balance=True)
    outcome = skill_cycles.compare(cycles, balanced)
    print(
        "static left preload",
        len(outcome["changed"]),
        "changed",
        outcome["new_pass"],
        outcome["lost_pass"],
    )
    probes = [
        json.loads(line)
        for line in (root / "fusion_probe.jsonl").read_text().splitlines()
    ]
    skill_probe.check(probes, cycles)
    fusion = skill_cycles.check(root, fusion=True)
    print("joint silhouette fit", skill_cycles.compare(cycles, fusion))
    # Test the offline predictions against full reruns, including delayed
    # failures. Passing a camera test does not confer a physical success.
    pending = {r["id"]: r["sensor_trials"]["clean"] == "accepted" for r in probes}
    for old, new in zip(cycles, fusion, strict=True):
        if old["id"] in pending:
            assert pending.pop(old["id"]) == (
                new["times_ms"]["end"] > old["times_ms"]["end"]
            )
        else:
            assert old["score"] == new["score"]
    assert not pending
    oriented = skill_cycles.check(root, fusion=True, orient=True)
    print("right angle", skill_cycles.compare(fusion, oriented))
    assert check_alignment(root, fusion) == next(
        row for row in oriented if row["id"] == "slippery_coin_00"
    )
    follow = skill_cycles.check(root, fusion=True, orient=True, follow="brake")
    check_follow(root, follow)
    skill_incidents.check(json.loads((root / "incidents.json").read_text()), follow)
    skill_pause.check(json.loads((root / "pause.json").read_text()), root)
    random = json.loads((root / "return_random.json").read_text())
    assert cycles[0] == skill_cycles.compact(cycles[0]["id"], random["report"])
    for key, field in (("qpos", "state"), ("rgb", "camera")):
        assert (
            cycles[0]["score"][field + "_sha256"]
            == random["audit"]["reconstructed"][key]
        )
    assert len(random["audit"]["faults"]) == 11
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
    conditions = {
        json.dumps(r["sample"], sort_keys=True)
        for r in before + coins + pairs + cycles + follow
    }
    assert len(conditions) == len(before) + len(coins) // 2 + len(pairs) // 2 + len(
        cycles
    ) + len(follow)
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
