"""Validate bounded sensor-window hold, separately from the previous timing arms."""

import csv
import hashlib
import json
import statistics

from late_check import desk_key

FROZEN = "2bf0e1e9ce7d7081197e2dde7ad5721c4209a225cd64ef4cf6501af2af9a759e"
SPLITS = {
    "diagnostic": (
        39103913,
        16,
        "55d3a9598e4725e9e191b364a4bc648e1c8bff1bc4fc7a0a96132c5638b8def0",
    ),
    "independent": (
        39104041,
        12,
        "3a398a232565f45d56e95a827199068013b5f3db519d744f2b26380f8644d49b",
    ),
}
MODES = ("ontime", "late", "hold")


def inspect(row, baseline):
    cut = int(row["comparison_cut_ms"])
    assert 0 < cut <= int(row["elapsed_ms"])
    keys = (
        "comparison_cut_ms",
        "pre_action_motor_sha256",
        "pre_action_position_sha256",
    )
    assert all(len(bytes.fromhex(row[k])) == 32 for k in keys[1:])
    assert int(row["prefix_match"]) == all(row[k] == baseline[k] for k in keys)
    if not row["turn_pass"]:
        assert not row["first_action_ms"] and not row["sensor_max_error"]
        assert cut == int(row["elapsed_ms"])
        return
    sensor_keys = ("first_three_sha256", "opening_angles_sha256", "probe_angles_sha256")
    assert all(len(bytes.fromhex(row[k])) == 32 for k in sensor_keys)
    assert int(row["same_sensors"]) == all(row[k] == baseline[k] for k in sensor_keys)
    mode = row["run"]
    wait = 40 if mode == "hold" else 0
    assert int(row["wait_ms"]) == wait
    assert int(row["first_action_ms"]) == cut + wait
    assert int(row["initial_ms"]) == 80 + wait
    assert int(row["revised_ms"]) == 800 + wait
    assert int(row["receipt3_ms"]) == (80 if mode == "ontime" else 111)
    flags = row["selected_valid"]
    assert len(flags) == 3 and set(flags) <= {"0", "1"}
    assert flags.count("1") == int(row["probe_frames"])
    if mode == "late":
        assert flags[2] == "0"
    assert int(row["request_packets"]) == 3440 + wait == 40 * int(row["near_images"])
    assert float(row["arm_target_mrad"]) == 0 <= float(row["arm_actual_mrad"])
    assert 0 <= float(row["sensor_max_error"]) <= 1e-10
    for key in ("wait_shift_mm", "wait_axis_deg"):
        assert bool(row[key]) == bool(wait)
        if wait:
            assert float(row[key]) >= 0
    direction = int(row["direction"])
    assert abs(direction) == 1
    for tag in ("initial", "revised"):
        expected = direction * float(row[tag + "_local_mm"])
        assert round(expected, 5) == float(row[tag + "_com_mm"])
    drops, holds = (
        [int(x) for x in row[k].split("|") if x]
        for k in ("drops_ms", "verified_holds_ms")
    )
    assert int(row["drop_before_cut"]) == any(d <= cut for d in drops)
    assert int(row["drop_after_cut"]) == any(d > cut for d in drops)
    assert int(row["regained_after_cut"]) == any(
        cut < d < h for d in drops for h in holds
    )


def verify_arm(rows, stats):
    active = [r for r in rows if r["turn_pass"]]
    for source, key in (
        ("request_packets", "requests"),
        ("same_sensors", "same_sensors"),
        ("near_images", "images"),
        ("drop_after_cut", "drop_after_cut"),
        ("regained_after_cut", "regained_after_cut"),
    ):
        assert sum(int(r[source]) for r in active) == stats[key]
    assert sum(int(r["prefix_match"]) for r in rows) == stats["matching_prefixes"]
    for source, key in (
        ("sensor_max_error", "sensor_max_error"),
        ("arm_target_mrad", "arm_target_max_mrad"),
        ("arm_actual_mrad", "arm_actual_max_mrad"),
    ):
        assert max((float(r[source]) for r in active), default=None) == stats[key]
    for key in ("wait_shift_mm", "wait_axis_deg"):
        values = [float(r[key]) for r in active if r[key]]
        if values:
            assert stats[key] == {
                "median": statistics.median(values),
                "max": max(values),
            }
    assert stats["accepted_after_violation"] == sum(
        r["sensor_stop"] == "1" and r["full_safe"] == "0" for r in rows
    )
    for name, field in (("failures", "success"), ("unconfirmed", "confirmed")):
        assert stats[name] == [int(r["id"]) for r in rows if r[field] == "0"]
    assert stats["selected_counts"] == [
        sum(int(r["probe_frames"]) == i for r in active) for i in range(4)
    ]
    for step in ("initial", "revised"):
        col = step + "_com_mm"
        ok = [float(r[col] or 0) * int(r["sign"]) > 0 for r in rows]
        assert stats[step] == {
            "correct": sum(ok),
            "both_correct": sum(
                x and y for x, y in zip(ok[::2], ok[1::2], strict=True)
            ),
            "correct_by_sign": [sum(ok[::2]), sum(ok[1::2])],
            "abstained": sum(float(r[col]) == 0 for r in active),
        }


def verify_sources(rows, sources, split):
    prior = split == "diagnostic"
    names = [
        (split, "hold"),
        *(
            (shard, mode)
            for shard in (("even", "odd") if prior else (split,))
            for mode in MODES[:2]
        ),
    ]
    assert set(sources) == {a + "/" + b for a, b in names}
    for shard, mode in names:
        run = [r for r in rows if r["run"] == mode]
        if shard in ("even", "odd"):
            run = [r for r in run if int(r["pair"]) % 2 == int(shard == "odd")]
        source = sources[shard + "/" + mode]
        assert (
            len(run) == source["raw_archives_checked"] == len(source["motor_replays"])
        )
        assert sum(int(r["elapsed_ms"]) for r in run) == source["audit_ms"]
        assert source["max_abs_error"] <= 1e-9


def verify_reuse(folder, meta, groups):
    original = json.loads((folder / "late_probe.json").read_text())
    for key, src in meta["sources"].items():
        if key != "diagnostic/hold":
            assert src == original["sources"][key]
    with (folder / "late_probe.csv").open(newline="", encoding="utf-8") as handle:
        prior = {
            (r["run"], int(r["id"])): r
            for r in csv.DictReader(handle)
            if r["shard"] != "original"
        }
    renamed = {
        "initial_com_mm": "com_80ms_mm",
        "revised_com_mm": "com_800ms_mm",
        "selected_valid": "visible_at_80",
        "receipt3_ms": "frame3_delivered_ms",
        "initial_local_mm": "before_axis_mm",
        "revised_local_mm": "after_axis_mm",
    }
    for mode in MODES[:2]:
        for i, r in enumerate(groups[mode]):
            old = prior[mode, i]
            for key in r.keys() & old.keys():
                assert r[key] == old[key], (i, mode, key)
            for new, prev in renamed.items():
                assert r[new] == old[prev]


def validate_hold(
    folder,
    runs,
    pickup,
    same_initial,
    check_desk,
    check_contrast,
    check_first_decisions,
):
    for split, (seed, n, case_hash) in SPLITS.items():
        stem = "hold_" + split
        path = folder / (stem + ".csv")
        src = folder / (stem + ".json")
        if not path.exists() and not src.exists():
            continue
        meta = json.loads(src.read_text())
        assert hashlib.sha256(path.read_bytes()).hexdigest() == meta["table_sha256"]
        assert meta["seed"] == seed and meta["split"] == split
        assert meta["cases_sha256"] == case_hash and meta["hold_sha256"] == FROZEN
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == 6 * n
        verify_sources(rows, meta["sources"], split)
        groups = {mode: [r for r in rows if r["run"] == mode] for mode in MODES}
        for mode, current in groups.items():
            assert [int(r["id"]) for r in current] == list(range(2 * n))
            for i, r in enumerate(current):
                assert r["group"] == "opposite" and int(r["pair"]) == i // 2
                assert float(r["mass_g"]) == 14 and float(r["mu"]) == 0.7
                assert int(r["sign"]) == (-1 if i % 2 == 0 else 1)
                assert float(r["com_mm"]) == 14 * int(r["sign"])
                assert desk_key(r) == desk_key(current[i ^ 1])
                baseline = groups["ontime"][i]
                same_initial(r, baseline)
                inspect(r, baseline)
            stats = meta["arms"][mode]
            counts = stats["counts"]
            check_desk("hold/" + mode, current, {"all": counts, "opposite": counts})
            check_first_decisions(current, stats["first_decisions"])
            verify_arm(current, stats)
        assert set(meta["contrast"]) == {
            "hold_minus_late",
            "late_minus_ontime",
            "hold_minus_ontime",
        }
        for key, scores in meta["contrast"].items():
            a, b = key.split("_minus_")
            check_contrast(groups[a], groups[b], scores)
        if split == "diagnostic":
            verify_reuse(folder, meta, groups)
        else:
            prior = {
                desk_key(r)
                for src in (runs, pickup)
                for group in src.values()
                for r in group
            }
            if (folder / "late_probe.csv").is_file():
                with (folder / "late_probe.csv").open(
                    newline="", encoding="utf-8"
                ) as handle:
                    prior.update(desk_key(r) for r in csv.DictReader(handle))
            here = {desk_key(r) for r in rows}
            assert len(here) == n
            assert meta["novelty"] == {
                "unique": n,
                "previous": len(prior),
                "overlap": len(here & prior),
            }
        print(f"One-frame hold {split} verified on {n} pairs in three arms")
