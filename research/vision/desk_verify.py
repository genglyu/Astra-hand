"""Check committed desk/recovery evidence without opening any simulation log."""

import argparse
import csv
import json
from collections import Counter
from xml.etree import ElementTree

from desk_segments import EXPECTED, HERE, OUT, ROOT, digest, paths

EXTRA = OUT.parent / "recovery"


def table(file):
    with file.open() as f:
        return list(csv.DictReader(f))


def read(file):
    return json.loads(file.read_text())


def total(records, key):
    return sum(int(r[key] or 0) for r in records)


def pair_order(rows, n):
    assert len(rows) == n and [int(r["id"]) for r in rows] == list(range(n))
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        assert (a["group"], a["pair"]) == (b["group"], b["pair"])
        assert (int(a["sign"]), int(b["sign"])) == (-1, 1)


def evidence(scope):
    events = read(OUT / (scope + "_events.json"))
    report = read(OUT / (scope + "_readout.json"))
    raw = table(OUT / (scope + "_events.csv"))
    scored = table(OUT / (scope + "_readout.csv"))
    grips = table(OUT / (scope + "_segments.csv"))
    n = EXPECTED[scope.removeprefix("mesa_")]
    for folder in paths(scope):
        name = folder.name
        rows = [r for r in raw if r["mode"] == name]
        entries = [r for r in scored if r["mode"] == name]
        segments = [r for r in grips if r["mode"] == name]
        pair_order(rows, n)
        pair_order(entries, n)
        e = events[name]
        a = e["all"]
        r = report[name]
        b = r["all"]
        assert e["results_sha256"] == r["results_sha256"]
        assert a["placements"] == b["placements"] == n
        assert a["segments"] == total(rows, "segments") == len(segments)
        assert (
            sum(int(not int(x["spins"])) for x in rows) == a["no_spin"] == b["no_spin"]
        )
        assert a["memory_max_reportable"] == sum(
            int(int(x["segments"]) > 0 and int(x["all_segments_blocked"]) == 0)
            for x in rows
        )
        assert total(rows, "prior_wrong_local") == a["prior_wrong_local"]
        for stage in ("start", "revision"):
            d = a[stage]
            assert d["first_reported"] == sum(
                int(int(x[stage + "_sign"]) != 0) for x in rows
            )
            assert d["first_wrong"] == total(rows, stage + "_first_wrong")
            assert d["raw_wrong"] == total(rows, stage + "_raw_wrong")
        assert (
            sum(
                b[k]
                for k in (
                    "no_spin",
                    "incomplete_without_samples",
                    "not_saved",
                    "observed",
                )
            )
            == n
        )
        assert b["not_saved"] == sum(int(x["status"] == "not_saved") for x in entries)
        for g, x in zip(rows, entries, strict=True):
            assert (
                g["id"] == x["id"]
                and g["group"] == x["group"]
                and g["sign"] == x["sign"]
            )
            if x["status"] == "not_saved":
                assert (
                    not x["sensor_ever"]
                    and not x["memory_ever"]
                    and not x["fusion_round"]
                )
            elif int(x["saved"]):
                assert int(g["prior_call_round"]) == int(x["recorded_round"])
                if int(g["all_segments_blocked"]):
                    assert not int(x["memory_ever"])
        if scope.startswith("mesa_"):
            assert b["not_saved"] == 0
            assert total(entries, "saved") == e["sensor_samples"] == a["complete"]
        for head in ("sensor", "memory"):
            v = b[head]
            assert total(entries, head + "_ever") == v["reported"]
            assert total(entries, head + "_wrong") == v["wrong_once_or_more"]
            assert v["reported"] + v["silent_observed"] == b["observed"]
            assert v["wrong_once_or_more"] == r["timing"][head]["affected_cases"]
            assert (
                sum(
                    item["wrong_ticks"]
                    for item in r["direction_failures"]
                    if item["head"] == head
                )
                == r["timing"][head]["wrong_ticks"]
            )
        for rule, stats in b["stops"].items():
            assert stats["called"] == sum(
                int(int(x[rule + "_round"] or 0) > 0) for x in entries
            )
            assert stats["called"] + stats["known_no_call"] + b["not_saved"] == n
            assert (
                stats["wrong_local"] + stats["prior_invalid"] + stats["confirmed"]
                == stats["called"]
            )
            assert stats["both_invalid"] <= stats["wrong_local"]
        proof = r["proof"]
        assert proof["blind_tested"] == total(entries, "saved")
        assert (
            proof["blind_issued"]
            == proof["blind_properties"]
            == proof["blind_signs"]
            == 0
        )
        assert not any(proof["blind_stop"].values())
        assert proof["raw_command_ticks"] == proof["raw_spins"] * 3360
        assert (
            proof["max_command_error_rad"] <= 1e-11
            and proof["max_actor_error"] <= 1e-11
        )
        assert r["reversal_cases"] == len({x["id"] for x in r["reversals"]})
    print("Verified", scope, len(raw), "placements", len(grips), "grips")


def recovery(mode):
    summary = read(EXTRA / (mode + ".json"))
    records = table(EXTRA / (mode + "_placements.csv"))
    turns = table(EXTRA / (mode + "_rounds.csv"))
    for name, data in summary.items():
        assert data["supplement_sha256"] == digest(HERE / "recovery.py")
        assert data["preregistered_plan_sha256"] == digest(HERE / "RECOVERY.md")
        a = data["all"]
        rows = [v for v in records if v["mode"] == name]
        series = [v for v in turns if v["mode"] == name]
        pair_order(rows, a["placements"])
        if mode == "holdout":
            assert a["placements"] == 96 and a["without_record"] == 0
            assert a["pairs"] == 48 and len(data["cross_checked_prior_scenes"]) >= 5
            assert total(rows, "early") == a["early"]
            assert total(rows, "saved") == data["sensor_replay"]["blind_tested"]
            assert total(rows, "combined_wrong_ticks") == total(
                data["wrong_intervals"], "wrong_ticks"
            )
            for fail in data["wrong_intervals"]:
                assert (
                    20 * (fail["wrong_ticks"] - 1) == fail["last_ms"] - fail["first_ms"]
                )
                assert int(rows[fail["id"]]["combined_wrong"])
        for k in ("original", "combined", "supplement"):
            assert total(rows, k + "_issued") == a[k]["reported"]
            assert total(rows, k + "_wrong") == a[k]["wrong_once_or_more"]
            assert total(rows, k + "_wrong_ticks") == a[k]["wrong_ticks"]
            assert a[k]["both_correct"] == sum(
                all(
                    int(x[k + "_issued"] or 0) and not int(x[k + "_wrong"] or 0)
                    for x in rows[j : j + 2]
                )
                for j in range(0, len(rows), 2)
            )
        assert (
            a["original"]["reported"] + a["newly_covered"] == a["combined"]["reported"]
        )
        assert len(series) == total(rows, "saved")
        assert Counter(x["end_status"] for x in series) == data["round_end_status"]
        proof = data["perturbation_check"]
        assert proof["tested_rounds"] == len(series)
        assert proof["late_only_mask_triggers"] == proof["all_missing_triggers"] == 0
        for r in series:
            if not r["trigger_ms"]:
                continue
            assert int(r["armed"]) and int(r["weak"]) and int(r["turn_in_grip"]) == 1
            t = int(r["trigger_ms"])
            assert t >= 840 and list(map(int, r["proof_ms"].split("|"))) == [
                t - 100,
                t - 60,
                t - 20,
            ]
            assert int(r["revision_frames_if_weak"]) >= 5
    print("Verified passive readout", mode, len(turns), "turns")


def cameras(scope):
    a, b = [read(OUT / (prefix + scope + "_events.json")) for prefix in ("", "mesa_")]
    stats = read(OUT / (scope + "_backends.json"))
    data = table(OUT / (scope + "_backends.csv"))
    images = table(OUT / (scope + "_images.csv"))
    for name, g in stats.items():
        assert (
            g["protocol_sha256"]
            == a[name]["protocol_sha256"]
            == b[name]["protocol_sha256"]
        )
        assert g["original_sha256"] == a[name]["results_sha256"]
        assert g["mesa_sha256"] == b[name]["results_sha256"]
        rows = [x for x in data if x["mode"] == name]
        frame_rows = [x for x in images if x["mode"] == name]
        pair_order(rows, EXPECTED[scope])
        if scope == "sweep":
            assert total(rows, "identical_prefix") == g["all"]["identical_prefix"]
        for key in ("rgb", "roi", "close_rgb"):
            for subset in ("matched", "identical_state"):
                assert (
                    total(frame_rows, key + "_" + subset + "_n")
                    == g["cameras"][key][subset]["n"]
                )
    print("Verified paired renderers", scope, len(images), "source archives")


def input_summaries():
    """Cross-link published hashes only. Source byte verification is separate."""
    entries = read(OUT / "inputs.json")
    seen = set()
    scopes = ("grips", "corners", "sweep", "mesa_grips", "mesa_sweep", "mesa_recovery")
    for scope in scopes:
        for folder in paths(scope):
            path = str(folder.relative_to(ROOT))
            seen.add(path)
            item = entries[path]
            if scope == "mesa_recovery":
                report = read(EXTRA / "holdout.json")[folder.name]
                samples = report["sensor_replay"]["blind_tested"]
            else:
                report = read(OUT / (scope + "_events.json"))[folder.name]
                samples = report["sensor_samples"]
            assert item["protocol_sha256"] == report["protocol_sha256"]
            assert item["results_sha256"] == report["results_sha256"]
            assert item["placements"] == report["all"]["placements"]
            assert item["samples"] == samples
            assert item["max_absolute_error"] <= 1e-9
            assert item["files"] >= samples + item["raw_replayed"] + 4
    assert seen == entries.keys()
    print(
        "Verified input summaries",
        len(entries),
        "batches",
        total(entries.values(), "files"),
        "indexed files",
    )


def ablation():
    stats = read(OUT / "once.json")
    cases = table(OUT / "once_cases.csv")
    changes = table(OUT / "once_changes.csv")
    sources = {
        **read(OUT / "mesa_grips_readout.json"),
        **read(OUT / "mesa_sweep_readout.json"),
        **read(EXTRA / "holdout.json"),
    }
    sources.pop("paired")  # The two grasp runs share one additional comparison.
    assert sources.keys() == stats.keys() == {r["mode"] for r in cases}
    assert {r["mode"] for r in changes} <= stats.keys()
    for mode, report in stats.items():
        raw = sources[mode]
        ref = raw["all"]["original" if mode == "frozen" else "memory"]
        rows = [r for r in cases if r["mode"] == mode]
        pair_order(rows, raw["all"]["placements"])
        assert report["placements"] == len(rows)
        assert report["plan_sha256"] == digest(HERE / "ABLATION.md")
        assert report["results_sha256"] == raw["results_sha256"]
        assert report["original"]["called"] == ref["reported"]
        assert report["original"]["wrong"] == ref["wrong_once_or_more"]
        assert report["no_turn"] == sum(not int(r["recorded_turns"]) for r in rows)
        assert report["same_source_ticks"] == total(rows, "same_source_ticks")
        assert report["coincident_input_eligible_ticks"] == total(
            rows, "eligible_shared_ticks"
        )
        for h in ("original", "once"):
            for key in (
                "called",
                "wrong",
                "first_wrong",
                "last_wrong",
                "correct_only",
                "wrong_ticks",
                "issued_ticks",
            ):
                assert report[h][key] == total(rows, h + "_" + key)
            assert report[h]["error_ids"] == [
                int(r["id"]) for r in rows if int(r[h + "_wrong"])
            ]
            assert report[h]["earliest_wrong_ms"] == min(
                (
                    int(r[h + "_first_error_ms"])
                    for r in rows
                    if r[h + "_first_error_ms"]
                ),
                default=None,
            )
        for key, col, before, after in (
            ("new_reports", "called", 0, 1),
            ("new_abstentions", "called", 1, 0),
            ("lost_correct_only", "correct_only", 1, 0),
            ("gained_correct_only", "correct_only", 0, 1),
            ("both_report", "called", 1, 1),
        ):
            assert report[key] == sum(
                int(r["original_" + col]) == before and int(r["once_" + col]) == after
                for r in rows
            )
        delays = [
            int(r["once_first_report_ms"]) - int(r["original_first_report_ms"])
            for r in rows
            if r["once_first_report_ms"] and r["original_first_report_ms"]
        ]
        assert report["later"] == sum(x > 0 for x in delays)
        assert report["earlier"] == sum(x < 0 for x in delays)
        delta = Counter()
        seen = set()
        for event in changes:
            if event["mode"] != mode:
                continue
            key = tuple(int(event[k]) for k in ("id", "round", "t_ms"))
            assert key not in seen
            seen.add(key)
            assert event["once_mm"] or event["original_mm"]
            delta[key[0]] += int(bool(event["once_mm"])) - int(
                bool(event["original_mm"])
            )
        for r in rows:
            assert (
                int(r["once_issued_ticks"]) - int(r["original_issued_ticks"])
                == delta[int(r["id"])]
            )
    print(
        "Verified single-source ablation",
        len(cases),
        "placements",
        len(changes),
        "ledger ticks",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archived", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions for evidence checks")
    for scope in ("grips", "corners", "sweep"):
        evidence(scope)
    recovery("logic")
    ElementTree.parse(OUT / "initial.svg")
    if not args.archived:
        for scope in ("grips", "sweep"):
            evidence("mesa_" + scope)
            cameras(scope)
        calibration = read(OUT / "fixed_pose.json")["mesa_control"]
        assert calibration["n"] == calibration["exact"] > 0
        ElementTree.parse(OUT / "rim_detail.svg")
        ElementTree.parse(OUT / "paired.svg")
        recovery("holdout")
        ElementTree.parse(EXTRA / "coverage.svg")
        input_summaries()
        ablation()
