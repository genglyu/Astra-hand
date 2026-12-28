"""Recount the published trials using only the Python standard library and Git files."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "reports/skills"
PAIRS = (
    ("metrics", "trials", ("fixed", "predict"), 64),
    ("coins", "coin_pairs", ("guard", "push"), 48),
    ("exchange", "exchange_pairs", ("still", "servo"), 48),
)
RETURNS = (
    "cycles",
    "cycles_refined",
    "cycles_balanced",
    "cycles_fusion",
    "cycles_fusion_oriented",
)
FRESH = "cycles_brake_fusion_oriented"


def read(root, name):
    return json.loads((root / (name + ".json")).read_text(encoding="utf8"))


def read_batch(root, name, filename):
    meta = read(root, name)
    data = (root / (filename + ".jsonl")).read_bytes()
    assert hashlib.sha256(data).hexdigest() == meta["rows_sha256"], filename
    rows = [json.loads(line) for line in data.splitlines()]
    for row in rows:
        s = row["score"]
        assert s["passed"] == (not s["failures"]), row["id"]
        if s["passed"]:
            assert row["outcome"] == "confirmed"
            assert s["speed_ratio"] <= 1 and not s["soft_errors"]
    return meta, rows


def counts(stats, rows):
    assert len(rows) == stats["n"]
    assert stats["passed"] == sum(r["score"]["passed"] for r in rows)
    assert stats["confirmed"] == sum(r["outcome"] == "confirmed" for r in rows)
    assert stats["failures"] == dict(
        Counter(f for r in rows for f in r["score"]["failures"])
    )


def paired(root, name, filename, modes, size):
    meta, rows = read_batch(root, name, filename)
    samples = {}
    seen = set()
    assert len(rows) == size * len(modes)
    for r in rows:
        key = r["id"]
        assert r["mode"] in modes and (key, r["mode"]) not in seen
        seen.add((key, r["mode"]))
        assert samples.setdefault(key, r["sample"]) == r["sample"]
    assert len(samples) == size
    for group, summary in meta["summary"].items():
        for mode in modes:
            matched = [
                r for r in rows if r["id"].startswith(group + "_") and r["mode"] == mode
            ]
            stats = summary[mode]
            counts(stats, matched)
            print(f"{name:28s} {group:14s} {mode:8s} {stats['passed']:2d}/{stats['n']}")
    return samples


def cycle(root, name):
    meta, rows = read_batch(root, name, name)
    fresh = name == FRESH
    assert meta["seed"] == (91532704 if fresh else 5270281)
    assert meta["count"] == 16 and len(rows) == 32
    assert [r["id"] for r in rows] == [
        f"{group}_coin_{i:02d}" for group in ("random", "slippery") for i in range(16)
    ]
    for r in rows:
        s, t = r["score"], r["times_ms"]
        second = s.get("return", s)
        first = second.get("handoff", second)
        assert ("third" in r) == fresh
        assert r["pickup_passed"] == first["pickup"]["passed"]
        assert r["handoff_passed"] == first["passed"]
        assert r["right_released"] == ("open" in t) and r["left_released"] == (
            "ret_open" in t
        )
        assert s["steps"] * r["sample"]["step_us"] == 1000 * t["end"]
        if fresh:
            last = r["third"]
            assert last["mode"] == "brake" and "tilt" in r and "joint_stages" in r
            assert last["start_passed"] == ("return" in s and second["passed"])
            assert last["released"] == ("demo_open" in t)
        if s["passed"]:
            assert first["passed"] and first["pickup"]["passed"] and second["passed"]
            assert second["error_mm"] <= 2.5 and second["normal_deg"] <= 8
            assert (
                second["body_error_rad"] <= 0.002
                and second["hand_command_error_rad"] <= 1e-13
            )
            stages = [(first, "open"), (second, "ret_open")]
            if fresh:
                stages.append((s, "demo_open"))
                assert (
                    s["translation_mm"] > 80
                    and s["settling_mm"] < 0.2
                    and s["error_mm"] < 1.5
                )
                assert s["left_min_n"] > 0.05 and s["right_max_n"] == 0
                assert s["within_old_0.08_mm"] == (s["demo_overlap_mm"] < 0.08)
            for part, gate in stages:
                lo, hi = part["shared_window_ms"]
                assert lo < t[gate] < hi and hi - lo == part["shared_ms"] >= 100
                assert part["unsupported_steps"] == 0 and part["peak_digit_n"] <= 2.75
                assert max(part["overlap_mm"][1:]) <= 0.16
    for group, stats in meta["summary"].items():
        subset = [r for r in rows if r["id"].startswith(group + "_")]
        counts(stats, subset)
        phases = ["pickup_passed", "handoff_passed"]
        for k in phases + ["left_released", "right_released"]:
            assert stats[k] == sum(r[k] for r in subset)
        if fresh:
            phases.append("start_passed")
            assert stats["attempted"] == sum(
                "demo_align" in r["times_ms"] for r in subset
            )
            assert stats["start_passed"] == sum(
                r["third"]["start_passed"] for r in subset
            )
            assert stats["last_released"] == sum(r["third"]["released"] for r in subset)
            assert stats["passed_below_008"] == sum(
                r["score"]["passed"] and r["score"]["demo_overlap_mm"] < 0.08
                for r in subset
            )
            assert stats["unsupported_steps"] == sum(
                r["score"].get("unsupported_steps", 0) for r in subset
            )
            assert stats["unplanned_contacts"] == sum(
                any("unexpected_contact" in f for f in r["score"]["failures"])
                for r in subset
            )
        line = " > ".join(str(stats[k]) for k in phases + ["passed"])
        print(f"{name:28s} {group:14s} {line} / {stats['n']}")
    return rows


def validate_examples(root, fresh):
    by_id = {row["id"]: row for row in fresh}
    expected = {
        r["id"]
        for r in fresh
        if any("unexpected_contact" in key for key in r["score"]["failures"])
    }
    incidents = read(root, "incidents")
    assert {r["id"] for r in incidents} == expected
    for r in incidents:
        score = by_id[r["id"]]["score"]
        assert r["events"] and r["state_sha256"] == score["state_sha256"]
        assert r["control_sha256"] == score["control_sha256"]
        assert r["unsupported_steps"] == score["unsupported_steps"]
    for sample in read(root, "separation"):
        case = sample["case"]
        data = read(root, "follow_" + case)
        row = by_id[case]
        assert data["report"]["score"] == row["score"]
        assert data["report"]["sample"] == row["sample"]
        assert data["audit"]["reconstructed"]["force"] == sample["force_sha256"]
        assert sample["continued"] == ("demo_show" in row["times_ms"])
    turned = [r for r in fresh if (r["tilt"] or {}).get("applied_deg", 0)]
    assert [r["id"] for r in turned if r["score"]["passed"]] == ["slippery_coin_08"]
    example = read(root, "follow_slippery_coin_08")
    assert example["report"]["score"] == by_id["slippery_coin_08"]["score"]
    observed = read(root, "follow_readback")
    assert observed["state_sha256"] == example["report"]["score"]["state_sha256"]
    assert observed["control_sha256"] == example["report"]["score"]["control_sha256"]
    assert observed["force_sha256"] == example["audit"]["reconstructed"]["force"]
    assert (
        observed["brake_at_ms"] < observed["left_contact_ms"] <= observed["shared_ms"]
    )
    assert observed["brake_at_ms"] == next(
        i * 2 for i, f in enumerate(observed["relief_n"]) if f > 1e-4
    )
    paused = read(root, "pause")
    assert [r["id"] for r in paused] == ["random_coin_01", "slippery_coin_01"]
    for row in paused:
        before = by_id[row["id"]]
        assert row["start_ms"] == before["times_ms"]["end"]
        assert not before["score"]["passed"] and row["stop"] == before["outcome"]
        assert row["prefix"]["ctrl"] == before["score"]["control_sha256"]
        assert row["end_ms"] == row["start_ms"] + 1000
        assert row["unsupported_steps"] == row["left_lost_steps"] == 0
        assert row["left_min_n"] > 0.02 and row["right_max_n"] == 0
        assert len(row["checks"]) == 4
        assert not any(r["vision_ok"] and r["width_ok"] for r in row["checks"])
    for report in ("alignment_timestep", "timestep"):
        for name, group in read(root, report).items():
            assert [r["sample"]["step_us"] for r in group] == [250, 125, 62.5]
            for row in group:
                assert row["score"]["passed"] == (not row["score"]["failures"])
                assert (
                    row["times_ms"]["end"] * 1000
                    == row["score"]["steps"] * row["sample"]["step_us"]
                )
            print(name, "250/125/62.5 us", [r["score"]["passed"] for r in group])


def check(root):
    if not __debug__:
        raise RuntimeError("Run without -O so the numerical checks are active")
    cohorts = [list(paired(root, *spec).values()) for spec in PAIRS]
    auto = [json.loads(line) for line in (root / "auto.jsonl").read_text().splitlines()]
    assert len(auto) == 12
    assert all(
        r["detected"] == r["sample"]["kind"]
        and r["score"]["passed"]
        and not r["score"]["failures"]
        for r in auto
    )
    cohorts.append([r["sample"] for r in auto])
    groups = [cycle(root, name) for name in RETURNS]
    for group in groups[1:]:
        for a, b in zip(groups[0], group):
            assert a["id"] == b["id"] and a["sample"] == b["sample"]
            x, y = a["score"], b["score"]
            assert x.get("handoff", x) == y.get("handoff", y)
    transitions = Counter(
        (a["score"]["passed"], b["score"]["passed"])
        for a, b in zip(groups[-2], groups[-1])
    )
    print(
        "turn on angle correction",
        transitions[(False, True)],
        "gained",
        transitions[(True, False)],
        "lost",
    )
    fresh = cycle(root, FRESH)
    validate_examples(root, fresh)
    cohorts.extend([r["sample"] for r in group] for group in (groups[0], fresh))
    keys = [
        json.dumps(sample, sort_keys=True) for cohort in cohorts for sample in cohort
    ]
    assert len(keys) == len(set(keys))
    print(len(keys), "distinct initial conditions including the 12 automatic trials")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", type=Path, default=ROOT)
    check(p.parse_args().report)
