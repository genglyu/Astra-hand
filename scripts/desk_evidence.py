"""Validate frozen desk trials and publish compact, pair-addressable evidence.

This script is entirely post hoc. It never runs a controller or fits on a test
example. It keeps scheduled repetitions, early stopping and motor-response
experiments separate, including any missing or physically invalid attempts.
"""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import desk_landing
import desk_relief
import desk_sweep
import numpy as np
from hand_stack import Executive, Mission
from hand_stats import (
    DRAWS,
    MODES,
    SEED,
    dist,
    groups,
    paired,
    read,
    records,
    resample,
    save,
)
from pass_variation import perturbations
from pen_policy import END
from pick_check import cases
from pick_corner import TASK_GRIP, TASK_PAIRS, TASK_SEED, corner_cases
from pick_world import OUT, ROOT
from table_vision import DECK

COMPARE = ("forget", "slow", "pulse", "stop")
RESPONSE = ("adaptive", "calibrate", "lead", "relieve")
FAULT = ("hardware", "recovery")
CORNERS = ("corners/base", "corners/guard")
GRIPS = ("grips/nominal", "grips/random")
PROBES = ("probe/default", "probe/fused")
EDGES = ("corner_spin/base", "corner_spin/guard")


def protocol(kind):
    if kind == "desk":
        return 26122873, {
            "opposite": 64,
            "mixed": 64,
            "hardware": 48,
            "boundary": 24,
            "roll": 24,
            "drop": 16,
            "recovery": 16,
            "area": 40,
            "rim": 24,
        }
    if kind in desk_relief.RUNS:
        return desk_relief.SEED, desk_relief.SIZES
    if kind in desk_sweep.RUNS:
        return desk_sweep.SEED, desk_sweep.SIZES
    if kind in EDGES:
        return TASK_SEED, {"corner": TASK_PAIRS}
    if kind in PROBES:
        return 39102913, {"opposite": 16, "mixed": 24, "hardware": 8}
    if kind in GRIPS:
        return 39102853, {"opposite": 24, "mixed": 24}
    if kind in COMPARE:
        return 26122873, {"opposite": 64, "mixed": 64, "hardware": 32, "roll": 16}
    if kind.startswith("response/"):
        if kind.split("/")[1] in ("lead", "relieve"):
            return 39102683, {
                "hardware": 32,
                "recovery": 8,
                "mixed": 2,
                "opposite": 2,
                "roll": 2,
            }
        return 39102683, {
            "hardware": 96,
            "recovery": 24,
            "mixed": 8,
            "opposite": 8,
            "roll": 8,
        }
    if kind.startswith("guidance/"):
        return 80731137, {"roll": 96, "jolt": 96}
    if kind == "pickup":
        return 29678922, {
            "opposite": 64,
            "mixed": 64,
            "hardware": 48,
            "drop": 32,
            "recovery": 32,
            "boundary": 32,
            "shifted": 16,
            "area": 64,
            "rim": 48,
        }
    raise ValueError(kind)


def grip_seed(kind):
    if kind in desk_sweep.RUNS:
        return desk_sweep.GRIP
    if kind in EDGES:
        return TASK_GRIP
    if kind in PROBES:
        return 39102914
    if kind == "grips/random":
        return 39102854
    return None


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_table(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def checked_audit(folder, rows):
    doc = read(folder / "audit.json")
    assert doc["world"] == sha(ROOT / "scripts/pick_world.py")
    assert doc["protocol_sha256"] == sha(folder / "protocol.json")
    assert doc["gravity"] == [0.0, 0.0, -9.81] and doc["timestep"] == 0.0005
    assert doc["n"] == len(doc["cases"]) > 0
    assert {p.name for p in folder.glob("*.npz")} == {
        v["archive"] for v in doc["cases"]
    }
    assert doc["total_ms"] == sum(v["duration_ms"] for v in doc["cases"])
    for v in doc["cases"]:
        r = rows[v["id"]]
        c = r["case"]
        assert v["archive"] == f"{c['group']}_{c['pair']}_{c['sign']:+d}.npz"
        assert v["duration_ms"] == r["elapsed_ms"]
        assert v["turns_scored"] == len(r.get("spin", []))
        assert v["sha256"] == sha(folder / v["archive"])
    errors = [max(v["max_error"].values()) for v in doc["cases"]]
    assert max(errors) <= 1e-9
    return {
        "protocol_sha256": doc["protocol_sha256"],
        "results_sha256": sha(folder / "results.jsonl"),
        "raw_archives_checked": doc["n"],
        "audit_ms": doc["total_ms"],
        "max_abs_error": max(errors),
        "mujoco": doc["version"],
        "motor_replays": {v["archive"]: v["sha256"] for v in doc["cases"]},
    }


def check_turn(turn):
    """Recheck all scalar and cycle conditions available in the compact log."""
    why = set(turn["reasons"])
    if "interrupted" in why:
        assert not turn["five"] and not turn["success"]
        return
    assert len(turn["cycles"]) == 5
    assert ("unsteady_wrist" in why) == (turn["wrist_mrad"] >= 10)
    assert ("other_hand" in why) == (turn["other_hand_ms"] > 0)
    assert ("brake_angle" in why) == (abs(turn["net"] - 5) >= 0.06)
    assert ("brake_drift" in why) == (turn["stop_drift_deg"] >= 7)
    assert ("com_span" in why) == (turn["stop_span_mm"] >= 2)
    assert ("catch_radius" in why or any("radius" in k for k in why)) == (
        turn["min_radius"] <= 0.08
    )
    good = not ({"unsteady_wrist", "other_hand", "catch_radius"} & why)
    valid = 0
    for i, (arc, total, low, mean, contact) in enumerate(turn["cycles"], 1):
        for name, fail in (
            ("arc", abs(arc - 1) >= 0.125),
            ("total", abs(total - i) >= 0.125),
            ("radius", low <= 0.08),
            ("mean", mean <= 0.29),
            ("support", contact <= 0.9),
        ):
            assert fail == (f"{name}_{i}" in why)
            good &= not fail
        valid += int(good)
    assert valid == turn["valid"] and (valid == 5) == turn["five"]
    assert turn["success"] == (not why)


def check_episode(row, cfg):
    assert not row["binary"]
    t, history = row["elapsed_ms"], row["events"]
    assert 0 < t <= 60000
    run = Executive(Mission(pickups=cfg["pickups"], attempts=cfg["attempts"]))
    for event in history:
        if event["state"] == "veto":
            run.fail(event["t"], event["reason"])
        else:
            run.enter(event["t"], event["state"])
    assert run.state == row["result"] and run.tries == row["tries"] <= 3
    assert run.nudges == row["nudges"] <= 5
    assert run.spin_count == len(row["spin"]) <= 3
    assert history[-1]["t"] == t
    errors = row["violations_ms"]
    assert all(0 <= i <= t for i in errors.values())
    thresholds = {
        "table": 1.3,
        "shaft": 1.3,
        "desk_contact": 1.3,
        "other_collision": 0.12,
    }
    for (k, bound), value in zip(thresholds.items(), row["depth_mm"], strict=True):
        assert (k in errors) == (value >= bound)
    assert ("overspeed" in errors) == (row["speed"] > 1)
    assert ("torque_clip" in errors) == bool(row["clips"])
    assert ("veto" in errors) == (row["result"] == "veto")
    assert row["safe"] == (not errors)
    cutoff = min(errors.values(), default=t + 1)
    holds = [e["t"] for e in history if e["state"] == "held"]
    assert row["declared"] == bool(holds)
    if holds:
        assert row["held"] == (
            holds[-1] >= 300
            and row["min_rise_mm"] > 70
            and row["holding"] > 0.9
            and row["drift_mm"] < 4
            and row["tilt_deg"] < 12
        )
    assert row["acquired"] == bool(holds and row["held"] and holds[-1] < cutoff)
    spins = [e for e in history if e["state"] == "spin"]
    assert row["transferred"] == bool(
        spins and spins[0]["t"] < cutoff and row["acquired"]
    )
    first_vote = None
    for j, (event, spin) in enumerate(zip(spins, row["spin"], strict=True), 1):
        check_turn(spin)
        end = event["t"] + event["probe_ms"] + END
        assert spin["prefix_safe"] == (end < cutoff)
        if "interrupted" in spin["reasons"]:
            continue
        assert end <= t
        if event["probe_ms"] == 0:
            prev = spins[j - 2]
            assert j > 1 and prev["retained"]
            assert event["t"] == prev["t"] + prev["probe_ms"] + END
            if cfg["policy"] != "forget":
                assert event["before"] == prev["after"]
        else:
            waited = cfg.get("timing") == "hold" and j == 1
            assert event["probe_ms"] == (120 if waited else 80)
            transfer = next(
                e
                for e in reversed(history)
                if e["state"] == "transfer" and e["t"] <= event["t"]
            )
            assert transfer["approved"] and transfer["loaded_ms"] >= 12
            assert (
                transfer["quiet_frames"] == 2 and transfer["let_go"] + 175 == event["t"]
            )
        if event["retained"] and event["forecast"]["approved"] and first_vote is None:
            first_vote = j
    assert row["five"] == bool(
        row["safe"] and row["transferred"] and any(s["five"] for s in row["spin"])
    )
    assert row["success"] == bool(
        row["safe"] and row["transferred"] and any(s["success"] for s in row["spin"])
    )
    assert row["sensor_stop"] == bool(cfg["stop_on_confidence"] and first_vote)
    if row["sensor_stop"]:
        assert len(spins) == first_vote and row["reason"] == "sensor_stop"
    assert row["confirmed_success"] == bool(
        row["sensor_stop"]
        and row["safe"]
        and row["transferred"]
        and row["spin"][-1]["success"]
    )


def check_source(root, kind):
    path = root / kind
    cfg = read(path / "protocol.json")
    rows = records(path)
    assert all(not r["binary"] for r in rows)
    if kind in CORNERS:
        assert cfg["seed"] == 39102737
        assert cfg["case_file"] == sha(root / "corners/cases.json")
        assert cfg["cases"] == read(root / "corners/cases.json") == corner_cases()
        assert cfg.get("edge_guard", False) == (path.name == "guard")
    elif kind in desk_relief.RUNS:
        assert cfg["seed"] == desk_relief.SEED
        file = root / "relief/cases.json"
        desk_relief.check_frozen(file)
        assert cfg["case_file"] == sha(file)
        assert cfg["cases"] == read(file) == cases(desk_relief.SEED, desk_relief.SIZES)
        for r in rows:
            desk_landing.verify(r, path)
            desk_relief.verify(r, path)
    elif kind in desk_sweep.RUNS:
        assert cfg["seed"] == desk_sweep.SEED
        file = root / "sweep/cases.json"
        assert cfg["case_file"] == sha(file)
        assert cfg["cases"] == read(file) == desk_sweep.sweep_cases()
        for r in rows:
            desk_landing.verify(r, path)
    elif kind in EDGES:
        assert cfg["seed"] == TASK_SEED
        file = root / "corner_spin/cases.json"
        assert cfg["case_file"] == sha(file)
        assert cfg["cases"] == read(file) == corner_cases(TASK_SEED, TASK_PAIRS)
    elif kind == "extensions":
        assert cfg["seed"] == 38150699
        assert cfg["case_file"] == sha(root / "coverage/extensions.json")
        assert cfg["cases"] == read(root / "coverage/extensions.json")
    else:
        seed, sizes = protocol(kind)
        assert cfg["seed"] == seed
        assert cfg["cases"] == cases(cfg["seed"], sizes)
    assert cfg.get("pick", cfg.get("weights")) == sha(ROOT / "models/pinch.npz")
    if "actor" in cfg:
        expected = "training/desk_regularized" if kind == "pulse" else "desk_spin"
        assert cfg["actor"] == sha(ROOT / f"models/{expected}.npz")
        assert cfg["observer"] == sha(ROOT / "models/turn_sense.npz")
        assert cfg["carry_prior"] == sha(ROOT / "models/carry_prior.npz")
        assert cfg["guidance"] == "predict" and not cfg["binary"]
        assert cfg["attempts"] == cfg["pickups"] == 3
        assert cfg["policy"] == (
            path.name
            if kind in ("forget", "slow", *desk_relief.RUNS)
            or kind.startswith("response/")
            else "adaptive"
        )
        assert cfg["stop_on_confidence"] == (
            kind in ("stop", "sweep/sensor", *desk_relief.RUNS)
            or kind.startswith("response/")
            or kind in (*GRIPS, *PROBES, *EDGES)
        )
        assert cfg["moving"] == any("disturbance" in c for c in cfg["cases"])
        assert cfg.get("isolated_planner", False) == (
            kind in (*GRIPS, *PROBES, *EDGES, *desk_sweep.RUNS, *desk_relief.RUNS)
        )
        assert cfg.get("landing_audit", False) == (
            kind in (*desk_sweep.RUNS, *desk_relief.RUNS)
        )
        assert cfg.get("onset_audit", False) == (kind in desk_relief.RUNS)
        if kind == "probe/fused":
            assert cfg["probe_load"] == sha(ROOT / "models/training/probe_load.npz")
        else:
            assert "probe_load" not in cfg
        assert cfg.get("edge_guard", False) == (
            kind in ("corner_spin/guard", *desk_sweep.RUNS)
        )
        if grip_seed(kind) is not None:
            assert cfg["grip_seed"] == grip_seed(kind)
            assert cfg["grip_delta_mm_deg"] == perturbations(
                cfg["grip_seed"], cfg["cases"]
            )
        else:
            assert "grip_seed" not in cfg and "grip_delta_mm_deg" not in cfg
        for r in rows:
            check_episode(r, cfg)
    else:
        assert cfg["shapes"] == sha(ROOT / "models/table_grips.npz")
        assert cfg["slide"] and not cfg["fixed"] and cfg["observer"] is None
        assert cfg.get("for_transfer", False) == (
            kind in CORNERS or kind == "extensions"
        )
        assert cfg["guidance"] == (
            path.name if kind.startswith("guidance/") else "predict"
        )
        assert cfg["period"] == 32 and cfg["delay"] == 24
        for r in rows:
            holds = [e["t"] for e in r["events"] if e["state"] == "held"]
            end = holds[-1] if holds else r["elapsed_ms"]
            assert r["declared"] == bool(holds)
            assert r["held"] == (
                end >= 300
                and r["min_rise_mm"] > 70
                and r["holding"] > 0.9
                and r["drift_mm"] < 4
                and r["tilt_deg"] < 12
            )
            assert r["safe"] == (
                max(r["depth_mm"]) < 1.3
                and r["depth_mm"][3] < 0.12
                and r["speed"] <= 1.0
                and not r["clips"]
                and r["result"] != "veto"
            )
            assert r["success"] == (r["declared"] and r["held"] and r["safe"])
    scores = read(path / "metrics.json")
    for name, a in groups(rows):
        assert scores[name]["n"] == len(a)
        assert scores[name]["success"] == sum(r["success"] for r in a)
    return rows, {"seed": cfg["seed"], **checked_audit(path, rows)}


def tag(r):
    c = r["case"]
    return c["group"], c["pair"], c["sign"]


def reference(a, b):
    index = {tag(r): r for r in a}
    subset = [index[tag(r)] for r in b]
    assert [r["case"] for r in subset] == [r["case"] for r in b]
    return subset


def comparison(a, b):
    """Differences are a minus b, with all unstarted episodes left in."""
    assert [r["case"] for r in a] == [r["case"] for r in b]
    draws = resample(a)
    answer = {}
    for name, fn in (
        ("success", lambda r: r["success"]),
        ("both", None),
        ("first_full", lambda r: r["success"] and r["spin"][0]["success"]),
        (
            "second_prefix",
            lambda r: (
                len(r["spin"]) >= 2
                and r["spin"][1]["success"]
                and r["spin"][1]["prefix_safe"]
            ),
        ),
        ("safe", lambda r: r["safe"]),
        ("shaft_violation", lambda r: "shaft" in r["violations_ms"]),
        ("confirmed", lambda r: r["confirmed_success"]),
        ("elapsed_ms", lambda r: r["elapsed_ms"]),
    ):
        binary = name != "elapsed_ms"
        if fn is None:
            # Repeating each binary pair once per half preserves pair weights.
            values = [
                np.repeat(np.reshape([r["success"] for r in x], (-1, 2)).all(1), 2)
                for x in (a, b)
            ]
        else:
            values = [np.array([fn(r) for r in x]) for x in (a, b)]
        diff = paired(*values, draws, binary=binary)
        if name == "both":
            for k in ("n", "gains", "losses"):
                diff[k] //= 2
        diff["values"] = [
            int(x.sum()) // (2 if name == "both" else 1) if binary else float(x.mean())
            for x in values
        ]
        answer[name] = diff
    return answer


def probability(rows):
    ok = np.array([r["success"] for r in rows])
    cluster = ok.reshape(-1, 2)
    draw = resample(rows)
    return {
        "fraction": float(ok.mean()),
        "ci95": np.quantile(cluster.mean(1)[draw].mean(1), [0.025, 0.975]).tolist(),
        "both": int(cluster.all(1).sum()),
        "both_ci95": np.quantile(cluster.all(1)[draw].mean(1), [0.025, 0.975]).tolist(),
    }


def voted(e):
    return bool(e.get("retained") and e["forecast"]["approved"])


def first_fault_stage(row):
    if not row["violations_ms"]:
        return None
    stamp = min(row["violations_ms"].values())
    # Violations use the end of a millisecond, event times its beginning.
    before = [e["state"] for e in row["events"] if e["t"] < stamp]
    if not before:
        return "initial"
    if before[-1] == "spin":
        return f"spin_{before.count('spin')}"
    return before[-1]


def compact(source, r, variations=None):
    c = r["case"]
    spins = [e for e in r["events"] if e["state"] == "spin"]
    slips = [e for e in r["events"] if e["state"] == "recover"]
    transfers = [e for e in r["events"] if e["state"] == "transfer"]
    a = r["spin"]
    calibration = [e["calibration"] for e in spins if "calibration" in e]
    first = next((j for j, s in enumerate(a, 1) if s["success"]), None)
    vote = next((j for j, e in enumerate(spins, 1) if voted(e)), None)

    def offset(stamp):
        return (
            round(spins[0][stamp][1] * spins[0]["direction"], 5)
            if spins and stamp in spins[0]
            else None
        )

    return {
        "run": source,
        **desk_landing.compact(r),
        "first_action_ms": r.get("onset_audit", {}).get("ms"),
        "pre_action_motor_sha256": r.get("onset_audit", {}).get("motor_sha256"),
        "pre_action_position_sha256": r.get("onset_audit", {}).get("position_sha256"),
        "id": r["id"],
        "group": c["group"],
        "pair": c["pair"],
        "sign": c["sign"],
        "mass_g": round(c["z"][0], 6),
        "com_mm": round(c["z"][1], 6),
        "mu": round(c["z"][2], 6),
        "x_mm": round(c["xy"][0] * 1000, 4),
        "y_mm": round(c["xy"][1] * 1000, 4),
        "yaw_rad": round(c["yaw"], 7),
        "pickup_attempts": r["tries"],
        "declared": int(r["declared"]),
        "held": int(r["held"]),
        "acquired": int(r["acquired"]),
        "transfer_gate": int(r["transferred"]),
        "five_before_brake": int(r["five"]),
        "placements": r["regrips"],
        "nudges": r["nudges"],
        "adjustment_actions": "|".join(
            e["skill"] for e in r["events"] if e["state"] == "nudge"
        ),
        "forced_release_ms": r["drop_ms"],
        "final_height_mm": round(r["last_mm"][2] - 1000 * DECK, 5),
        "recoveries": "|".join(e["reason"] for e in slips),
        "transfers": sum(bool(e.get("approved")) for e in transfers),
        "spin_attempts": len(a),
        "turn_pass": "".join(str(int(e["success"])) for e in a),
        "prefix_safe": "".join(str(int(e["prefix_safe"])) for e in a),
        "sensor_votes": "".join(str(int(voted(e))) for e in spins),
        "first_local_pass": first,
        "first_vote": vote,
        **{
            name: round(v, 6) if v is not None else None
            for name, v in zip(
                (
                    "start_x_mm",
                    "start_y_mm",
                    "start_z_mm",
                    "start_nx",
                    "start_ny",
                    "start_nz",
                ),
                a[0].get("start", [None] * 6) if a else [None] * 6,
                strict=True,
            )
        },
        **{
            name: round(v, 6) if v is not None else None
            for name, v in zip(
                (
                    "target_axial_mm",
                    "target_lateral_mm",
                    "target_depth_mm",
                    "target_pitch_deg",
                    "target_yaw_deg",
                ),
                variations[r["id"] // 2] if variations is not None else [None] * 5,
                strict=True,
            )
        },
        "probe_frames": spins[0].get("probe_valid") if spins else None,
        "com_80ms_mm": offset("before"),
        "com_800ms_mm": offset("after"),
        "spin_reasons": "|".join(",".join(t["reasons"]) or "pass" for t in a),
        "first_violation_ms": min(r["violations_ms"].values(), default=None),
        "first_violation_stage": first_fault_stage(r),
        "violations": "|".join(r["violations_ms"]),
        "full_safe": int(r["safe"]),
        "success": int(r["success"]),
        "sensor_stop": int(r["sensor_stop"]),
        "confirmed": int(r["confirmed_success"]),
        "elapsed_ms": r["elapsed_ms"],
        "response_ms": next(
            (
                round(e["response_ms"], 5)
                for e in transfers
                if e.get("response_ms") is not None
            ),
            None,
        ),
        "excess_ms": next(
            (e["excess_ms"] for e in transfers if "excess_ms" in e), None
        ),
        "max_advance_ms": max((e["advance_ms"] for e in calibration), default=None),
        "relief_ms": sum(e["relief_ms"] for e in calibration) if calibration else None,
        "peak_relief_mrad": round(max(e["relief_mrad"] for e in calibration), 5)
        if calibration
        else None,
        "outcome": "passed"
        if r["success"]
        else "limits"
        if not r["safe"]
        else "invalid_pick"
        if not r["acquired"]
        else "no_spin"
        if not a
        else "turn",
    }


def initial_grip(rows):
    starts = [
        r["spin"][0]["start"] for r in rows if r["spin"] and "start" in r["spin"][0]
    ]
    if not starts:
        return {"n": 0}
    p = np.asarray(starts)[:, :3]
    n = np.asarray(starts)[:, 3:]
    center = np.median(p, axis=0)
    normal = n.mean(axis=0)
    normal /= np.linalg.norm(normal)
    distances = np.linalg.norm(p - center, axis=1)
    directions = np.rad2deg(np.arccos(np.clip(n @ normal, -1, 1)))
    return {
        "n": len(starts),
        "center_mm": center.tolist(),
        "mean_axis": normal.tolist(),
        "distance_mm_p50_p95": np.quantile(distances, [0.5, 0.95]).tolist(),
        "direction_deg_p50_p95": np.quantile(directions, [0.5, 0.95]).tolist(),
    }


def confirmed_budgets(rows):
    """All assigned scenes stay in every denominator, including no-starts."""
    flags = np.asarray([r["confirmed_success"] for r in rows], dtype=bool)
    spins = np.asarray([len(r["spin"]) for r in rows])
    pickups = np.asarray([r["tries"] for r in rows])
    assert ((pickups >= 1) & (spins >= 1) | ~flags).all()

    def cumulative(cost):
        masks = [flags & (cost <= t) for t in (1, 2, 3)]
        return {
            "scenes": [int(m.sum()) for m in masks],
            "both": [int(m.reshape(-1, 2).all(1).sum()) for m in masks],
        }

    passed = [r for r in rows if r["confirmed_success"]]
    return {
        "n": len(rows),
        "by_sign": [sum(r["case"]["sign"] == sign for r in passed) for sign in (-1, 1)],
        "no_placement": sum(not r["regrips"] for r in passed),
        "first_pick_no_nudge": sum(
            r["tries"] == 1 and not r["regrips"] and not r["nudges"] for r in passed
        ),
        "spin_attempts": cumulative(spins),
        "pickup_attempts": cumulative(pickups),
        # Secondary, retrospective accounting. Do not reset the count on re-grasp.
        "spin_plus_extra_pickups": cumulative(spins + np.maximum(pickups - 1, 0)),
        **probability([dict(r, success=r["confirmed_success"]) for r in rows]),
    }


def counts(rows):
    success = [r for r in rows if r["success"]]
    turns = [s for r in rows for s in r["spin"] if "net" in s]
    first = [
        next(e for e in r["events"] if e["state"] == "spin")
        for r in rows
        if r["spin"] and "net" in r["spin"][0]
    ]
    cycles = [r for r in rows if r["spin"] and "net" in r["spin"][0]]
    true = [r["case"]["z"][1] for r in cycles]
    pre = [e["before"][1] * e["direction"] for e in first]
    post = [e["after"][1] * e["direction"] for e in first]

    def errors(estimated):
        if not estimated:
            return {}
        diff = np.asarray(estimated) - true
        return {
            "n": len(diff),
            "right_direction": int((np.array(estimated) * true > 0.0).sum()),
            "abstained": estimated.count(0),
            "mae_mm": float(np.mean(np.abs(diff))),
        }

    return {
        "n": len(rows),
        **(
            {"landing": desk_landing.statistics(rows)}
            if "landing_audit" in rows[0]
            else {}
        ),
        "attempts_started": [sum(len(r["spin"]) >= i for r in rows) for i in (1, 2, 3)],
        "within_full_safe": [
            sum(any(s["success"] for s in r["spin"][:i]) for r in success)
            for i in (1, 2, 3)
        ],
        "within_prefix_safe": [
            sum(
                any(s["success"] and s["prefix_safe"] for s in r["spin"][:i])
                for r in rows
            )
            for i in (1, 2, 3)
        ],
        "all_three": sum(
            len(r["spin"]) == 3 and all(s["success"] for s in r["spin"])
            for r in success
        ),
        "last_hold_valid": sum(r["declared"] and r["held"] for r in rows),
        "last_hold_before_violation": sum(r["acquired"] for r in rows),
        "transfer_gate": sum(r["transferred"] for r in rows),
        "five_before_brake": sum(r["five"] for r in rows),
        "success": len(success),
        "by_sign": [
            sum(r["case"]["sign"] == sign for r in success) for sign in (-1, 1)
        ],
        "safety_ok": sum(r["safe"] for r in rows),
        "violations": dict(Counter(k for r in rows for k in r["violations_ms"])),
        "first_violation_stage": dict(
            Counter(first_fault_stage(r) for r in rows if not r["safe"])
        ),
        "clean_but_no_transfer": sum(r["safe"] and not r["transferred"] for r in rows),
        "clean_but_no_pass": sum(
            r["safe"] and r["transferred"] and not r["success"] for r in rows
        ),
        "any_local_pass_but_unsafe": sum(
            not r["safe"] and any(s["success"] for s in r["spin"]) for r in rows
        ),
        "sensor_stop": sum(r["sensor_stop"] for r in rows),
        "stopped_local_pass": sum(
            r["sensor_stop"] and r["spin"][-1]["success"] for r in rows
        ),
        "confirmed": sum(r["confirmed_success"] for r in rows),
        "confirmed_budgets": confirmed_budgets(rows),
        "with_nudge": sum(r["nudges"] > 0 for r in rows),
        "tip_draw_scenes": sum(
            any(e.get("skill") == "tip_draw" for e in r["events"]) for r in rows
        ),
        "with_reposition": sum(r["regrips"] > 0 for r in rows),
        "success_no_placement": sum(not r["regrips"] for r in success),
        "success_first_pick_no_nudge": sum(
            r["tries"] == 1 and not r["regrips"] and not r["nudges"] for r in success
        ),
        "with_repeat_pick": sum(r["tries"] > 1 for r in rows),
        "forced_open": sum(r["drop_ms"] is not None for r in rows),
        "ended_below_desk": sum(r["last_mm"][2] < 1000 * DECK for r in rows),
        "max_waist_arm_mrad": max((s["wrist_mrad"] for s in turns), default=None),
        "other_hand_ms": sum(s["other_hand_ms"] for s in turns),
        "before": errors(pre),
        "after": errors(post),
        "mass_mae_g": float(
            np.mean(
                [
                    abs(e["after"][0] - r["case"]["z"][0])
                    for e, r in zip(first, cycles, strict=True)
                ]
            )
        )
        if cycles
        else None,
        "mu_mae": float(
            np.mean(
                [
                    abs(e["after"][2] - r["case"]["z"][2])
                    for e, r in zip(first, cycles, strict=True)
                ]
            )
        )
        if cycles
        else None,
        "initial_grip": initial_grip(rows),
        "median_s": float(np.median([r["elapsed_ms"] for r in rows]) / 1000),
        **probability(rows),
    }


def forecast(root, rows):
    report = read(root / "forecast/metrics.json")
    assert report["model"] == sha(ROOT / "models/turn_sense.npz")
    votes = []
    by_scene = []
    for r in rows:
        first = True
        for e, s in zip(
            [e for e in r["events"] if e["state"] == "spin"], r["spin"], strict=True
        ):
            if "net" not in s or not voted(e):
                continue
            votes.append(s)
            if first:
                by_scene.append(s)
                first = False
    p = report["precision"]["sensor_stop"]
    assert p["total"] == sum("net" in s for r in rows for s in r["spin"])
    assert p["declared"] == len(votes) and p["true"] == sum(s["success"] for s in votes)

    def count(items):
        return {
            "votes": len(items),
            "local_pass": sum(s["success"] for s in items),
            "prefix_pass": sum(s["success"] and s["prefix_safe"] for s in items),
        }

    return {
        "model": report["model"],
        "horizon_ms": report["horizon_ms"],
        "windows": report["counts"],
        "statistics": report["statistics"],
        "errors": {g: report["errors"][g] for g in ("all_moving", "no_recent_frame")},
        "classification": report["precision"],
        "all_attempts": count(votes),
        "first_vote_per_scene": count(by_scene),
    }


def coverage(root):
    folder = root / "coverage"
    stats, envelope = (
        read(folder / name) for name in ("metrics.json", "envelope.json")
    )
    assert stats["seed"] == 38150699
    assert stats["prior"] == sha(ROOT / "models/carry_prior.npz")
    rows = [json.loads(w) for w in (folder / "results.jsonl").read_text().splitlines()]
    n = {"area": 960, "rim": 480, "mixed": 960}
    assert sum(n.values()) == len(rows) == envelope["n"]
    original = cases(stats["seed"], n)
    single = {(c["group"], c["pair"]): c for c in original[::2]}
    assert len({(r["group"], r["pair"]) for r in rows}) == len(rows)
    for row in rows:
        c = single[row["group"], row["pair"]]
        assert c["xy"] == row["xy"] and c["yaw"] == row["yaw"]
    for group, count in n.items():
        assert count == stats[group]["n"]
        assert (
            Counter(r["kind"] for r in rows if r["group"] == group)
            == stats[group]["routes"]
        )
    difficult = {
        (r["group"], r["pair"]) for r in rows if r["kind"] not in ("direct", "regrip")
    }
    assert sorted(
        tag({"case": c}) for c in original if (c["group"], c["pair"]) in difficult
    ) == sorted(tag({"case": c}) for c in read(folder / "extensions.json"))
    for c in read(folder / "extensions.json")[::2]:
        assert c == single[c["group"], c["pair"]]
    unresolved = {(r["group"], r["pair"]) for r in rows if r["kind"] == "unresolved"}
    assert unresolved == {(r["group"], r["pair"]) for r in envelope["unresolved"]}
    assert envelope["excluded"] == sum(
        r["gap_below_13mm"] > 0 for r in envelope["unresolved"]
    )
    return stats, envelope


def pickup(root, sources, out, partial, core=False):
    result = {}
    compact_rows = []
    corner_data = []
    for name in ("pickup", "extensions", *["guidance/" + m for m in MODES], *CORNERS):
        if name in CORNERS and (
            core or (partial and not (root / name / "audit.json").is_file())
        ):
            continue
        data, sources[name] = check_source(root, name)
        if name in CORNERS:
            corner_data.append(data)
        result[name] = {
            "n": len(data),
            "success": sum(r["success"] for r in data),
            "within": [
                sum(r["success"] and r["tries"] <= i for r in data) for i in (1, 2, 3)
            ],
            "false_accept": sum(r["declared"] and not r["held"] for r in data),
            "ended_below_desk": sum(r["last_mm"][2] < 1000 * DECK for r in data),
            "safe": sum(r["safe"] for r in data),
            "median_ms": float(np.median([r["elapsed_ms"] for r in data])),
            "failures": dict(
                Counter(
                    r["reason"] or ("unsafe" if not r["safe"] else "not_held")
                    for r in data
                    if not r["success"]
                )
            ),
            "nudges": dict(
                Counter(
                    e["skill"]
                    for r in data
                    for e in r["events"]
                    if e["state"] == "nudge"
                )
            ),
            "tip_draw_scenes": sum(
                any(e.get("skill") == "tip_draw" for e in r["events"]) for r in data
            ),
            **probability(data),
        }
        for r in data:
            c = r["case"]
            live = r.get("tracking") or {}
            d = {
                "run": name,
                "id": r["id"],
                "group": c["group"],
                "pair": c["pair"],
                "sign": c["sign"],
                "mass_g": round(c["z"][0], 6),
                "com_mm": round(c["z"][1], 6),
                "mu": round(c["z"][2], 6),
                "yaw_rad": round(c["yaw"], 7),
                "nudges": "|".join(
                    e["skill"] for e in r["events"] if e["state"] == "nudge"
                ),
                "tries": r["tries"],
                "success": int(r["success"]),
                "safe": int(r["safe"]),
                "declared": int(r["declared"]),
                "held": int(r["held"]),
                "reason": r["reason"],
                "elapsed_ms": r["elapsed_ms"],
                "final_height_mm": round(r["last_mm"][2] - 1000 * DECK, 5),
                "min_rise_mm": r["min_rise_mm"],
                "holding": r["holding"],
                "drift_mm": r["drift_mm"],
                "tilt_deg": r["tilt_deg"],
                "x_mm": round(c["xy"][0] * 1000, 4),
                "y_mm": round(c["xy"][1] * 1000, 4),
            }
            for k in (
                "reaction_ms",
                "wrist_ms",
                "tracking_mae_mm",
                "ahead_mae_mm",
                "at_descent_mm",
            ):
                v = live.get(k)
                d[k] = round(v, 6) if v is not None else None
            compact_rows.append(d)
    if len(corner_data) == 2:
        base, guard = corner_data
        assert [r["case"] for r in base] == [r["case"] for r in guard]
        draws = resample(base)
        result["corner_contrasts"] = {
            field: paired(
                [r[field] for r in guard],
                [r[field] for r in base],
                draws,
                binary=field != "elapsed_ms",
            )
            for field in ("success", "safe", "elapsed_ms")
        }
    write_table(out / "pickup.csv", compact_rows)
    g = read(root / "guidance/contrasts.json")
    for name in MODES:
        m = g["metrics"][name]["all"]
        s = result["guidance/" + name]
        assert (
            m["n"] == s["n"]
            and m["acquired"] == s["success"]
            and m["initial"] == s["within"][0]
        )
        for k in (
            "reaction_ms",
            "wrist_ms",
            "tracking_mae_mm",
            "ahead_mae_mm",
            "at_descent_mm",
        ):
            s[k] = m[k]
    result["guidance_contrasts"] = {k: x["all"] for k, x in g["contrasts"].items()}
    result["coverage"], result["envelope"] = coverage(root)
    result["reflex"] = read(root / "reflex/metrics.json")
    assert result["reflex"]["weight"] == sha(ROOT / "models/pinch.npz")
    assert result["reflex"]["shapes"] == sha(ROOT / "models/table_grips.npz")
    from pinch_test import MODES as REFLEX
    from pinch_test import describe

    with np.load(root / "reflex/samples.npz", allow_pickle=False) as records:
        for mode in REFLEX:
            np.testing.assert_array_equal(
                records["constant"][:, :10], records[mode][:, :10]
            )
            metrics = json.loads(json.dumps(describe(records[mode])))
            assert metrics == result["reflex"]["metrics"][mode]
    result["reflex"]["samples_sha256"] = sha(root / "reflex/samples.npz")
    result["reflex"]["calibration_sha256"] = sha(
        ROOT / "models/training/pinch_reference.npz"
    )
    return result


def decision_paths(planned, sensor):
    """Explain the effect of stopping only where both trajectories share a prefix."""
    paired = desk_landing.paired_checks(planned, sensor)
    unpaired = set(paired["mismatched_ids"])
    labels = (
        "shortened",
        "avoided_later_violation",
        "missed_later_pass",
        "stopped_after_violation",
        "stopped_without_local_pass",
        "passed_without_stop",
    )
    paths = {key: [] for key in labels}
    for a, b in zip(planned, sensor, strict=True):
        i = b["id"]
        if i in unpaired:
            continue
        n = len(b["spin"])
        assert a["spin"][:n] == b["spin"]
        assert a["elapsed_ms"] >= b["elapsed_ms"]
        if b["sensor_stop"]:
            if a["elapsed_ms"] > b["elapsed_ms"]:
                paths["shortened"].append(i)
            if not b["safe"]:
                paths["stopped_after_violation"].append(i)
            if not b["spin"][-1]["success"]:
                paths["stopped_without_local_pass"].append(i)
        elif b["success"]:
            paths["passed_without_stop"].append(i)
        if b["success"] and not a["success"]:
            assert (
                b["sensor_stop"] and min(a["violations_ms"].values()) > b["elapsed_ms"]
            )
            paths["avoided_later_violation"].append(i)
        if a["success"] and not b["success"]:
            assert b["sensor_stop"] and any(s["success"] for s in a["spin"][n:])
            paths["missed_later_pass"].append(i)
    return paths


def first_decisions(rows):
    """Describe first-attempt permit coverage before retry counts can diverge."""
    started = [r for r in rows if r["spin"]]
    first = [
        (r["spin"][0], next(e for e in r["events"] if e["state"] == "spin"))
        for r in started
    ]
    valid = [(s, e) for s, e in first if s["success"] and s["prefix_safe"]]
    return {
        "started": len(first),
        "local_pass": sum(s["success"] for s, e in first),
        "first_vote": sum(voted(e) for s, e in first),
        "prefix_pass": len(valid),
        "voted_prefix_pass": sum(voted(e) for s, e in valid),
        "min_radius_prefix_pass": dist([s["min_radius"] for s, e in valid]),
        "predicted_radius_prefix_pass": dist(
            [e["forecast"]["min_radius"] for s, e in valid]
        ),
    }


def intervention(rows):
    packets = [
        [e["calibration"] for e in r["events"] if "calibration" in e] for r in rows
    ]
    return {
        "logged": sum(bool(a) for a in packets),
        "advance_scenes": sum(any(e["advance_ms"] > 0 for e in a) for a in packets),
        "relief_scenes": sum(any(e["relief_ms"] > 0 for e in a) for a in packets),
        "relief_ms": sum(e["relief_ms"] for a in packets for e in a),
    }


def response(study):
    a, b = study["response/calibrate"], study["response/adaptive"]
    result = {}
    for key, selected in (
        ("fault", lambda r: r["case"]["group"] in FAULT),
        ("nominal", lambda r: r["case"]["group"] not in FAULT),
        ("all", lambda r: True),
    ):
        one, two = ([r for r in rows if selected(r)] for rows in (a, b))
        first = [
            next(
                (
                    e
                    for e in r["events"]
                    if e["state"] == "transfer" and "excess_ms" in e
                ),
                None,
            )
            for r in one
        ]
        first = [e for e in first if e]
        result[key] = {
            "calibrate": counts(one),
            "adaptive": counts(two),
            "contrast": comparison(one, two),
            "applied": intervention(one),
            "first_decisions": {
                "adaptive": first_decisions(two),
                "calibrate": first_decisions(one),
            },
            "measured_ms": dist([e["response_ms"] for e in first]),
            "excess_ms": dict(Counter(str(e["excess_ms"]) for e in first)),
        }
    ref = study["response/lead"]
    assert [r["case"] for r in ref] == [r["case"] for r in study["response/relieve"]]
    for part, is_fault in (("fault", True), ("nominal", False)):
        component = {}
        subset = [r for r in ref if (r["case"]["group"] in FAULT) == is_fault]
        for name in RESPONSE:
            trial = reference(study["response/" + name], subset)
            component[name] = {
                "counts": counts(trial),
                "applied": intervention(trial),
                "first_decisions": first_decisions(trial),
                "contrast_vs_original": comparison(trial, reference(b, subset)),
            }
        result["factorial_" + part] = component
    return result


def report(root, out, partial=False, core=False, survey=False):
    if not __debug__:
        raise RuntimeError("Do not disable evidence assertions")
    out.mkdir(exist_ok=True, parents=True)
    evidence = {
        "scope": "partial"
        if partial
        else "core"
        if core
        else "survey"
        if survey
        else "extended",
        "pair_bootstrap": {"draws": DRAWS, "seed": SEED},
        "sources": {},
        "groups": {},
        "contrasts": {},
    }
    sources = evidence["sources"]
    study = {}
    all_rows = []
    for name in (
        "desk",
        *COMPARE,
        *["response/" + x for x in RESPONSE],
        *GRIPS,
        *PROBES,
        *EDGES,
        *desk_sweep.RUNS,
        *desk_relief.RUNS,
    ):
        if survey and name in desk_relief.RUNS:
            continue
        if core and name not in ("desk", *COMPARE):
            continue
        path = root / name
        if partial and (
            not (path / "results.jsonl").exists() or not (path / "audit.json").exists()
        ):
            continue
        data, sources[name] = check_source(root, name)
        study[name] = data
        variations = read(path / "protocol.json").get("grip_delta_mm_deg")
        all_rows.extend(compact(name, r, variations) for r in data)
        evidence["groups"][name] = {g: counts(a) for g, a in groups(data)}
        if name in COMPARE:
            pair_ref = reference(study["desk"], data)
            evidence["contrasts"]["desk_minus_" + name] = {
                "difference": comparison(pair_ref, data),
                "desk": counts(pair_ref),
                "alternative": counts(data),
            }
        print(name, len(data), sum(r["success"] for r in data), flush=True)
    if all("response/" + x in study for x in RESPONSE):
        evidence["response"] = response(study)
    if all(name in study for name in GRIPS):
        a, b = (study[name] for name in GRIPS)
        matched = [
            (x["spin"][0]["start"], y["spin"][0]["start"])
            for x, y in zip(a, b, strict=True)
            if x["spin"]
            and y["spin"]
            and "start" in x["spin"][0]
            and "start" in y["spin"][0]
        ]
        evidence["grips"] = {
            "contrast": comparison(b, a),
            "matched_center_change_mm": dist(
                [np.linalg.norm(np.subtract(x[:3], y[:3])) for x, y in matched]
            ),
            "matched_axis_change_deg": dist(
                [
                    np.rad2deg(np.arccos(np.clip(np.dot(x[3:], y[3:]), -1, 1)))
                    for x, y in matched
                ]
            ),
        }
    if all(name in study for name in desk_relief.RUNS):
        a, b = (study[name] for name in desk_relief.RUNS)
        evidence["relief"] = {
            "contrast": comparison(b, a),
            "onset": desk_relief.compare_onset(a, b),
            "applied": intervention(b),
            "first_decisions": {
                "adaptive": first_decisions(a),
                "relieve": first_decisions(b),
            },
            "controller_sha256": desk_relief.CORRECTION,
        }
    if all(name in study for name in desk_sweep.RUNS):
        planned, sensor = (study[name] for name in desk_sweep.RUNS)
        evidence["sweep"] = {
            "contrast": comparison(sensor, planned),
            "prefix": desk_landing.paired_checks(planned, sensor),
            "decision_paths": decision_paths(planned, sensor),
            "pose_seed": desk_sweep.POSE,
            "grip_seed": desk_sweep.GRIP,
        }
    if all(name in study for name in EDGES):
        base, guard = (study[name] for name in EDGES)
        evidence["corner_spin"] = {"contrast": comparison(guard, base)}
    if all(name in study for name in PROBES):
        from pass_load_scores import evaluate

        default, fused = (study[name] for name in PROBES)
        evidence["probe"] = evaluate(root / "probe", default, fused)
        evidence["probe"]["contrast"] = comparison(fused, default)
    write_table(out / "episodes.csv", all_rows)
    evidence["forecast"] = forecast(root, study["desk"])
    evidence["pickup"] = pickup(root, sources, out, partial, core)
    evidence["tables"] = {k: sha(out / k) for k in ("episodes.csv", "pickup.csv")}
    save(out / "summary.json", evidence)
    print(
        "Verified",
        len(all_rows),
        "desk trials and",
        sum(s["raw_archives_checked"] for s in sources.values()),
        "motor archives",
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=OUT)
    ap.add_argument("--out", type=Path)
    scope = ap.add_mutually_exclusive_group()
    scope.add_argument(
        "--core",
        action="store_true",
        help="Require all five desk studies, pickup, coverage, guidance and reflex",
    )
    scope.add_argument(
        "--partial",
        action="store_true",
        help="Permit unfinished comparison arms during a long run",
    )
    scope.add_argument(
        "--survey",
        action="store_true",
        help="Complete through the table survey, excluding the later relief replication",
    )
    opts = ap.parse_args()
    report(
        opts.root,
        opts.out or (opts.root / "evidence"),
        opts.partial,
        opts.core,
        opts.survey,
    )
