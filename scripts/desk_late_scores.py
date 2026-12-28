"""After-the-fact timing, exposure and actuator checks on three frozen arms."""

import csv
import json
from collections import Counter

import desk_landing
import desk_relief
import numpy as np
from desk_evidence import checked_audit, compact, comparison, counts, write_table
from desk_late import (
    ACTOR,
    DATA,
    MODES,
    ORIGINAL,
    POLICY,
    SEED,
    SENSE,
    SHARDS,
    capture,
    records,
    specs,
)
from desk_relief_export import extract
from hand_runtime import FORECAST, frame
from hand_stats import read
from pass_delay import CalibratedStream, opening_delay
from pass_late import CameraClock, confidence
from pass_policy import END, PROBE
from pen_lab import U0
from pen_protocol import checksum, dump
from pick_world import MOTORS
from spin_camera import observe


def compare_legacy(root, pilot):
    old = root / "response/relieve"
    if not (old / "audit.json").is_file():
        return {"available": False}
    assert checksum(old / "protocol.json") == ORIGINAL
    meta = read(old / "audit.json")
    original = list(map(json.loads, (old / "results.jsonl").read_text().splitlines()))[
        81
    ]
    path = old / capture(original["case"])
    assert original["id"] == 81 and original["case"] == pilot["case"]
    assert next(r["sha256"] for r in meta["cases"] if r["id"] == 81) == checksum(path)
    differences = {}
    elapsed = pilot["elapsed_ms"]
    with (
        np.load(path, allow_pickle=False) as a,
        np.load(root / "late/original/ontime" / path.name, allow_pickle=False) as b,
    ):
        for name in ("u", "q", "demand", "encoders", "ends_px", "close_t", "close_rgb"):
            x, y = a[name], b[name]
            if x.shape != y.shape:
                differences[name] = {"original_shape": x.shape, "new_shape": y.shape}
            elif np.array_equal(x, y, equal_nan=True):
                differences[name] = 0
            else:
                differences[name] = "mismatch"

    def without_timing(r):
        return [{k: v for k, v in e.items() if k != "fit_ms"} for e in r["events"]]

    return {
        "available": True,
        "reference_sha256": checksum(path),
        "signals": differences,
        "events_except_fit_time_equal": without_timing(pilot)
        == without_timing(original),
        "elapsed_ms": elapsed,
    }


def infer(samples, actor, sense, mode):
    """Replay from the window of received RGB, angles and self-issued opening requests."""
    lag, advance = opening_delay(samples["opening_request"], samples["opening_angles"])
    ctrl = CalibratedStream(actor, None, sense, "relieve", advance)
    clock = None if mode == "ontime" else CameraClock(ctrl, mode)
    measurements = []
    commands = []
    for t, q in enumerate(samples["angles"]):
        if t % 40 == 0:
            i = t // 40
            exposure = int(samples["exposure_ms"][i])
            points, ends = frame(samples["near_rgb"][i], int(samples["direction"]))
            if i < 3:
                measurements.append((points, ends))
            if clock:
                clock.receive(exposure, t, points, ends)
            else:
                ctrl.image(exposure, t, ends)
        if clock:
            clock.before_update(t)
        cmd = ctrl.update(t, q)
        commands.append(U0 if cmd is None else cmd.copy())
        if clock and 80 <= t < 111:
            assert 60 not in ctrl.frames
            assert np.isnan(ctrl.agent.p[0]).all()
        if t == 111:
            assert np.array_equal(ctrl.frames[60], measurements[2][1], equal_nan=True)
    obs = ctrl.horizon.report()
    cal = ctrl.info()
    return (
        {
            "commands": np.stack(commands),
            "response": [lag, advance],
            "state": [ctrl.start, ctrl.estimate],
            "forecast": [obs[k] for k in (*FORECAST, "approved")],
            "calibration": [cal[k] for k in ("advance_ms", "relief_mrad", "relief_ms")],
        },
        measurements,
        clock.info() if clock else None,
    )


def diagnostics(path, row, mode, actor, sense):
    event = next((e for e in row["events"] if e["state"] == "spin"), None)
    result = compact(mode, row)
    with np.load(path, allow_pickle=False) as src:
        q, u = src["q"], src["u"]
        assert desk_relief.onset(row, q, u) == row["onset_audit"]
        assert (
            desk_landing.score(row, q, u, src["hits"], src["depth"])
            == row["landing_audit"]
        )
        if event is None:
            result["decision"] = "no_spin"
            return result, None
        _start, begin, sensors, expected = extract(row, src)
        predicted, measurements, clock = infer(sensors, actor, sense, mode)
        maximum = 0.0
        assert predicted.keys() == expected.keys()
        for k, a in predicted.items():
            maximum = max(maximum, float(np.max(np.abs(np.subtract(a, expected[k])))))
            np.testing.assert_allclose(a, expected[k], rtol=0, atol=1e-10)
        assert clock == event.get("probe_timing")
        flags = [bool(np.isfinite(e).all()) for _, e in measurements]
        visible = clock["visible_at_80"] if clock else flags
        assert visible[:2] == flags[:2]
        if clock:
            assert not visible[2] and clock["arrivals"] == [0, 40, 111]
        assert sum(flags) == event["probe_valid"]
        result.update(
            probe_frames=sum(visible),
            exposed_valid=sum(flags),
            visible_at_80="".join(str(int(v)) for v in visible),
            frame3_delivered_ms=111 if clock else 80,
            decision=clock["decision"] if clock else "disabled",
            direction=event["direction"],
            before_axis_mm=event["before"][1],
            after_axis_mm=event["after"][1],
            sensor_max_error=maximum,
        )
        for i, (points, ends) in enumerate(measurements, 1):
            fit = observe(points)
            result[f"rings_{i}"] = "|".join(map(str, fit[-1])) if fit else ""
            result[f"fit_{i}_px"] = fit[2] if fit else None
            result[f"trusted_{i}"] = int(confidence(points, ends))
        if result["decision"] == "used":
            assert result["trusted_1"] == result["trusted_2"] == 1 and visible == [
                True,
                True,
                False,
            ]
            if flags[2]:
                err = np.linalg.norm(
                    np.subtract(clock["predicted_px"], measurements[2][1]), axis=1
                )
                result["preview_mean_error_px"] = float(err.mean())
        side = event["side"]
        origin = begin + PROBE
        stop = origin + END
        assert stop <= len(u)
        return result, {
            "request": expected["commands"][PROBE:].copy(),
            "motor": u[origin:stop, 22 * side : 22 * (side + 1)].copy(),
            "angle": q[origin + 1 : stop + 1, MOTORS[side]].copy(),
            "start_angles": q[origin, MOTORS[side]].copy(),
            "measurements": np.stack([e for _, e in measurements]),
        }


def deviations(a, b):
    out = {}
    for name in ("request", "motor", "angle"):
        d = np.rad2deg(np.abs(a[name] - b[name]))
        assert d.shape == (END, 22)
        for scope, n in (
            ("first", 1),
            ("prearrival", 31),
            ("settle", 240),
            ("turn", END),
        ):
            out[f"{name}_{scope}_deg"] = float(d[:n].max())
        tick, index = np.unravel_index(d.argmax(), d.shape)
        out[f"{name}_turn_ms"] = int(tick) + PROBE + int(name == "angle")
        out[f"{name}_joint"] = int(index)
    return out


def paired_details(folder, lookup, actor, sense):
    details = {}
    traces = {}
    for mode in MODES:
        row = lookup[mode]
        path = folder / mode / capture(row["case"])
        details[mode], traces[mode] = diagnostics(path, row, mode, actor, sense)
    for mode in MODES:
        a = traces[mode]
        row = details[mode]
        identical = lookup[mode]["onset_audit"] == lookup["ontime"]["onset_audit"]
        row["prefix_match"] = int(identical)
        if a is None:
            continue
        for other in ("ontime", "late"):
            b = traces[other]
            if b is None:
                continue
            if lookup[other]["onset_audit"] == lookup[mode]["onset_audit"]:
                assert np.array_equal(
                    a["measurements"], b["measurements"], equal_nan=True
                )
            row.update({f"vs_{other}_{k}": v for k, v in deviations(a, b).items()})
        if (
            mode == "preview"
            and row["decision"] != "used"
            and lookup["late"]["onset_audit"] == lookup[mode]["onset_audit"]
        ):
            assert lookup[mode]["landing_audit"] == lookup["late"]["landing_audit"]
    return details, traces


def pilot_trace(a, b):
    """Envelope at each real timestamp. Joint angles trail their requests by 1 ms."""
    rows = [{"t_ms": t} for t in range(PROBE, PROBE + END + 1)]
    for signal in ("request", "motor", "angle"):
        diff = np.rad2deg(np.abs(a[signal] - b[signal]))
        if signal == "angle":
            first = np.rad2deg(np.abs(a["start_angles"] - b["start_angles"]))
            diff = np.vstack((first, diff))
        for i, row in enumerate(rows):
            row[signal + "_deg"] = float(diff[i].max()) if i < len(diff) else None
            row[signal + "_joint"] = int(diff[i].argmax()) if i < len(diff) else None
    return rows


def notes(rows):
    active = [r for r in rows if r["decision"] != "no_spin"]
    ret = {
        "n": len(rows),
        "started": len(active),
        "two_earlier_fits": sum(r["visible_at_80"].startswith("11") for r in active),
        "two_trusted_fits": sum(r["trusted_1"] == r["trusted_2"] == 1 for r in active),
        "third_fitted": sum(bool(r["rings_3"]) for r in active),
        "third_absent_ids": [r["id"] for r in active if not r["rings_3"]],
        "preview_errors_px": [
            r["preview_mean_error_px"] for r in active if "preview_mean_error_px" in r
        ],
        "changed_first_request": [
            r["id"]
            for r in active
            if r["prefix_match"] and r["vs_ontime_request_first_deg"] > 1e-9
        ],
        "prefix_match": sum(r["prefix_match"] for r in rows),
        "decision": dict(Counter(r["decision"] for r in rows)),
        "sensor_replay_max_error": max(
            (r["sensor_max_error"] for r in active), default=None
        ),
        "confirmed_by_sign": [
            sum(r["confirmed"] for r in rows if r["sign"] == s) for s in (-1, 1)
        ],
        "full_safe_cumulative": [
            sum(r["success"] and "1" in r["turn_pass"][:j] for r in rows)
            for j in (1, 2, 3)
        ],
        "confirmed_cumulative": [
            sum(r["confirmed"] and r["spin_attempts"] <= j for r in rows)
            for j in (1, 2, 3)
        ],
        "id_used": [r["id"] for r in rows if r["decision"] == "used"],
        "id_failed": [r["id"] for r in rows if not r["success"]],
        "id_unconfirmed": [r["id"] for r in rows if not r["confirmed"]],
    }
    for t in (80, 800):
        estimates = [(r[f"com_{t}ms_mm"], r["com_mm"]) for r in active]
        correct = [
            bool(r[f"com_{t}ms_mm"] and r[f"com_{t}ms_mm"] * r["sign"] > 0)
            for r in rows
        ]
        ret[str(t)] = {
            "correct_by_sign": [sum(correct[::2]), sum(correct[1::2])],
            "both_signs_correct": sum(
                a and b for a, b in zip(correct[::2], correct[1::2], strict=True)
            ),
            "signed_correct": sum(x * y > 0 for x, y in estimates),
            "abstained": sum(x == 0 for x, y in estimates),
            "abs_error_mean_mm": float(np.mean([abs(x - y) for x, y in estimates]))
            if estimates
            else None,
        }
    if active:
        for k in (
            "request_first_deg",
            "request_turn_deg",
            "angle_turn_deg",
            "motor_turn_deg",
        ):
            v = [r["vs_ontime_" + k] for r in active if r["prefix_match"]]
            ret[k] = {
                "n": len(v),
                "maximum": max(v, default=None),
                "median": float(np.median(v)) if v else None,
            }
    return ret


def novel_check(root, rows):
    def key(r):
        return tuple(float(r[k]) for k in ("x_mm", "y_mm", "yaw_rad"))

    current = {key(r) for r in rows}
    assert len(current) == 16
    base = root / "evidence"
    if not (base / "episodes.csv").exists():
        return {"unique": 16}
    previous = set()
    for name in ("episodes.csv", "pickup.csv"):
        with (base / name).open() as f:
            previous.update(key(r) for r in csv.DictReader(f))
    return {
        "unique": 16,
        "previous_unique": len(previous),
        "exact_overlap": len(previous & current),
    }


def report(root, original_only=False):
    base = root / "late"
    actor, sense = (dict(np.load(f, allow_pickle=False)) for f in (ACTOR, SENSE))
    out = {
        "seed": SEED,
        "cases_sha256": DATA,
        "preview_sha256": POLICY,
        "reference_protocol_sha256": ORIGINAL,
        "sources": {},
    }
    raw = {k: [] for k in MODES}
    all_rows = []
    for shard in ("original",) if original_only else SHARDS:
        collection = {}
        for mode in MODES:
            cfg, opt = specs(root, shard, mode)
            rows = records(opt.out, cfg)
            collection[mode] = {r["id"]: r for r in rows}
            assert {r["id"] for r in rows} == set(cfg["selected_ids"])
            meta = checked_audit(opt.out, collection[mode])
            assert meta["raw_archives_checked"] == len(rows)
            out["sources"][shard + "/" + mode] = meta
            if shard != "original":
                raw[mode].extend(rows)
        for i in cfg["selected_ids"]:
            record = {k: collection[k][i] for k in MODES}
            if shard == "original":
                out["historical_match"] = compare_legacy(root, record["ontime"])
            detail, traces = paired_details(base / shard, record, actor, sense)
            if shard == "original":
                series = pilot_trace(traces["ontime"], traces["late"])

            for mode in MODES:
                all_rows.append({"shard": shard, **detail[mode]})
            print(
                shard,
                i,
                [detail[k]["decision"] for k in MODES],
                [detail[k]["confirmed"] for k in MODES],
                flush=True,
            )
    if not original_only:
        summary = {}
        for mode, rows in raw.items():
            rows.sort(key=lambda r: r["id"])
            assert [r["id"] for r in rows] == list(range(32))
            compact_rows = sorted(
                [r for r in all_rows if r["shard"] != "original" and r["run"] == mode],
                key=lambda r: r["id"],
            )
            summary[mode] = {"counts": counts(rows), "timing": notes(compact_rows)}
        out["novelty_csv_precision"] = novel_check(root, compact_rows)
        out["independent"] = summary
        out["contrasts"] = {
            f"{a}_minus_{b}": comparison(raw[a], raw[b])
            for a, b in (("late", "ontime"), ("preview", "late"), ("preview", "ontime"))
        }
    stem = "late_original" if original_only else "late_probe"
    trace_path = base / (stem + "_trace.csv")
    write_table(trace_path, series)
    out["trace_sha256"] = checksum(trace_path)
    csv_path = base / (stem + ".csv")
    keys = list(dict.fromkeys(k for r in all_rows for k in r))
    write_table(csv_path, [{k: r.get(k) for k in keys} for r in all_rows])
    out["table_sha256"] = checksum(csv_path)
    dump(base / (stem + ".json"), out)
    print(
        "Verified",
        len(all_rows),
        "scenes",
        len(all_rows) - 3,
        "independent-arm records",
    )
