"""Verify physical windows, sensor-only commands and all paired hold outcomes."""

import csv
import hashlib
from pathlib import Path

import desk_landing
import desk_late
import desk_relief
import numpy as np
from desk_evidence import (
    checked_audit,
    compact,
    comparison,
    counts,
    first_decisions,
    write_table,
)
from desk_hold import FROZEN, SPLITS, check_window, spec
from desk_late_scores import infer
from desk_relief_export import extract
from hand import axis
from hand_runtime import FORECAST, frame
from hand_stats import read
from pass_delay import CalibratedStream, opening_delay
from pass_hold import WAIT, HoldClock
from pass_policy import END, PROBE
from pen_lab import U0
from pen_protocol import checksum, dump
from pick_world import ARMS, NQ

MODES = ("ontime", "late", "hold")


def infer_hold(samples, actor, sense):
    lag, advance = opening_delay(samples["opening_request"], samples["opening_angles"])
    cal = "relieve", advance
    ctrl = CalibratedStream(actor, None, sense, *cal)
    clock = HoldClock(ctrl, actor, sense, cal)
    commands = []
    measured = {}
    assert len(samples["angles"]) == PROBE + WAIT + END
    for t, q in enumerate(samples["angles"]):
        if t % 40 == 0:
            i = t // 40
            exposure = int(samples["exposure_ms"][i])
            points, ends = frame(samples["near_rgb"][i], int(samples["direction"]))
            if exposure < 120:
                measured[exposure] = ends
            clock.receive(exposure, t, points, ends)
        clock.before_update(t)
        action = clock.update(t, q)
        assert (action is None) == (t < PROBE + WAIT)
        commands.append(U0 if action is None else action.copy())
        active = clock.window.active
        if t < 120:
            assert active.agent.d is None and not active.agent.blocks
        if 80 <= t < 111:
            assert list(active.frames) == [-20]
        if t == 111:
            np.testing.assert_equal(active.frames[20], measured[60])
        if t == 120:
            assert list(active.frames) == [-20, 20, 60]
            for j in (20, 60, 100):
                np.testing.assert_equal(active.frames[j - WAIT], measured[j])
            for j in range(40, 121, 8):
                np.testing.assert_array_equal(
                    active.angles[j - WAIT], samples["angles"][j]
                )
    forecast = active.horizon.report()
    update = active.info()
    output = {
        "commands": np.asarray(commands),
        "response": [lag, advance],
        "state": [active.start, active.estimate],
        "forecast": [forecast[key] for key in (*FORECAST, "approved")],
        "calibration": [update[k] for k in ("advance_ms", "relief_mrad", "relief_ms")],
    }
    return output, clock.info()


def fixed_window(src, q, event):
    """Check the whole physical wait. These withheld fields never enter the controller."""
    t = event["t"]
    duration = event["probe_ms"]
    end = t + duration
    indices = np.r_[12, ARMS[event["side"]]]
    target = src["demand"][t:end, indices]
    observed = q[t : end + 1, indices]
    shift = float(np.max(np.abs(target - target[0])) * 1000)
    # A changed requested wrist angle invalidates this particular intervention.
    assert shift == 0
    result = {
        "arm_target_mrad": shift,
        "arm_actual_mrad": float(np.max(np.abs(observed - observed[0])) * 1000),
        "wait_shift_mm": None,
        "wait_axis_deg": None,
    }
    if duration == 120:
        xyz = q[[t + 80, t + 120], NQ : NQ + 3]
        axes = axis(q[[t + 80, t + 120], NQ + 3 : NQ + 7])
        result["wait_shift_mm"] = float(1000 * np.linalg.norm(xyz[0] - xyz[1]))
        result["wait_axis_deg"] = float(
            np.degrees(np.arccos(np.clip(axes[0] @ axes[1], -1, 1)))
        )
    return result


def inspect(folder, row, mode, actor, sense):
    event = next((e for e in row["events"] if e["state"] == "spin"), None)
    out = compact(mode, row)
    out["comparison_cut_ms"] = out.pop("first_action_ms")
    out["initial_com_mm"] = out.pop("com_80ms_mm")
    out["revised_com_mm"] = out.pop("com_800ms_mm")
    with np.load(folder / desk_late.capture(row["case"]), allow_pickle=False) as src:
        q, u = src["q"], src["u"]
        assert desk_relief.onset(row, q, u) == row["onset_audit"]
        assert (
            desk_landing.score(row, q, u, src["hits"], src["depth"])
            == row["landing_audit"]
        )
        if not event:
            return out
        _start, begin, sensors, expected = extract(row, src)
        probe = event["probe_ms"]
        if mode == "hold":
            check_window(event)
            result, clock = infer_hold(sensors, actor, sense)
            visible = clock["selected_valid"]
        else:
            result, measured, clock = infer(sensors, actor, sense, mode)
            visible = (
                clock["visible_at_80"]
                if clock
                else [bool(np.isfinite(p).all()) for _v, p in measured]
            )
        assert event.get("probe_timing") == clock
        assert result.keys() == expected.keys()
        maximum = 0.0
        for k, a in result.items():
            maximum = max(maximum, float(np.max(np.abs(np.subtract(a, expected[k])))))
            np.testing.assert_allclose(a, expected[k], rtol=0, atol=1e-10)
        assert np.array_equal(
            expected["commands"][:probe], np.broadcast_to(U0, (probe, 22))
        )
        assert out["comparison_cut_ms"] == begin + 80
        actual = begin + probe
        drops = row["landing_audit"]["drops_ms"]
        holds = row["landing_audit"]["verified_holds_ms"]
        out.update(
            **fixed_window(src, q, event),
            # Exposure and delivery differ. Only an offline audit sees all three images.
            first_three_sha256=hashlib.sha256(
                sensors["near_rgb"][:3].tobytes()
            ).hexdigest(),
            opening_angles_sha256=desk_landing.digest(sensors["opening_angles"]),
            probe_angles_sha256=desk_landing.digest(sensors["angles"][:81]),
            probe_frames=sum(visible),
            selected_valid="".join(str(int(x)) for x in visible),
            initial_ms=probe,
            revised_ms=probe + 720,
            first_action_ms=actual,
            receipt3_ms=80 if mode == "ontime" else 111,
            wait_ms=probe - 80,
            sensor_max_error=maximum,
            request_packets=len(expected["commands"]),
            near_images=len(sensors["near_rgb"]),
            direction=event["direction"],
            initial_local_mm=event["before"][1],
            revised_local_mm=event["after"][1],
            drop_before_cut=int(any(d <= begin + 80 for d in drops)),
            drop_after_cut=int(any(d > begin + 80 for d in drops)),
            regained_after_cut=int(
                any(begin + 80 < d < h for d in drops for h in holds)
            ),
        )
        return out


def stats(rows, table):
    result = {"counts": counts(rows), "first_decisions": first_decisions(rows)}
    active = [r for r in table if r["turn_pass"]]

    def values(name):
        return [r[name] for r in active if r.get(name) is not None]

    result.update(
        requests=sum(values("request_packets")),
        same_sensors=sum(values("same_sensors")),
        images=sum(values("near_images")),
        sensor_max_error=max(values("sensor_max_error"), default=None),
        arm_target_max_mrad=max(values("arm_target_mrad"), default=None),
        arm_actual_max_mrad=max(values("arm_actual_mrad"), default=None),
        drop_after_cut=sum(values("drop_after_cut")),
        regained_after_cut=sum(values("regained_after_cut")),
        accepted_after_violation=sum(
            r["sensor_stop"] and not r["full_safe"] for r in table
        ),
        selected_counts=[sum(r["probe_frames"] == i for r in active) for i in range(4)],
        failures=[r["id"] for r in table if not r["success"]],
        unconfirmed=[r["id"] for r in table if not r["confirmed"]],
    )
    for name in ("wait_shift_mm", "wait_axis_deg"):
        a = values(name)
        if a:
            result[name] = {"median": float(np.median(a)), "max": max(a)}
    for step in ("initial", "revised"):
        key = step + "_com_mm"
        flags = [(r[key] or 0) * r["sign"] > 0 for r in table]
        result[step] = {
            "correct": sum(flags),
            "correct_by_sign": [sum(flags[::2]), sum(flags[1::2])],
            "abstained": sum(r[key] == 0 for r in active),
            "both_correct": sum(
                a and b for a, b in zip(flags[::2], flags[1::2], strict=True)
            ),
        }
    return result


def sources(root, split, mode):
    if split == "diagnostic" and mode != "hold":
        return [
            (shard + "/" + mode, *desk_late.specs(root, shard, mode))
            for shard in ("even", "odd")
        ]
    return [(split + "/" + mode, *spec(root, split, mode))]


def summarize(root, split, actor, sense):
    seed, n, sha, _ = SPLITS[split]
    doc = {
        "split": split,
        "seed": seed,
        "cases_sha256": sha,
        "hold_sha256": FROZEN,
        "sources": {},
        "arms": {},
    }
    folder = root / "hold" / split
    rows = {}
    entries = []
    onset = {}
    captured = {}
    for mode in MODES:
        work = {}
        for key, cfg, opt in sources(root, split, mode):
            batch = desk_late.records(opt.out, cfg)
            data = {r["id"]: r for r in batch}
            meta = checked_audit(opt.out, data)
            assert meta["raw_archives_checked"] == len(batch)
            if split == "diagnostic" and mode != "hold":
                assert meta == read(root / "late/late_probe.json")["sources"][key]
            doc["sources"][key] = meta
            work.update({r["id"]: (opt.out, r) for r in batch})
        assert sorted(work) == list(range(2 * n))
        current = []
        records = []
        for i, (path, row) in sorted(work.items()):
            x = inspect(path, row, mode, actor, sense)
            if mode == "ontime":
                onset[i] = row["onset_audit"]
                captured[i] = x
            if x["turn_pass"]:
                x["same_sensors"] = int(
                    all(
                        captured[i].get(k) == x[k]
                        for k in (
                            "first_three_sha256",
                            "opening_angles_sha256",
                            "probe_angles_sha256",
                        )
                    )
                )
            x["prefix_match"] = int(row["onset_audit"] == onset[i])
            current.append(x)
            records.append(row)
            print(
                split,
                mode,
                i,
                x["prefix_match"],
                x["success"],
                x["confirmed"],
                flush=True,
            )
        rows[mode] = records
        doc["arms"][mode] = stats(records, current)
        doc["arms"][mode]["matching_prefixes"] = sum(r["prefix_match"] for r in current)
        entries.extend(current)
    doc["contrast"] = {
        a + "_minus_" + b: comparison(rows[a], rows[b])
        for a, b in (("hold", "late"), ("late", "ontime"), ("hold", "ontime"))
    }
    if split == "independent":
        docs = []
        for path in (
            root / "evidence/episodes.csv",
            root / "evidence/pickup.csv",
            root / "late/late_probe.csv",
        ):
            if path.exists():
                with path.open() as f:
                    docs.extend(csv.DictReader(f))

        def keys(records):
            return {
                tuple(float(r[k]) for k in ("x_mm", "y_mm", "yaw_rad")) for r in records
            }

        history, now = keys(docs), keys(entries)
        doc["novelty"] = {
            "previous": len(history),
            "unique": len(now),
            "overlap": len(history & now),
        }
    fields = list(dict.fromkeys(k for row in entries for k in row))
    stem = "hold_" + split
    table = folder / (stem + ".csv")
    write_table(table, [{k: r.get(k) for k in fields} for r in entries])
    doc["table_sha256"] = checksum(table)
    dump(folder / (stem + ".json"), doc)
    print(
        split,
        "verified",
        len(entries),
        "rows",
        doc["contrast"]["hold_minus_late"]["success"],
    )


def report(root, split):
    actor, sense = (
        dict(np.load(f, allow_pickle=False)) for f in (desk_late.ACTOR, desk_late.SENSE)
    )
    for key in SPLITS if split == "all" else (split,):
        summarize(Path(root), key, actor, sense)
