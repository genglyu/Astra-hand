"""Build portable ledger files and check paired trajectories across bench campaigns."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

from glove_hold191 import OUT, signature
from glove_model import write_json
from hand import ROOT

REPORT = ROOT / "reports/elastic/bench"
COMMON = [
    "key",
    "unit",
    "shape",
    "grams",
    "method",
    "pct",
    "solver",
    "fade_ms",
    "held",
    "pose",
    "stable",
    "stable_from_cut",
    "pre_cut_deg",
    "pre_cut_mm",
    "lift_deg",
    "lift_mm",
    "first_over_ms",
    "grip_10s_deg",
    "grip_30s_deg",
    "release_ms",
    "floor_or_stage_ms",
    "support_after_lift_N",
    "supported_N",
    "legal_motion",
    "depth_mm",
    "speed_ratio",
    "hold_command_violations",
    "hand_bench_N",
    "hold_force_N",
    "static_cost_Nm2",
    "peak_hold_Nm",
    "saturated_ms",
    "hold_positive_J",
    "drift_mm",
    "rotation_deg",
    "retained",
    "aligned",
    "opened",
    "clear_ms",
    "firmware_violations",
    "close_sha256",
    "hold_state_sha256",
    "hold_tau_sha256",
]
MORE = {
    "hold": [
        "active_work_J",
        "close_Nm2s",
        "hold_Nm2s",
        "reopen_Nm2s",
        "cycle_Nm2s",
        "released",
        "reopen_max_abs_deg",
        "reopen_max_pp_deg",
    ],
    "bias": [
        "zero_drive_peak",
        "preload_Nm",
        "early_deg",
        "early_mm",
        "at_100ms_deg",
        "at_1s_deg",
        "off_to_end_deg",
        "late_deg",
        "late_mm",
        "stable_after_1s",
        "normal_1s_N",
        "normal_late_N",
        "peak_normal_N",
        "open_work_J",
        "open_sat_ms",
        "close_sat_ms",
        "hold_peak_speed_ratio",
        "open_peak_speed_ratio",
        "open_peak_Nm",
        "open_tail_Nm2",
    ],
    "reference": [
        "length",
        "prior_deg",
        "prior_mm",
        "from_start_deg",
        "from_start_mm",
        "end_deg",
        "end_mm",
        "tight",
        "from_start",
        "bench_after_lift_N",
        "floor_after_lift_N",
        "reopen_positive_work_J",
        "reopen_motor_peak_Nm",
        "reopen_torque_cost_Nm2",
        "reopen_all_max_abs_deg",
        "reopen_tail_pp_deg",
    ],
}
PARAMS = [
    "seed",
    "mu",
    "wrist",
    "offset",
    "roll",
    "loss",
    "encoder_ms",
    "transmit_ms",
    "kp",
    "kd",
    "noise_deg",
    "bias_deg",
    "quantum_deg",
]


def save(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load(folder):
    batch = folder.name
    plan = json.loads((folder / "protocol.json").read_text())
    keys = plan.get("cases", plan.get("tests"))
    assert (
        len(set(keys))
        == len(keys)
        == {"hold": 468, "bias": 648, "reference": 972}[batch]
    )
    rows = {}
    for key in keys:
        x = json.loads((folder / "trials" / (key + ".json")).read_text())
        c = x["test"]
        assert x["key"] == key and (x["grams"] - c["mass"] * 1000) ** 2 < 1e-12
        x.setdefault("method", "spring_cut")
        x.setdefault("pct", x.get("preload", 0 if c["system"] == "stock" else 100))
        x.update(solver=c["solver"], fade_ms=c["fade_ms"])
        assert x["external"] == 0.0 and x["actuator_replay_error_Nm"] < 1e-10
        assert (
            len(x["static_axis_Nm2"]) == 22
            and abs(sum(x["static_axis_Nm2"]) - x["static_cost_Nm2"]) < 1e-12
        )
        if c["mode"] != "powered":
            assert x["peak_hold_Nm"] == x["static_cost_Nm2"] == x["saturated_ms"] == 0
        assert x["held"] == (
            x["release_ms"] is not None
            and x["support_after_lift_N"] <= 0.01
            and x["supported_N"] > 1
            and x["lift_mm"] < 35
        )
        assert x["pose"] == (x["held"] and x["lift_mm"] <= 10 and x["lift_deg"] <= 10)
        valid = x["legal_motion"] and x.get("hand_bench_N", 0) <= 0.01
        x["stable"] = valid and x["pose"]
        x["stable_from_cut"] = valid and x["held"] and x["aligned"]
        assert x["stable"] == x.get("success", x.get("full"))
        if batch == "bias":
            assert x["dark"] == x["stable_from_cut"] and x["zero_drive_peak"] == 0
        if batch == "reference":
            assert x["cut_aligned"] == x["stable_from_cut"] and (
                not x["tight"] or x["stable"]
            )
        rows[key] = x
    assert set(rows) == {f.stem for f in (folder / "trials").glob("*.json")}
    return rows


def audit(rows, path):
    files = {r["key"]: r for r in json.loads((path / "playback.json").read_text())}
    assert set(files) == {k for k, x in rows.items() if x["unit"] == 0}
    for key, data in files.items():
        x = rows[key]
        assert (
            data["state"] == x["hold_state_sha256"]
            and data["tau"] == x["hold_tau_sha256"]
        )
        assert (
            data["tape"]
            == x["archive_sha256"]
            == signature(path / "trials" / (key + ".npz"))
        )
        assert data["verified_steps"] > 32700 and data["samples"] == 28500
        if x["stable"]:
            assert abs(data["balance_error_N"]) < 0.01
            assert data["vertical_by_region_N"]["external"] == 0
    return files


def paired(all_rows):
    for batch, rows in all_rows.items():
        for key, x in rows.items():
            if batch == "bias":
                if x["pct"] != 100 or x["solver"] != "native" or x["fade_ms"] != 0:
                    continue
                old = all_rows["hold"][key.split("_p")[0] + "_spring_cut"]
            else:
                mode = x["method"]
                if x["shape"] in ("short", "near", "far"):
                    continue
                if mode != "high_cut":
                    group = "stock_cut" if mode.startswith("stock") else "spring_cut"
                    y = rows[key.removesuffix(mode) + group]
                    assert x["close_sha256"] == y["close_sha256"]
                    if batch == "reference":
                        assert x["predrive_sha256"] == y["predrive_sha256"]
                if batch != "reference" or not key.startswith("qbz191_3000_"):
                    continue
                if mode == "high_cut":
                    old = all_rows["bias"][key.removesuffix(mode) + "p250_r000_native"]
                else:
                    old = all_rows["hold"][key]
            for field in (
                "close_sha256",
                "hold_state_sha256",
                "hold_tau_sha256",
                "lift_mm",
                "lift_deg",
                "held",
                "stable",
            ):
                assert x[field] == old[field], (key, field)


def record(x, batch):
    item = {k: x[k] for k in COMMON + MORE[batch] if k != "hand_bench_N"}
    item["hand_bench_N"] = x.get("hand_bench_N")
    item.update({k: x["test"][k] for k in PARAMS})
    item.update({f"joint_{j:02}_Nm2": z for j, z in enumerate(x["static_axis_Nm2"])})
    return item


def summary(batch, rows):
    groups = defaultdict(list)
    for x in rows.values():
        groups[
            (x["shape"], x["grams"], x["method"], x["pct"], x["solver"], x["fade_ms"])
        ].append(x)
    result = []
    for (shape, g, mode, pct, solver, fade), items in sorted(groups.items()):
        assert sorted(i["unit"] for i in items) == list(range(18))
        a = {
            "batch": batch,
            "shape": shape,
            "grams": g,
            "method": mode,
            "pct": pct,
            "solver": solver,
            "fade_ms": fade,
            "n": len(items),
        }
        for k in (
            "held",
            "stable",
            "stable_from_cut",
            "legal_motion",
            "opened",
            "tight",
            "from_start",
        ):
            a[k] = sum(int(x[k]) for x in items) if k in items[0] else None
        for k in (
            "pre_cut_deg",
            "lift_deg",
            "lift_mm",
            "rotation_deg",
            "drift_mm",
            "early_deg",
            "late_deg",
            "hold_force_N",
            "normal_late_N",
            "saturated_ms",
            "open_work_J",
        ):
            a[k + "_median"] = median(x[k] for x in items) if k in items[0] else None
        a["floor_or_stage_count"] = sum(x["floor_or_stage_ms"] > 0 for x in items)
        a["over_10_before_cut"] = sum(
            x["pre_cut_deg"] > 10 or x["pre_cut_mm"] > 10 for x in items
        )
        a["success_cost_Nm2"] = (
            median(x["static_cost_Nm2"] for x in items if x["stable"])
            if a["stable"]
            else None
        )
        result.append(a)
    return result


def effects(batch, rows):
    groups = defaultdict(dict)
    for x in rows.values():
        if x["method"] in ("stock", "matched", "transfer"):
            groups[x["shape"], x["grams"]][x["method"], x["unit"]] = x
    result = []
    for (shape, g), by in sorted(groups.items()):
        for mode in ("matched", "transfer"):
            if (mode, 0) not in by:
                continue
            for score in ("held", "stable"):
                ps = [
                    (by["stock", i], by[mode, i])
                    for i in range(18)
                    if by["stock", i][score] and by[mode, i][score]
                ]
                x = {
                    "batch": batch,
                    "shape": shape,
                    "grams": g,
                    "method": mode,
                    "require": score,
                    "pairs": len(ps),
                }
                for k, fn in (
                    ("stock_Nm2", lambda a, b: a["static_cost_Nm2"]),
                    ("spring_Nm2", lambda a, b: b["static_cost_Nm2"]),
                    (
                        "paired_pct",
                        lambda a, b: (
                            100 * (b["static_cost_Nm2"] / a["static_cost_Nm2"] - 1)
                        ),
                    ),
                    ("paired_deg", lambda a, b: b["lift_deg"] - a["lift_deg"]),
                ):
                    x[k] = median(fn(a, b) for a, b in ps) if ps else None
                result.append(x)
    return result


def main(o):
    o.dest.mkdir(parents=True, exist_ok=True)
    batches = ("hold", "bias", "reference") if not o.first else ("hold", "bias")
    all_rows = {k: load(o.src / k) for k in batches}
    paired(all_rows)
    summaries, comparisons = [], []
    for batch, rows in all_rows.items():
        captures = audit(rows, o.src / batch)
        save(o.dest / (batch + ".csv"), [record(x, batch) for x in rows.values()])
        write_json(o.dest / (batch + "_support.json"), captures)
        summaries.extend(summary(batch, rows))
        if batch != "bias":
            comparisons.extend(effects(batch, rows))
        print(batch, len(rows), len(captures), sum(x["stable"] for x in rows.values()))
    empty = json.loads((o.src / "empty.json").read_text())["rows"]
    assert len({(x["unit"], x["pct"]) for x in empty}) == 108 == len(empty)
    save(o.dest / "empty.csv", empty)
    save(o.dest / "summary.csv", summaries)
    save(o.dest / "paired.csv", comparisons)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, default=OUT)
    parser.add_argument("--dest", type=Path, default=REPORT)
    parser.add_argument("--first", action="store_true")
    main(parser.parse_args())
