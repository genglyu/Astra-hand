"""Recompute per-axis selections and unit-level comparisons without the simulator."""

from collections import Counter

import numpy as np
from glove_results import compare, describe, load, save, summarize

AXES = (0, 1, 2, 4, 9, 10, 11, 12, 13, 14, 15, 16, 18, 19, 20, 21)
KINDS = ("linear", "curve", "memory")
METHODS = ("nominal", *KINDS, "chosen")
SEED = 75271030
LABELS = ("straight", "curved", "weak", "rated", "strong", "friction")


def select(rows):
    independent = {}
    for v in rows:
        arm = independent.setdefault((v["unit"], v["axis"]), {})
        if v["model"] in arm:
            raise ValueError("Repeated calibration")
        arm[v["model"]] = v
    picked = []
    for i in range(18):
        for j in AXES:
            opts = independent[i, j]
            best = min(x["select_rms_mNm"] for x in opts.values())
            name = next(k for k in KINDS if opts[k]["select_rms_mNm"] <= best + 0.10)
            if [v["model"] for v in opts.values() if v["chosen"]] != [name]:
                raise ValueError("Incorrect joint selection")
            picked.append(opts[name])
    groups = {}
    for category in LABELS:
        tmp = [v for v in picked if v["plant"] == category]
        if Counter(v["axis"] for v in tmp) != Counter({j: 3 for j in AXES}):
            raise ValueError("Incomplete assignment")
        groups[category] = {
            "n": len(tmp),
            "counts": {kind: sum(v["model"] == kind for v in tmp) for kind in KINDS},
            "error_mNm": {
                k: describe(
                    [
                        v["rms_mNm"]
                        for v in rows
                        if v["plant"] == category
                        and (v["chosen"] if k == "chosen" else v["model"] == k)
                    ]
                )
                for k in (*KINDS, "chosen")
            },
        }
    return {
        "types": groups,
        "selected": summarize(picked, ("rms_mNm", "half_band_mNm", "truth_half_mNm")),
        "outside_range": sum(v["outside_range"] for v in picked),
        "n_test": sum(v["test_samples"] for v in picked),
    }


def mixed(src, dst, fields, flags):
    raw = src / "mixed"
    scans = load(raw / "measurements.json", 864)
    results = load(raw / "metrics.json", 1080)
    tests = select(scans)
    save(dst, "selection", scans)
    save(dst, "selected_control", results)
    arms = {}
    unit_data = []
    central = {}
    for k in METHODS:
        rows = [v for v in results if v["method"] == k]
        arms[k] = {
            **summarize(rows, fields),
            **{f: sum(v[f] for v in rows) for f in flags},
            "failures": [v["index"] for v in rows if not v["pass"]],
        }
        central[k] = {}
        for unit in range(18):
            group = [v for v in rows if v["unit"] == unit]
            if {v["index"] for v in group} != set(range(unit, 216, 18)):
                raise ValueError("Wrong repeated actions")
            medians = {col: float(np.median([v[col] for v in group])) for col in fields}
            unit_data.append(
                {
                    "unit": unit,
                    "method": k,
                    "n": len(group),
                    "passed": sum(v["pass"] for v in group),
                    **medians,
                }
            )
            central[k][unit] = medians
    save(dst, "selected_units", unit_data)
    effects = {
        k: compare(central[k], central["chosen"], "movement_rms_deg", reduction=True)
        for k in METHODS[:-1]
    }
    return {"calibration": tests, "arms": arms, "effects": effects}


LOAD_MODES = ("stock", "nominal", "memory", "chosen", "sudden", "fade")
LOAD_MEASURES = (
    "static_cost_Nm2",
    "cycle_Nm2s",
    "active_work_J",
    "hold_force_N",
    "opening_rms_deg",
    "late_motion_rms_deg",
    "entry_error_deg",
    "reopen_max_abs_deg",
    "reopen_max_pp_deg",
    "peak_amp_deg",
    "last_over_0_10_ms",
    "travel_excess_deg",
    "rotation_deg",
    "drift_mm",
    "release_inter_peak_N",
    "reopen_Nm2s",
    "peak_effort_ratio",
    "clear_ms",
)
LOAD_EFFECTS = (
    "static_cost_Nm2",
    "cycle_Nm2s",
    "active_work_J",
    "hold_force_N",
    "opening_rms_deg",
    "late_motion_rms_deg",
    "reopen_max_abs_deg",
    "reopen_max_pp_deg",
    "peak_amp_deg",
)


def mixed_load(src, dst):
    records = load(src / "mixed_load/metrics.json", 432)
    rows = []
    for key, v in records.items():
        c = v["test"]
        if (
            key != f"{v['index']:03}_{v['mode']}"
            or c["duration"] != 30
            or c["solver"] != "native"
            or c["shape"] != "cylinder"
            or not c["control"] == "capped"
            or c["ratios"] is not None
            or c["spring"] != 1.0
            or c["scatter"] != 0
            or c["viscous"] != 0
        ):
            raise ValueError(f"Unexpected conditions {key}")
        scalar = {
            k: value for k, value in v.items() if not isinstance(value, (dict, list))
        }
        kept = {
            k: c[k]
            for k in (
                "seed",
                "mass",
                "radius",
                "mu",
                "offset",
                "roll",
                "wrist",
                "kp",
                "kd",
                "loss",
                "encoder_ms",
                "transmit_ms",
                "noise_deg",
                "bias_deg",
                "quantum_deg",
                "jitter_ms",
                "rate",
                "system",
                "springs",
                "fade_ms",
                "end_stops",
                "stop_settle",
            )
        }
        rows.append(
            {
                **kept,
                **scalar,
                "motor_peak_all_dark_Nm": v.get("motor_peak_all_dark_Nm"),
            }
        )
    # The clearance diagnostics and power-off flags have different columns.
    columns = list(dict.fromkeys(k for v in rows for k in v))
    save(dst, "mixed_load", [{k: v.get(k) for k in columns} for v in rows])
    budget = {}
    for mode in LOAD_MODES:
        group = [v for v in rows if v["mode"] == mode]
        budget[mode] = {
            **summarize(group, LOAD_MEASURES),
            **{
                k: sum(v[k] for v in group)
                for k in ("aligned", "retained", "opened", "released")
            },
            "failed_pose": [v["index"] for v in group if not v["aligned"]],
            "violations": sum(v["firmware_violations"] for v in group),
            "over_stop": sum(v["travel_excess_deg"] > 1e-6 for v in group),
            "with_saturation": sum(bool(v["saturated"]) for v in group),
        }
    by_unit = []
    comparisons = {}
    for other in ("stock", "nominal", "memory"):
        values = {other: {}, "chosen": {}}
        for unit in range(18):
            selected = [
                i
                for i in range(unit, 72, 18)
                if all(records[f"{i:03}_{name}"]["aligned"] for name in values)
            ]
            if not selected:
                continue
            for k, bucket in values.items():
                arm = [records[f"{i:03}_{k}"] for i in selected]
                metrics = {
                    key: float(np.median([v[key] for v in arm])) for key in LOAD_EFFECTS
                }
                by_unit.append(
                    {
                        "unit": unit,
                        "against": other,
                        "mode": k,
                        "count": len(arm),
                        **metrics,
                    }
                )
                bucket[unit] = metrics
        comparisons[other] = {
            k: compare(values[other], values["chosen"], k, reduction=True)
            for k in LOAD_EFFECTS
        }
    save(dst, "mixed_load_units", by_unit)
    review = load(src / "mixed_load/incident.json", 6)
    notes = []
    for v in review.values():
        solver = v["test"]["solver"]
        if solver == "native":
            first = records[f"062_{v['mode']}"]
            if any(v[k] != x for k, x in first.items()):
                raise ValueError("Incident failed reproduction")
        for point in v["points"]:
            notes.append(
                {
                    "index": v["index"],
                    "mode": v["mode"],
                    "solver": solver,
                    **point,
                    **{
                        k: v[k]
                        for k in (
                            "first_orientation_ms",
                            "rotation_deg",
                            "angle_ms",
                            "hold_Nm2s",
                            "aligned",
                            "retained",
                            "unit_sha256",
                            "controller_sha256",
                            "initial_sha256",
                            "noise_sha256",
                            "posture_sha256",
                        )
                    },
                }
            )
    save(dst, "mixed_load_review", notes)
    return {"arms": budget, "reduction_pct": comparisons}


RESTORE_FIELDS = (
    "before_restore_N",
    "dark_peak_N",
    "onset_dark_ms",
    "restore_peak_N",
    "stroke_peak_N",
    "clear_peak_N",
    "last_gt_ms",
    "duration_gt_ms",
    "release_inter_Ns",
    "clear_ms",
    "normal_release_N",
    "reopen_Nm2s",
    "cycle_Nm2s",
    "active_work_J",
    "opening_rms_deg",
    "entry_error_deg",
    "reopen_max_abs_deg",
    "reopen_max_pp_deg",
    "peak_amp_deg",
    "peak_effort_ratio",
    "peak_speed_ratio",
    "travel_excess_deg",
)

RESTORE_GROUPS = {
    "reviewed": (72, 41682035),
    "fresh": (36, 19854735),
    "validation": (72, 32640971),
    "final": (72, 70195613),
}
RESTORE_REF = {
    "advance": "advance",
    "planned": "advance",
    "buffer": "advance",
    "guard": "buffer",
    "rebound": "guard",
}


def compared_to(group, rule):
    return "advance" if group == "final" and rule == "guard" else RESTORE_REF[rule]


def restore(src, dst):
    """Compare matched releases. Duplicate runs must give identical outcomes."""
    raw = src / "mixed_load"
    details = {(r["index"], r["mode"]): r for r in load(raw / "restore.json", 144)}
    records = {}
    changes = [f"change_{j:02}_deg" for j in range(22)]
    for path, count, base, variant in (
        ("paired", 432, "advance", "planned"),
        ("edge", 432, "advance", "buffer"),
        ("validation", 288, "advance", "buffer"),
        ("guard", 720, "buffer", "guard"),
        ("replicate", 288, "advance", "guard"),
        ("rebound", 1008, "guard", "rebound"),
    ):
        cases = load(raw / path / "metrics.json", count)
        for a, b in zip(cases[::2], cases[1::2], strict=True):
            if (a["rule"], b["rule"]) != (base, variant):
                raise ValueError(f"Unexpected rules in {path}")
            if any(
                a[k] != b[k]
                for k in (
                    *changes,
                    "group",
                    "index",
                    "mode",
                    "unit",
                    "seed",
                    "posture_sha256",
                    "drive_sha256",
                )
            ):
                raise ValueError(f"Unpaired restoration {path}")
            for v in (a, b):
                key = (v["group"], v["index"], v["mode"], v["rule"])
                if (
                    v["rule"] == "advance"
                    and v["group"] == "reviewed"
                    and any(
                        v[k] != x for k, x in details[v["index"], v["mode"]].items()
                    )
                ):
                    raise ValueError(f"Mismatch against original recovery {key}")
                if key in records:
                    # change_j always refers to the two arms in the source
                    # experiment. It may differ between repeat runs.
                    if v is not a or any(
                        v[k] != x for k, x in records[key].items() if k not in changes
                    ):
                        raise ValueError(f"Inconsistent recovery replay {key}")
                else:
                    if base != "advance" and v is a:
                        raise ValueError("Missing reference comparison")
                    records[key] = {
                        **v,
                        **({k: 0.0 for k in changes} if v is a else {}),
                    }
    rows = [
        {"compared_to": compared_to(v["group"], v["rule"]), **v}
        for _, v in sorted(records.items())
    ]
    if len(rows) != 2088:
        raise ValueError("Wrong number of distinct releases")
    save(dst, "restore_pairs", rows)
    summary = []
    result = {}
    for group, (size, _) in RESTORE_GROUPS.items():
        result[group] = {}
        for method in RESTORE_REF:
            if (method == "planned" and group in ("validation", "final")) or (
                method == "buffer" and group == "final"
            ):
                continue
            batch = [r for r in rows if r["group"] == group and r["rule"] == method]
            if len(batch) != size * 2:
                raise ValueError("Incomplete recovery arm")
            result[group][method] = {
                **summarize(batch, RESTORE_FIELDS),
                **{
                    k: sum(v[k] for v in batch)
                    for k in ("opened", "retained", "aligned", "released")
                },
                **{
                    k + "_gt": sum(v[k] > 0.1 for v in batch)
                    for k in (
                        "before_restore_N",
                        "restore_peak_N",
                        "stroke_peak_N",
                        "clear_peak_N",
                        "reopen_max_abs_deg",
                    )
                },
                "saturations": sum(bool(r["saturated"]) for r in batch),
                "violations": sum(r["firmware_violations"] for r in batch),
                "past_limit": [
                    [r["index"], r["mode"]]
                    for r in batch
                    if r["travel_excess_deg"] > 1e-6
                ],
                "affected_axes": {
                    str(j): sum(r[k] > 1e-10 for r in batch)
                    for j, k in enumerate(changes)
                    if any(v[k] > 1e-10 for v in batch)
                },
            }
            stat = result[group][method]
            summary.append(
                {
                    "group": group,
                    "rule": method,
                    "n": len(batch),
                    "held": stat["retained"],
                    "aligned": stat["aligned"],
                    "released": stat["released"],
                    "opened": stat["opened"],
                    "pre_contact": stat["before_restore_N_gt"],
                    "restore_contact": stat["restore_peak_N_gt"],
                    "stroke_contact": stat["stroke_peak_N_gt"],
                    "after_load_contact": stat["clear_peak_N_gt"],
                    "past_limit": len(stat["past_limit"]),
                    "saturated": stat["saturations"],
                    "violations": stat["violations"],
                    "above_terminal_limit": stat["reopen_max_abs_deg_gt"],
                    **{
                        f"max_{k}": stat[k]["max"]
                        for k in (
                            "restore_peak_N",
                            "stroke_peak_N",
                            "travel_excess_deg",
                            "reopen_max_abs_deg",
                            "reopen_max_pp_deg",
                            "peak_speed_ratio",
                            "peak_effort_ratio",
                        )
                    },
                    **{
                        f"median_{k}": stat[k]["median"]
                        for k in (
                            "last_gt_ms",
                            "release_inter_Ns",
                            "opening_rms_deg",
                            "clear_ms",
                            "reopen_Nm2s",
                        )
                    },
                }
            )
    save(dst, "restore_summary", summary)
    return result
