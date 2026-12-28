"""Publish per-trial measurements and paired intervals for the Wave spiral study.

No renderer, robot assets or simulator are required to inspect these tables.
Each row is a whole virtual hand, or an explicitly labeled probe of one axis.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SOURCE = REPO / "outputs/glove/clamped/preload"
TARGET = REPO / "reports/elastic"
RMS = "movement_rms_deg"
TRACK = (
    RMS,
    "overshoot_deg",
    "worst_tail_abs_deg",
    "worst_tail_pp_deg",
    "peak_amp_deg",
    "movement_peak_deg",
    "depth_mm",
    "max_effort_ratio",
    "max_velocity_ratio",
    "motor_pp_Nm",
)
FLAGS = ("pass", "quiet", "precise", "valid")
PULSE = (
    "axis",
    "digit",
    "sign",
    "amplitude_deg",
    "raw_amplitude_deg",
    "adjacent_raw_deg",
    "adjacent_paired_deg",
    "same_finger_paired_deg",
    "other_feed_change_Nm",
)
CYCLE = (
    "opened",
    "firmware_violations",
    "speed_ratio",
    "saturated",
    "motor_peak_all_dark_Nm",
    "stroke_rms_22_deg",
    "stroke_peak_22_deg",
    "reopen_pp_all_deg",
    "reopen_all_max_abs_deg",
    "depth_self_mm",
    "retained",
    "aligned",
    "drift_mm",
    "rotation_deg",
    "compresses_palm",
)
HOLD = (
    "retained",
    "aligned",
    "drift_mm",
    "rotation_deg",
    "static_cost_Nm2",
    "torque_cost_Nm2",
    "last_pp_deg",
    "peak_motor_ratio",
    "min_normal_N",
    "firmware_violations_full",
    "support_peak_N",
    "terminal_motor_ratio",
    "max_active_compression_mm",
    "depth_prop_mm",
)
LOADED = (
    "sign",
    "commanded_deg",
    "actual_deg",
    "raw_actual_deg",
    "peak_other_deg",
    "raw_peak_other_deg",
    "settled_other_deg",
    "final_600ms_pp_deg",
    "idle_600ms_pp_deg",
    "other_600ms_pp_deg",
    "peak_other_torque_Nm",
    "delta_object_mm",
    "peak_motor_ratio",
    "command_violations",
    "bench_contact",
    "both_retained",
)
FINGERS = (0,) * 5 + (1,) * 4 + (2,) * 4 + (3,) * 4 + (4,) * 5


def load(path, count=None):
    rows = json.loads(path.read_text())
    if count is not None and len(rows) != count:
        raise ValueError(f"{path} contains {len(rows)} rows, expected {count}")
    return rows


def save(dst, table, rows):
    with (dst / f"{table}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def pick(record, keys):
    return {k: record[k] for k in keys}


def describe(values):
    u = np.percentile(values, [0, 50, 95, 100]).tolist()
    return dict(zip(("min", "median", "p95", "max"), u, strict=True))


def paired(x, y, *, reduction=False):
    """Row-matched median effect with a hand-level percentile bootstrap."""
    a, b = np.asarray(x), np.asarray(y)
    if a.shape != b.shape or a.ndim != 1 or not (np.isfinite(a + b)).all():
        raise ValueError("Mismatched paired measurements")
    if reduction and not np.all(a > 0):
        raise ValueError("Need a positive baseline")
    z = 100 * (1 - b / a) if reduction else b - a
    rng = np.random.default_rng(692724205)
    reps = np.concatenate(
        [np.median(rng.choice(z, (250, len(z))), axis=1) for _ in range(40)]
    )
    return {
        "pairs": len(z),
        **describe(z),
        "median_ci95": np.percentile(reps, [2.5, 97.5]).tolist(),
        "lower_in_second": int((b < a).sum()),
    }


def compare(a, b, key, *, reduction=False):
    if a.keys() != b.keys():
        raise ValueError("Mismatched trials")
    ids = sorted(a)
    return paired(
        [a[k][key] for k in ids], [b[k][key] for k in ids], reduction=reduction
    )


def summarize(rows, keys):
    return {"n": len(rows), **{k: describe([r[k] for r in rows]) for k in keys}}


def tracking(src, dst):
    batches = {
        "verify": ["verify_linear", "verify_elastic", "verify_memory", "capped_memory"],
        "repeat": ["repeat_linear", "repeat_elastic", "repeat_memory"],
        "probe": ["probe_cap", "probe_balanced"],
    }
    rows = []
    comparisons = {}
    trials = {}
    for group, runs in batches.items():
        baseline = None
        table = {}
        for run in runs:
            folder = src / run / "challenge"
            raw = load(folder / "metrics.json", 512)
            spec = {k: x["case"] for k, x in raw.items()}
            if baseline is None:
                baseline = spec
            if baseline != spec:
                raise ValueError(f"Different plant conditions in {run}")
            if any(
                v["damper"] != 1 or not v["spiral"]["scatter"] for v in raw.values()
            ):
                raise ValueError(f"Unexpected plant in {run}")
            scores = load(folder / "summary.json")["drive"]["rows"]
            if scores.keys() != raw.keys():
                raise ValueError(f"Missing results in {run}")
            table[run] = scores
            trials[run] = {
                **summarize(list(scores.values()), TRACK),
                **{k: sum(v[k] for v in scores.values()) for k in FLAGS},
                "failures": [k for k, v in scores.items() if not v["pass"]],
            }
            for case, s in scores.items():
                physical = pick(
                    raw[case]["case"],
                    (
                        "seed",
                        "encoder_ms",
                        "transmit_ms",
                        "duration",
                        "scale",
                        "friction",
                        "damping",
                        "wrist",
                    ),
                )
                rows.append(
                    dict(run=run, case=case, **physical, **pick(s, FLAGS + TRACK))
                )
        pairs = (
            [(runs[0], runs[1])]
            if group == "probe"
            else [(runs[0], runs[2]), (runs[1], runs[2])]
        )
        if group == "verify":
            pairs.append((runs[2], runs[3]))
        for a, b in pairs:
            comparisons[f"{a}_to_{b}"] = {
                "rms_difference_deg": compare(table[a], table[b], RMS),
                "rms_reduction_percent": compare(
                    table[a], table[b], RMS, reduction=True
                ),
            }
    save(dst, "tracking", rows)
    return trials, comparisons


def exercises(src, dst):
    result, pulses = {}, []
    for run in ("verify_memory", "repeat_memory", "probe_balanced", "probe_cap"):
        group = {}
        phases = (
            {"edge": 96}
            if run == "probe_cap"
            else {"edge": 96, "isolate": 352, "dwell": 2}
        )
        for phase, expected in phases.items():
            summary = load(src / run / phase / "summary.json")
            modes = ("drive", "local", "position") if phase == "edge" else ("drive",)
            group[phase] = {}
            for mode in modes:
                item = summary[mode]
                if item["n"] != expected:
                    raise ValueError(f"Incomplete {run} {phase}")
                group[phase][mode] = {
                    **pick(item, ("n",) + FLAGS),
                    "failures": [k for k, v in item["rows"].items() if not v["pass"]],
                    **{k: item[k]["worst"] for k in TRACK},
                }
            if phase == "isolate":
                measurements = load(src / run / phase / "metrics.json", expected)
                group[phase]["pulse"] = summary["pulse"]
                for name, x in measurements.items():
                    p = x["isolation"]
                    if p["digit"] != FINGERS[p["axis"]] or x["depth_mm"] > 0:
                        raise ValueError(f"Invalid free-air test {name}")
                    pulses.append(
                        dict(
                            run=run, case=name, seed=x["case"]["seed"], **pick(p, PULSE)
                        )
                    )
        result[run] = group
    save(dst, "isolation", pulses)
    return result


def cycles(src, dst):
    sizes = {
        "loops": 352,
        "direct": 69,
        "damped": 133,
        "recover": 133,
        "safer": 133,
        "confirmed": 256,
        "firmcheck": 256,
        "integrated": 256,
    }
    groups, rows, paired_specs = {}, [], {}
    for run, size in sizes.items():
        trials = load(src / run / "metrics.json", size)
        for name, v in trials.items():
            kind, _, policy = name.split("_")
            if kind == "demo":
                continue
            spec = v["test"]
            if run in ("confirmed", "integrated"):
                physics = {k: x for k, x in spec.items() if k != "control"}
                if paired_specs.setdefault(name, physics) != physics:
                    raise ValueError(f"Mismatched cycle {name}")
            if (
                v["motor_peak_all_dark_Nm"]
                or v["external"]
                or v["actuator_replay_error_Nm"] > 1e-10
            ):
                raise ValueError(f"Power cut or motor reconstruction invalid at {name}")
            row = dict(
                run=run,
                case=name,
                seed=spec["seed"],
                group=kind,
                controller=spec.get("control", "guarded"),
                policy=policy,
                cut_ms=spec["interruption"],
                fade_ms=spec["fade_ms"],
                **{k: v.get(k) for k in CYCLE},
                **{
                    f"{t}_{k}": v.get(t, {}).get(k, 0.0)
                    for t in ("closing", "dark", "enable", "stroke")
                    for k in ("peak_N", "velocity_ratio", "inter_mm")
                },
            )
            rows.append(row)
            groups.setdefault((run, kind, policy), []).append(row)
    save(dst, "cycle", rows)
    output = {}
    for (run, kind, policy), tests in groups.items():
        keys = [
            "reopen_all_max_abs_deg",
            "reopen_pp_all_deg",
            "stroke_rms_22_deg",
            "stroke_peak_22_deg",
            "dark_velocity_ratio",
            "dark_peak_N",
            "depth_self_mm",
        ]
        if kind == "cylinder":
            keys.extend(("drift_mm", "rotation_deg"))
        output[f"{run}/{kind}/{policy}"] = {
            **summarize(tests, keys),
            **{
                k: sum(bool(v[k]) for v in tests)
                for k in (
                    "opened",
                    "firmware_violations",
                    "saturated",
                    "retained",
                    "aligned",
                    "compresses_palm",
                )
                if tests[0][k] is not None
            },
            **{
                f"{k}_over_0.1N": sum(v[k + "_peak_N"] > 0.1 for v in tests)
                for k in ("closing", "dark", "enable", "stroke")
            },
            "dark_motor_peak_Nm": max(v["motor_peak_all_dark_Nm"] for v in tests),
        }
    return output


def hold(src, dst):
    out, rows, common = {}, [], {}
    for run, n, methods in [
        ("grip", 32, ("stock", "cancel", "transfer", "off")),
        ("traction", 32, ("stock", "transfer", "off")),
        ("nominal", 1, ("stock", "cancel", "transfer", "off")),
        ("integrated", 32, ("stock", "cancel", "transfer", "off")),
        ("matched", 32, ("stock", "cancel", "transfer", "off")),
    ]:
        data = load(src / run / "support/metrics.json", n * len(methods))
        group = {method: {} for method in methods}
        for case, v in data.items():
            i, policy = case.split("_")
            trial = v["test"]
            if (
                policy != v["policy"]
                or v["external"]
                or v["actuator_replay_error_Nm"] > 1e-10
            ):
                raise ValueError(f"Invalid trial {run} {case}")
            exceptions = {"system", "mode", "fade_ms", "control", "solver"}
            schedule = "timed" if policy == "off" or run == "matched" else "nominal"
            if run != "matched":
                exceptions.update(("jitter_ms", "rate", "release"))
            elif v.get("schedule") != "timed":
                raise ValueError(f"Missing random timing {run} {case}")
            physics = {k: x for k, x in trial.items() if k not in exceptions}
            if common.setdefault((run == "matched", n, i), physics) != physics:
                raise ValueError(f"Different physical setting for {run} {case}")
            group[policy][i] = v
            rows.append(
                dict(
                    run=run,
                    case=case,
                    schedule=schedule,
                    policy=policy,
                    controller=trial.get("control", "guarded"),
                    **pick(
                        trial, ("seed", "duration", "mass", "mu", "radius", "solver")
                    ),
                    **pick(v, HOLD),
                )
            )
        metrics = {}
        for name, batch in group.items():
            if len(batch) != n:
                raise ValueError(run)
            records = list(batch.values())
            metrics[name] = {
                **summarize(records, HOLD[2:]),
                **{k: sum(x[k] for x in records) for k in ("retained", "aligned")},
                "all_aligned": all(x["aligned"] for x in records),
            }
        if n > 1:
            for key in ("static_cost_Nm2", "torque_cost_Nm2"):
                metrics[f"reduction_percent_{key}"] = compare(
                    group["stock"], group["transfer"], key, reduction=True
                )
        out[run] = metrics
    save(dst, "hold", rows)
    return out


def loaded(src, dst):
    rows, summary, matched = [], {}, {}
    for run, n in (
        ("load_baseline", 64),
        ("load_anchor", 64),
        ("all_axes", 176),
        ("seated", 176),
        ("tangent", 176),
    ):
        group = load(src / run / "coupling/metrics.json", n)
        for key, v in group.items():
            trial = v["trial"]
            j = v.get("axis", 9)
            if run in ("seated", "tangent"):
                value = (trial, v["target_before_N"], v["sign"], v["idle_600ms_pp_deg"])
                if matched.setdefault(("after", key), value) != value:
                    raise ValueError(f"Unpaired contact state {key}")
            if n == 64 and matched.setdefault(key, trial) != trial:
                raise ValueError(f"Unpaired loaded controls {key}")
            helper = np.asarray(v["command_delta_deg"])
            helper[j] = 0.0
            other = np.array(FINGERS) != FINGERS[j]
            if np.any(abs(helper[other]) > 1e-10) or np.linalg.norm(helper) > (
                1.0000001 if run == "tangent" else 1e-10
            ):
                raise ValueError(f"Unexpected helper movement {run}/{key}")
            rows.append(
                dict(
                    run=run,
                    case=key,
                    seed=trial["seed"],
                    axis=j,
                    digit=FINGERS[j],
                    policy=v["policy"],
                    controller=trial.get("control", "guarded"),
                    helper_deg=float(np.linalg.norm(helper)),
                    **pick(v, LOADED),
                    **{
                        k: v.get(k)
                        for k in (
                            "target_before_N",
                            "target_min_N",
                            "target_mean_N",
                            "min_digits_touching",
                        )
                    },
                    **{
                        f"mean_digit_{i}_N": force
                        for i, force in enumerate(
                            v.get("normal_by_digit_N", [None] * 5)
                        )
                    },
                    **{
                        f"response_{i:02}_deg": z
                        for i, z in enumerate(v["max_change_by_joint_deg"])
                    },
                )
            )
        summary[run] = {
            **summarize(list(group.values()), LOADED[1:-3]),
            **{k: sum(bool(v[k]) for v in group.values()) for k in LOADED[-3:]},
            "full_command": sum(
                abs(v["commanded_deg"] - 1.0) < 1e-6 for v in group.values()
            ),
            "response_between_0.8_and_1.2_deg": sum(
                0.8 <= v["actual_deg"] <= 1.2 for v in group.values()
            ),
        }
        if n == 176:
            if {k for k in group} != {
                f"{i:03}_{j:02}" for i in range(8) for j in range(22)
            }:
                raise ValueError(f"Incomplete pulse grid {run}")
            for state in (True, False):
                active = [
                    v for v in group.values() if (v["target_before_N"] > 0.1) == state
                ]
                summary[run]["contact" if state else "idle"] = {
                    **summarize(
                        active,
                        (
                            "actual_deg",
                            "peak_other_deg",
                            "raw_peak_other_deg",
                            "delta_object_mm",
                        ),
                    ),
                    "response_between_0.8_and_1.2_deg": sum(
                        0.8 <= v["actual_deg"] <= 1.2 for v in active
                    ),
                    "counts_by_digit": [
                        sum(v["digit"] == j for v in active) for j in range(5)
                    ],
                    "retained": sum(v["both_retained"] for v in active),
                }
    save(dst, "coupling", rows)
    return summary


def modes(src, dst):
    records = load(src / "modes/summary.json")
    rows = [
        {"controller": name, **x}
        for name, info in records.items()
        for x in info["sweep"]
    ]
    save(dst, "modes", rows)
    return {
        k: {"trial": v["score"], **pick(v, ("index_model", "worst"))}
        for k, v in records.items()
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=SOURCE)
    p.add_argument("--out", type=Path, default=TARGET)
    opt = p.parse_args()
    dst = opt.out
    src = opt.source / "torsion"
    dst.mkdir(parents=True, exist_ok=True)
    trials, comparisons = tracking(src, dst)
    report = {
        "tracking": trials,
        "comparisons": comparisons,
        "exercises": exercises(src, dst),
        "cycles": cycles(opt.source / "cycles", dst),
        "hold": hold(src, dst),
        "coupling": loaded(src, dst),
        "stability": modes(src, dst),
        "communication": load(src / "portable/bus/summary.json"),
        "communication_balanced": load(src / "portable/bus_balanced/summary.json"),
        "runtime": load(src / "portable/runtime.json"),
    }
    path = dst / "summary.json"
    path.write_text(
        json.dumps(report, indent=2, allow_nan=False, sort_keys=True) + "\n"
    )
    print(path)


if __name__ == "__main__":
    main()
