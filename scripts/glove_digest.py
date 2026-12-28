"""Publish per-trial measurements and paired intervals for the Wave spiral study.

No renderer, robot assets or simulator are required to inspect these tables.
Each row is a whole virtual hand, or an explicitly labeled probe of one axis.
"""

import argparse
import csv
import hashlib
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
                    dict(
                        run=run,
                        case=case,
                        **physical,
                        **pick(s, FLAGS + TRACK + ("firmware_violations",)),
                    )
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
        ("bracing", 32, ("reserve", "brace")),
        ("validation", 64, ("stock", "transfer", "brace", "off")),
        ("validation_tangent", 32, ("stock", "transfer", "brace", "off")),
        ("extended", 1, ("stock", "transfer", "brace", "off")),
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
            paired_timing = run in (
                "bracing",
                "matched",
                "validation",
                "validation_tangent",
                "extended",
            )
            schedule = "timed" if policy == "off" or paired_timing else "nominal"
            if not paired_timing:
                exceptions.update(("jitter_ms", "rate", "release"))
            elif v.get("schedule") != "timed":
                raise ValueError(f"Missing random timing {run} {case}")
            physics = {k: x for k, x in trial.items() if k not in exceptions}
            # The solver sensitivity run is the prefix of the same 64-hand block.
            pair = (
                ("validation", i)
                if run.startswith("validation")
                else (paired_timing, n, i)
            )
            if common.setdefault(pair, physics) != physics:
                raise ValueError(f"Different physical setting for {run} {case}")
            if policy == "off" and (v["terminal_motor_ratio"] or v["static_cost_Nm2"]):
                raise ValueError("Dark phase contains active motor effort")
            motors = np.asarray(v["motor_rms_Nm"])
            if motors.shape != (22,) or np.any(motors < 0.0):
                raise ValueError("Invalid per-axis RMS torque")
            np.testing.assert_allclose(
                motors @ motors, v["static_cost_Nm2"], atol=1e-12
            )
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
                    **{f"rms_{j:02}_Nm": x for j, x in enumerate(motors)},
                    **{
                        f"last_{k}_N": v.get("normal_by_digit_N", {}).get(k)
                        for k in ("palm", "thumb", "index", "middle", "ring", "pinky")
                    },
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
        if n > 1 and "stock" in group:
            for key in ("static_cost_Nm2", "torque_cost_Nm2"):
                metrics[f"reduction_percent_{key}"] = compare(
                    group["stock"], group["transfer"], key, reduction=True
                )
                if "brace" in group:
                    metrics[f"brace_reduction_percent_{key}"] = compare(
                        group["stock"], group["brace"], key, reduction=True
                    )
        out[run] = metrics
    save(dst, "hold", rows)
    return out


THUMB_FIELDS = (
    "thumb_static_Nm2",
    "largest_rms_Nm",
    "close_Nm2s",
    "hold_Nm2s",
    "reopen_Nm2s",
    "cycle_Nm2s",
    "thumb_cycle_Nm2s",
    "active_work_J",
    "duration_s",
    "peak_speed_ratio",
    "peak_effort_ratio",
    "joint_stop_Nm",
    "excess_angle_deg",
    "reopen_max_abs_deg",
    "reopen_max_pp_deg",
)


def ablation(src, dst, run="thumb", hands=12):
    """Compare single-digit assistance under a complete pick/hold/release schedule."""
    pilot = run == "thumb"
    long = run == "duty_long"
    arms = 4 if long else 10
    records = load(src / run / "support/metrics.json", hands * arms)
    extensions = () if pilot else ("travel_excess_deg",)
    # Compare repeated subsets to the same load and timing without pooling
    # durations, solvers, or development and validation trials.
    native = {} if pilot else load(src / "duty/support/metrics.json", 320)
    previous = {
        **load(src / "matched/support/metrics.json", 128),
        **load(src / "bracing/support/metrics.json", 64),
    }
    rows, groups = [], {}
    for key, v in records.items():
        case, level = key.split("_")
        trial = v["test"]
        scale = trial["thumb"]
        p = v["policy"]
        if pilot:
            control = previous[f"{case}_{p}"]
            if control["test"] != {k: z for k, z in trial.items() if k != "thumb"}:
                raise ValueError(f"Changed condition in {key}")
        else:
            if (
                trial["seed"] != 8717308 + 101 * int(case)
                or trial["control"] != "balanced"
            ):
                raise ValueError("Unrecognized generalization trial")
            common = native[case + "_stock"]["test"]
            allowed = {"system", "mode", "fade_ms", "thumb", "solver", "duration"}
            if any(z != common[k] for k, z in trial.items() if k not in allowed):
                raise ValueError("Changed input in full-cycle study")
            if trial["solver"] != ("tangent" if run == "duty_tangent" else "native"):
                raise ValueError("Wrong contact solver")
        if level != ("stock" if p == "stock" else f"{p}{round(100 * scale):03}"):
            raise ValueError(f"Wrong spring strength label in {key}")
        if (
            pilot
            and scale == 1.0
            and any(v[k] != z for k, z in control.items() if k != "test")
        ):
            raise ValueError(f"Nonreproducible reference arm {key}")
        np.testing.assert_allclose(
            sum(v[k] for k in ("close_Nm2s", "hold_Nm2s", "reopen_Nm2s")),
            v["cycle_Nm2s"],
            atol=1e-10,
        )
        if v["external"] or v["actuator_replay_error_Nm"] > 1e-10:
            raise ValueError(f"Motor reconstruction failed in {key}")
        duration = 90 if long else 30
        if (
            trial["duration"] != duration
            or abs(v["duration_s"] - duration - (6.72 if p == "off" else 6.32)) > 1e-10
        ):
            raise ValueError(f"Unexpected cycle duration {key}")
        rows.append(
            dict(
                case=key,
                seed=trial["seed"],
                policy=p,
                scale=scale,
                **pick(trial, ("mass", "mu", "radius", "solver", "duration")),
                **pick(
                    v,
                    HOLD
                    + THUMB_FIELDS
                    + extensions
                    + ("max_joint", "released", "final_normal_N"),
                ),
                **{f"rms_{j:02}_Nm": x for j, x in enumerate(v["motor_rms_Nm"])},
            )
        )
        groups.setdefault(level, {})[case] = v
    if len(groups) != arms or any(len(g) != hands for g in groups.values()):
        raise ValueError("Incomplete thumb ablation")
    save(dst, run, rows)
    output = {}
    for name, block in groups.items():
        data = list(block.values())
        output[name] = {
            **summarize(
                data, HOLD[2:] + THUMB_FIELDS + extensions + ("final_normal_N",)
            ),
            **(
                {}
                if pilot
                else {"past_stop": sum(v["travel_excess_deg"] > 1e-6 for v in data)}
            ),
            **{k: sum(v[k] for v in data) for k in ("retained", "aligned", "released")},
            **{
                f"reduction_percent_{k}": compare(
                    groups["stock"], block, k, reduction=True
                )
                for k in (
                    "static_cost_Nm2",
                    "thumb_static_Nm2",
                    "cycle_Nm2s",
                    "thumb_cycle_Nm2s",
                    "largest_rms_Nm",
                )
            },
        }
    return output


RESERVE = (
    "static_cost_Nm2",
    "hold_force_N",
    "final_normal_N",
    "min_normal_N",
    "support_peak_N",
    "drift_mm",
    "rotation_deg",
    "hold_pp_deg",
    "release_inter_Ns",
    "firmware_violations",
    "saturated",
    "travel_excess_deg",
    "feed_clips",
    "clear_ms",
) + THUMB_FIELDS
RESERVE_COSTS = ("static_cost_Nm2", "cycle_Nm2s", "largest_rms_Nm", "final_normal_N")


def reserve(src, dst):
    """Preserve failures and condition effort comparisons on both poses passing."""
    raw = load(src / "reserve/reserve/metrics.json", 480)
    groups, rows = {}, []
    for key, r in raw.items():
        case, arm = key.split("_")
        t = r["test"]
        kind, p = r["plant"], r["percent"]
        bare = kind == "stock"
        plant = "damped" if kind == "active" else kind
        shared = raw[case + "_stock000"]
        if (
            t["seed"] != 60095417 + 101 * int(case)
            or t["springs"] != (kind == "passive")
            or t["system"] != ("stock" if bare else "spiral")
            or t["duration"] != 30
            or t["thumb"] != 0.5
            or t["control"] != "capped"
            or any(
                t[k] != shared["test"][k] for k in t if k not in ("springs", "system")
            )
            or arm != f"{kind}{p:03}"
            or any(r[k] != shared[k] for k in ("initial_sha256", "reference_sha256"))
            or r["close_sha256"] != raw[f"{case}_{plant}000"]["close_sha256"]
            or r["external"]
            or r["actuator_replay_error_Nm"] > 1e-10
        ):
            raise ValueError(f"Wrong matched hold setup for {key}")
        effort = np.array(r["active_peak_Nm"])
        if (
            np.any(effort > 0.0) != (kind == "active")
            or effort[[3, 5, 6, 7, 8, 17]].any()
        ):
            raise ValueError(f"Unexpected emulation term for {key}")
        groups.setdefault(arm, {})[case] = r
        rows.append(
            {
                "case": case,
                "arm": arm,
                "policy": kind,
                "percent": p,
                **pick(t, ("seed", "mass", "mu", "radius", "wrist", "solver")),
                **pick(
                    r,
                    (
                        "initial_sha256",
                        "reference_sha256",
                        "close_sha256",
                        "retained",
                        "aligned",
                        "opened",
                        "released",
                        "travel_axis",
                        "max_joint",
                    )
                    + RESERVE,
                ),
                **{
                    f"rms_{j:02}_Nm": value for j, value in enumerate(r["motor_rms_Nm"])
                },
                **{f"emulation_{j:02}_Nm": value for j, value in enumerate(effort)},
            }
        )
    save(dst, "reserve", rows)
    summaries, comparisons = {}, {}
    for arm, block in groups.items():
        if len(block) != 48:
            raise ValueError("Incomplete matched hold study")
        batch = list(block.values())
        aligned = [v for v in batch if v["aligned"]]
        summaries[arm] = {
            "n": len(batch),
            **{
                k: sum(v[k] for v in batch)
                for k in ("aligned", "retained", "released", "opened")
            },
            **{
                k + "_events": sum(v[k] > 1e-6 for v in batch)
                for k in (
                    "travel_excess_deg",
                    "firmware_violations",
                    "feed_clips",
                    "saturated",
                )
            },
            "pose_ok": summarize(aligned, RESERVE) if aligned else None,
        }
    # The last two comparisons change retention and are explicitly exploratory.
    tests = (
        [("active000", "passive000")]
        + [
            (f"{base}{p:03}", f"passive{p:03}")
            for p in (0, 50, 100)
            for base in ("stock", "damped")
        ]
        + [("stock050", "passive000"), ("stock100", "passive000")]
    )
    for a, b in tests:
        ids = sorted(
            k for k in groups[a] if groups[a][k]["aligned"] and groups[b][k]["aligned"]
        )
        common = [{k: groups[arm][k] for k in ids} for arm in (a, b)]
        comparisons[a + "_to_" + b] = {
            "cases": ids,
            **(
                {k: compare(*common, k, reduction=True) for k in RESERVE_COSTS}
                if ids
                else {}
            ),
        }
    return {"arms": summaries, "comparisons": comparisons}


RELEASE = (
    "pre_excess_deg",
    "release_excess_deg",
    "release_stop_Nm",
    "jump_Nm",
    "peak_step_Nm",
    "inter_peak_N",
    "inter_after_400ms_N",
    "inter_impulse_Ns",
    "release_speed_ratio",
    "clear_ms",
    "firmware_violations",
    "saturated",
    "reopen_max_abs_deg",
    "reopen_max_pp_deg",
    "reopen_Nm2s",
    "cycle_Nm2s",
    "rotation_deg",
    "drift_mm",
    "depth_after_release_mm",
)


def releases(src, dst):
    """Check the pre-release state and the unchanged digit references in each pair."""
    summary, rows, signal = {}, [], []
    for run, n, seed, setups, methods in (
        (
            "release",
            32,
            16571093,
            (("transfer", 50),),
            ("step", "early", "ramp", "advance", "short"),
        ),
        (
            "release_sides",
            12,
            16571093,
            (("transfer", 0), ("transfer", 100)),
            ("step", "advance", "short"),
        ),
        (
            "release_pairs",
            32,
            99035027,
            (("transfer", 50), ("brace", 50)),
            ("quick", "short"),
        ),
    ):
        where = src / run / "release"
        trials = load(where / "metrics.json", n * len(setups) * len(methods))
        for policy, scale in setups:
            for method in methods:
                tag = f"{policy}{scale:03}_{method}"
                block = {i: trials[f"{i:03}_{tag}"] for i in range(n)}
                for i, result in block.items():
                    ref = trials[f"{i:03}_{policy}{scale:03}_{methods[0]}"]
                    trial = result["test"]
                    if (
                        ref["start_sha256"] != result["start_sha256"]
                        or trial != ref["test"]
                        or trial["duration"] != 30
                        or result["policy"] != policy
                        or trial["seed"] != seed + 101 * i
                        or trial["thumb"] != scale / 100
                        or result["method"] != method
                        or result["external"]
                        or result["actuator_replay_error_Nm"] > 1e-10
                    ):
                        raise ValueError(
                            f"Input changed before unloading {tag} case {i}"
                        )
                    early = np.flatnonzero(result["advance_deg"])
                    active = {FINGERS[j] for j in early}
                    match = {"early": "step", "advance": "ramp", "short": "quick"}.get(
                        method
                    )
                    if match in methods:
                        pair = trials[f"{i:03}_{policy}{scale:03}_{match}"]
                        for digit, (a, b) in enumerate(
                            zip(
                                pair["angle_command_sha256"],
                                result["angle_command_sha256"],
                                strict=True,
                            )
                        ):
                            if digit not in active and a != b:
                                raise ValueError(
                                    "Other digit's command affected by local advance"
                                )
                    rows.append(
                        dict(
                            run=run,
                            case=i,
                            method=method,
                            policy=policy,
                            thumb_percent=scale,
                            seed=trial["seed"],
                            **pick(
                                result,
                                RELEASE
                                + (
                                    "release_axis",
                                    "start_sha256",
                                    "retained",
                                    "aligned",
                                    "opened",
                                    "released",
                                ),
                            ),
                            **{
                                f"command_{j}": h
                                for j, h in enumerate(result["angle_command_sha256"])
                            },
                            **{
                                f"advance_{j:02}_deg": q
                                for j, q in enumerate(result["advance_deg"])
                            },
                        )
                    )
                vals = list(block.values())
                summary.setdefault(run, {})[tag] = {
                    **summarize(vals, RELEASE),
                    **{
                        k: sum(bool(v[k]) for v in vals)
                        for k in ("aligned", "retained", "released", "opened")
                    },
                    **{
                        k + "_events": sum(v[k] > 1e-6 for v in vals)
                        for k in (
                            "pre_excess_deg",
                            "release_excess_deg",
                            "firmware_violations",
                            "saturated",
                        )
                    },
                    "inter_after_400ms_over_0.1N": sum(
                        v["inter_after_400ms_N"] > 0.1 for v in vals
                    ),
                }
                if run == "release":
                    with np.load(where / f"000_{tag}.npz", allow_pickle=False) as t:
                        for j in range(0, len(t["q"]), 2):
                            signal.append(
                                {
                                    "method": method,
                                    "ms": j - 200,
                                    "pinky_CMC_deg": np.rad2deg(t["q"][j, 17]),
                                    "pinky_command_deg": np.rad2deg(t["u"][j, 17]),
                                    "joint_stop_Nm": t["stops"][j, 17],
                                    "inter_N": t["inter"][j],
                                    "grip_N": t["normal"][j],
                                }
                            )
    save(dst, "unload", rows)
    save(dst, "unload_trace", signal)
    return summary


def loaded(src, dst):
    rows, summary, matched = [], {}, {}
    for run, n in (
        ("load_baseline", 64),
        ("load_anchor", 64),
        ("all_axes", 176),
        ("seated", 176),
        ("tangent", 176),
        ("pad", 176),
        ("pad_local", 176),
        ("unseen_seated", 528),
        ("unseen_pad", 528),
        ("unseen_learned", 528),
    ):
        group = load(src / run / "coupling/metrics.json", n)
        for key, v in group.items():
            trial = v["trial"]
            j = v.get("axis", 9)
            if n == 528 or run in ("seated", "tangent", "pad", "pad_local"):
                value = (trial, v["target_before_N"], v["sign"], v["idle_600ms_pp_deg"])
                comparison = (n, run == "pad_local", key)
                if matched.setdefault(comparison, value) != value:
                    raise ValueError(f"Unpaired contact state {key}")
            if n == 64 and matched.setdefault(key, trial) != trial:
                raise ValueError(f"Unpaired loaded controls {key}")
            helper = np.asarray(v["command_delta_deg"])
            helper[j] = 0.0
            other = np.array(FINGERS) != FINGERS[j]
            if np.any(abs(helper[other]) > 1e-10) or np.linalg.norm(helper) > (
                1.0000001
                if run == "tangent"
                else 2.500001
                if v["policy"] in ("pad", "pad_local", "learned")
                else 1e-10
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
        if n == 528:
            for i in range(12):
                for j in range(22):
                    a, b = [group[f"{2 * i + offset:03}_{j:02}"] for offset in (0, 1)]
                    if (
                        a["trial"] != b["trial"]
                        or a["trial"]["seed"] != 74136905 + 101 * i
                        or a["sign"] != -b["sign"]
                        or a["target_before_N"] != b["target_before_N"]
                    ):
                        raise ValueError("Direction pair changed initial conditions")
        if n in (176, 528):
            if {k for k in group} != {
                f"{i:03}_{j:02}" for i in range(n // 22) for j in range(22)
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
                            "final_600ms_pp_deg",
                            "peak_motor_ratio",
                        ),
                    ),
                    "response_between_0.8_and_1.2_deg": sum(
                        0.8 <= v["actual_deg"] <= 1.2 for v in active
                    ),
                    "counts_by_digit": [
                        sum(v["digit"] == j for v in active) for j in range(5)
                    ],
                    "retained": sum(v["both_retained"] for v in active),
                    "full_command": sum(
                        abs(v["commanded_deg"] - 1.0) < 1e-6 for v in active
                    ),
                    "violations": sum(bool(v["command_violations"]) for v in active),
                    "helper_deg": describe(
                        [
                            np.linalg.norm(np.delete(v["command_delta_deg"], v["axis"]))
                            for v in active
                        ]
                    ),
                }
    save(dst, "coupling", rows)
    return summary


def bench(src, dst):
    scans = load(src / "bench/residuals.json", 6 * 16 * 3)
    trials = load(src / "bench/tracking.json", 6 * 32 * 4)
    save(dst, "bench", scans)
    save(dst, "calibrated", trials)
    result = {}
    seeds = set()
    for k in ("linear", "curve", "memory", "nominal"):
        sample = [x for x in trials if x["model"] == k]
        keys = {(x["unit"], x["seed"]) for x in sample}
        if len(keys) != 192 or (seeds and keys != seeds):
            raise ValueError("Unmatched calibration experiments")
        seeds = keys
        result[k] = {
            **summarize(sample, (RMS, "worst_tail_pp_deg", "overshoot_deg")),
            "accepted": sum(x["pass"] for x in sample),
            "per_hand_rms_median_deg": [
                float(np.median([r[RMS] for r in sample if r["unit"] == j]))
                for j in range(6)
            ],
        }
        residuals = [v for v in scans if v["model"] == k]
        if residuals:
            if len({(v["axis"], v["unit"]) for v in residuals}) != 96:
                raise ValueError("Missing bench sweeps")
            result[k]["held_out"] = summarize(residuals, ("rms_mNm", "max_abs_mNm"))
            for key in (
                "outside_range",
                "fit_samples",
                "test_samples",
                "excluded_fit",
                "excluded_test",
            ):
                result[k][key] = sum(x[key] for x in residuals)
    return result


def replays(src, dst):
    """Check that each portable replay actually embeds its own fitted table."""
    rows = []
    for unit in range(6):
        key = f"unit_{unit:02}"
        folder = src / "replay" / key
        fit = src / "bench" / key / "memory.npz"
        package = folder / "calibration.npz"
        m = load(folder / "manifest.json")
        log = load(folder.with_suffix(".runtime.json"))
        descriptor = m["fit"]
        if (
            descriptor["sha256"] != hashlib.sha256(fit.read_bytes()).hexdigest()
            or descriptor["virtual_bench_seed"] != 20174401 + unit
            or descriptor["plant"] != "asymmetric_bench"
            or descriptor["sliders"] != 4
            or not log["numpy_only"]
            or package.stat().st_size != log["calibration_bytes"]
            or set(m["tests"]) != set(log["tests"])
        ):
            raise ValueError(f"Invalid calibration provenance for {key}")
        with (
            np.load(fit, allow_pickle=False) as law,
            np.load(package, allow_pickle=False) as data,
        ):
            for field, value in law.items():
                np.testing.assert_array_equal(data["law_" + field], value)
        for name, test in log["tests"].items():
            n = m["tests"][name]["n"]
            if (
                test["max_abs_rad"] > 1e-9
                or test["max_abs_Nm"] > 1e-9
                or test["samples"] != n * 3
            ):
                raise ValueError(f"Failed portable replay for {key} {name}")
            rows.append(
                {
                    "unit": unit,
                    "test": name,
                    "sha256": descriptor["sha256"],
                    "bytes": log["calibration_bytes"],
                    "ticks": n,
                    "repeats": 3,
                    **pick(test, ("samples", "max_abs_rad", "max_abs_Nm", "over_2ms")),
                    "max_us": test["us_p50_p95_p99_max"][-1],
                }
            )
    save(dst, "replays", rows)
    return {
        "units": 6,
        "total_samples": sum(row["samples"] for row in rows),
        "over_2ms": sum(row["over_2ms"] for row in rows),
        **summarize(rows, ("max_abs_rad", "max_abs_Nm", "max_us", "bytes")),
    }


def modes(src, dst):
    records = load(src / "modes/summary.json")
    rows = [
        {"controller": name, **x}
        for name, info in records.items()
        for x in info["sweep"]
    ]
    save(dst, "modes", rows)
    traces = []
    for name, info in records.items():
        with np.load(src / f"modes/{name}.npz", allow_pickle=False) as data:
            error = data["error_deg"]
            for phase in info["trial"]["windows"]:
                stop = phase["stop"]
                for i in range(stop - 600, stop):
                    traces.append(
                        {
                            "controller": name,
                            "movement": phase["name"],
                            "ms": i + 600 - stop,
                            "pip_error_deg": error[i],
                            "motor_Nm": data["torque"][i],
                        }
                    )
    save(dst, "oscillation", traces)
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
        "release": releases(src, dst),
        "reserve": reserve(src, dst),
        "thumb": ablation(src, dst),
        "duty": ablation(src, dst, "duty", 32),
        "duty_tangent": ablation(src, dst, "duty_tangent", 16),
        "duty_long": ablation(src, dst, "duty_long", 6),
        "stability": modes(src, dst),
        "bench": bench(src, dst),
        "replays": replays(src, dst),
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
