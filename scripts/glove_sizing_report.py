"""Reconstruct the matched hold, passive sizing and release evidence without a simulator."""

import hashlib
from pathlib import Path

import numpy as np
from glove_results import compare, load, pick, save, summarize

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
    return summarize_arms(groups, tests, 48)


def summarize_arms(groups, tests, n):
    summaries, comparisons = {}, {}
    for arm, block in groups.items():
        if len(block) != n:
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


FOLDER = Path(__file__).resolve().parents[1] / "models/glove"


def fit_data(src, dst):
    """Recover all 16 independent ratios from joint-local sufficient statistics."""
    profile = FOLDER / "reserve.json"
    frozen = load(profile)
    trial = load(src / "observed.json", 16)
    seeds = [v["seed"] for v in trial]
    ticks = sum(v["n"] for v in trial)
    if (
        seeds != frozen["seeds"]
        or seeds != [19164504 + 101 * i for i in range(16)]
        or ticks != frozen["ticks"]
        or any(v["n"] != 14250 for v in trial)
        or frozen["thumb"] != 0.5
        or frozen["regularization"] != 0.02**2
    ):
        raise ValueError("Unknown sizing training data")
    axes = frozen["joints"]
    stats = [np.sum([v[k] for v in trial], axis=0) / ticks for k in ("ms", "ss", "mm")]
    ms, ss, mm = stats
    ratio = np.clip((ms + 0.5 * 0.02**2) / (ss + 0.02**2), 0.25, 1)
    np.testing.assert_array_equal(ratio, frozen["ratio"])
    absolute = ratio * np.where(np.array(axes) < 5, 0.5, 1.0)
    save(
        dst,
        "element_fit",
        [
            {
                "axis": j,
                "mean_ms_Nm2": ms[i],
                "mean_ss_Nm2": ss[i],
                "mean_mm_Nm2": mm[i],
                "relative": ratio[i],
                "absolute": absolute[i],
            }
            for i, j in enumerate(axes)
        ],
    )
    meta = load(src / "controller/manifest.json")["sizing"]
    replay = load(src / "controller.runtime.json")
    if (
        meta["sha256"] != hashlib.sha256(profile.read_bytes()).hexdigest()
        or meta["absolute_scale"] != absolute.tolist()
        or meta["joints"] != axes
        or not replay["numpy_only"]
        or any(
            max(v["max_abs_Nm"], v["max_abs_rad"]) > 1e-9
            for v in replay["tests"].values()
        )
    ):
        raise ValueError("Unverified package for fitted spring hand")
    return frozen, replay


def weighted_load(batch, dst):
    """Allow arbitrary joint weights [1,g] on squared effort. Exact worst case."""
    rows = []
    for case, record in batch["stock"].items():
        fitted = batch["fitted"][case]
        if not (record["aligned"] and fitted["aligned"]):
            continue
        x = np.square(record["motor_rms_Nm"])
        y = np.square(fitted["motor_rms_Nm"])
        added = np.maximum(y - x, 0).sum()
        removed = np.maximum(x - y, 0).sum()
        rows.append(
            {
                "case": case,
                "seed": record["test"]["seed"],
                "stock_peak": record["max_joint"],
                "fitted_peak": fitted["max_joint"],
                "added_Nm2": added,
                "removed_Nm2": removed,
                "ratio_at_equal_cost": removed / added if added > 0 else None,
            }
        )
    save(dst, "joint_weights", rows)
    return {
        str(g): int(sum(v["removed_Nm2"] > g * v["added_Nm2"] for v in rows))
        for g in (1, 2, 3, 4, 5, 10)
    }


def sizing(src, dst):
    src = src / "fit"
    settings, replay = fit_data(src, dst)
    n = len(settings["ratio"])
    expected = {
        "stock": None,
        "standard": [1.0] * n,
        "half": [0.5] * n,
        "fitted": settings["ratio"],
    }
    results = {"replay": replay}
    rows = []
    main = load(src / "verify/metrics.json", 256)
    for phase, num in (("verify", 64), ("tangent", 16), ("long", 16), ("off", 16)):
        raw = main if phase == "verify" else load(src / phase / "metrics.json", num * 4)
        groups = {}
        off = phase == "off"
        for key, r in raw.items():
            case, arm = key.split("_")
            t = r["test"]
            template = main[case + "_stock"]["test"]
            common = raw[case + "_stock"]
            vary = {
                "system",
                "springs",
                "ratios",
                "solver",
                "mode",
                "fade_ms",
                "duration",
            }
            if (
                any(t[k] != template[k] for k in t if k not in vary)
                or t["seed"] != 80541261 + 101 * int(case)
                or t["seed"] in settings["seeds"]
                or t["springs"] != (arm != "stock")
                or t["ratios"] != expected[arm]
                or t["system"] != ("stock" if arm == "stock" else "spiral")
                or t["control"] != "capped"
                or t["thumb"] != settings["thumb"]
                or t["solver"] != ("tangent" if phase == "tangent" else "native")
                or t["mode"] != ("soft_cut" if off else "powered")
                or t["fade_ms"] != (520 if off else 0)
                or t["duration"] != (90 if phase == "long" else 30)
                or r["plant"] != arm
                or r["percent"] != (50 if arm == "stock" and not off else 0)
                or r["initial_sha256"] != common["initial_sha256"]
                or r["reference_sha256"] != common["reference_sha256"]
                or r["actuator_replay_error_Nm"] > 1e-10
                or r["external"]
                or (off and (r["motor_peak_all_dark_Nm"] or r["hold_Nm2s"]))
            ):
                raise ValueError(f"Mismatched sizing setup {phase}/{key}")
            rows.append(
                {
                    "phase": phase,
                    "case": case,
                    "arm": arm,
                    "policy": "off" if off else arm,
                    **pick(
                        t,
                        ("seed", "mass", "mu", "radius", "wrist", "solver", "duration"),
                    ),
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
                    "motor_peak_all_dark_Nm": r.get("motor_peak_all_dark_Nm"),
                    **{f"rms_{j:02}_Nm": m for j, m in enumerate(r["motor_rms_Nm"])},
                }
            )
            groups.setdefault(arm, {})[case] = r
        tests = (
            [] if off else [("stock", "fitted"), ("stock", "half"), ("half", "fitted")]
        )
        results[phase] = summarize_arms(groups, tests, num)
        if phase == "verify":
            results["weight_sensitivity"] = weighted_load(groups, dst)
    save(dst, "sizing", rows)
    return results


ENDPOINTS = ("retained", "aligned", "released", "opened")
CLEARANCE = (
    "before_excess_deg",
    "after_excess_deg",
    "torque_step_Nm",
    "speed_release_ratio",
    "inter_after_400ms_N",
)
BUFFER = (
    "min_gap_deg",
    "contact_ms",
    "buffer_peak_Nm",
    "motion_deg",
    "close_excess_deg",
    "hold_excess_deg",
    "release_excess_deg",
    "release_inter_peak_N",
)
DETAILS = ("seed", "mass", "radius", "mu", "wrist")
LINKS = ("initial_sha256", "reference_sha256", "close_sha256")


def endpoint_summary(rows, measures):
    """Use every trial for safety and motion summaries, even if the object slipped."""
    return {
        **summarize(rows, measures),
        **{k: sum(v[k] for v in rows) for k in ENDPOINTS},
        **{
            k + "_events": sum(v[k] > 1e-6 for v in rows)
            for k in measures
            if k.endswith("excess_deg") or k == "travel_excess_deg"
        },
    }


def clearance(src, dst):
    """A/B reference timing. Compare each of the five digit command streams separately."""
    result, rows = {}, []
    initial = load(src / "fit/verify/metrics.json")
    failures = {k for k, v in initial.items() if v["travel_excess_deg"] > 1e-6}
    for phase, n, seed0 in (
        ("counterexample", 12, 80541261),
        ("release", 128, 19276548),
    ):
        trials = load(src / "fit" / phase / "metrics.json", 2 * n)
        groups = {}
        dev = phase == "counterexample"
        expected = (
            failures
            if dev
            else {f"{i:03}_{a}" for i in range(64) for a in ("stock", "fitted")}
        )
        if {k.rsplit("_", 1)[0] for k in trials} != expected:
            raise ValueError("Changed release cohort")
        for key, v in trials.items():
            case, arm, rule = key.split("_")
            t = v["test"]
            base = trials[f"{case}_{arm}_fixed"]
            if (
                v["held_sha256"] != base["held_sha256"]
                or base["test"] != t
                or t["seed"] != seed0 + 101 * int(case)
                or v["plant"] != arm
                or rule not in ("fixed", "period")
                or v["fast"] != (rule == "period")
                or v["external"]
                or v["actuator_replay_error_Nm"] > 1e-10
                or len(v["angles_sha256"]) != 5
                or len(v["advances_deg"]) != 22
            ):
                raise ValueError(f"Mismatched clearance run {key}")
            if (
                dev
                and rule == "fixed"
                and any(v[k] != x for k, x in initial[f"{case}_{arm}"].items())
            ):
                raise ValueError(f"Did not reproduce {key}")
            group = rule if dev else arm + "_" + rule
            row = {
                "phase": phase,
                "group": group,
                "case": case,
                "arm": arm,
                "rule": rule,
                **pick(t, DETAILS),
                **pick(
                    v,
                    LINKS
                    + ENDPOINTS
                    + RESERVE
                    + CLEARANCE
                    + ("held_sha256", "travel_axis", "when_ms"),
                ),
                **{f"advance_{j:02}_deg": x for j, x in enumerate(v["advances_deg"])},
                **{f"command_{d}": x for d, x in enumerate(v["angles_sha256"])},
            }
            rows.append(row)
            groups.setdefault(group, []).append(row)
        result[phase] = {
            k: endpoint_summary(batch, RESERVE + CLEARANCE)
            for k, batch in groups.items()
        }
    save(dst, "clearance", rows)
    return result


def buffer_trace(src, dst):
    # This one development example showed the largest stop excursion before buffering.
    # Retain both extrema as well as the regular 10 ms samples.
    rows = []
    for pad in (0, 1):
        with np.load(
            src / f"buffer/pilot/012_fade_{pad}.npz", allow_pickle=False
        ) as record:
            q = np.rad2deg(record["q"])
            z = np.clip(1 - q, 0, 1)
            np.testing.assert_allclose(
                record["pad"], pad * 0.05285 * z * z * (3 - 2 * z), atol=1e-12, rtol=0
            )
            if record["motor"][2700:32700].any():
                raise ValueError("A motor remained on during simulated power loss")
            for i in sorted(
                set(range(2700, 32700, 10))
                | {
                    2700 + int(q[2700:32700].argmin()),
                    2700 + int(np.argmax(abs(record["stop"][2700:32700]))),
                }
            ):
                rows.append(
                    {
                        "buffer": pad,
                        "ms": i - 2700,
                        "gap_deg": q[i],
                        **{k + "_Nm": record[k][i] for k in ("motor", "pad", "stop")},
                    }
                )
    save(dst, "buffer_trace", rows)
    return len(rows)


def buffer(src, dst):
    result, rows = {}, []
    prior = load(src / "fit/off/metrics.json")
    ratio = load(FOLDER / "reserve.json")["ratio"]
    for phase, n, seed0 in (("pilot", 16, 80541261), ("confirm", 48, 50731798)):
        modes = ("fade",) if phase == "pilot" else ("powered", "fade", "sudden")
        trials = load(src / "buffer" / phase / "metrics.json", n * 2 * len(modes))
        groups = {}
        for key, v in trials.items():
            case, mode, pad = key.split("_")
            t = v["test"]
            base = trials[f"{case}_{mode}_0"]
            off = mode != "powered"
            if (
                mode not in modes
                or t["seed"] != seed0 + 101 * int(case)
                or t["buffer"] != (pad == "1")
                or t["ratios"] != ratio
                or t["duration"] != 30
                or t["mode"] != ("soft_cut" if off else "powered")
                or t["fade_ms"] != (520 if mode == "fade" else 0)
                or any(x != base["test"][k] for k, x in t.items() if k != "buffer")
                or any(v[k] != base[k] for k in LINKS[:2])
                or v["external"]
                or v["actuator_replay_error_Nm"] > 1e-10
                or (off and (v["motor_peak_all_dark_Nm"] or v["hold_Nm2s"]))
                or (not off and not v["fast"])
            ):
                raise ValueError(f"Mismatched buffer study {key}")
            if phase == "pilot" and pad == "0":
                original = prior[case + "_fitted"]
                if any(v[k] != x for k, x in original.items() if k != "test") or any(
                    t[k] != x for k, x in original["test"].items()
                ):
                    raise ValueError(f"Lost the original stop excursion for {key}")
            group = mode + "_" + pad
            row = {
                "phase": phase,
                "group": group,
                "case": case,
                "mode": mode,
                "buffer": pad,
                **pick(t, DETAILS),
                **pick(v, LINKS + ENDPOINTS + RESERVE + BUFFER + ("travel_axis",)),
                "motor_peak_all_dark_Nm": v.get("motor_peak_all_dark_Nm"),
                **{f"normal_{j}_N": x for j, x in v["normal_while_holding"].items()},
            }
            rows.append(row)
            groups.setdefault(group, []).append(row)
        result[phase] = {
            k: endpoint_summary(batch, RESERVE + BUFFER) for k, batch in groups.items()
        }
    save(dst, "buffer", rows)
    result["trace_rows"] = buffer_trace(src, dst)
    return result


MARGIN_SIGNALS = (
    "amplitude_deg",
    "adjacent_paired_deg",
    "adjacent_raw_deg",
    "other_feed_change_Nm",
    "last_max_deg",
    "last_pp_deg",
    "min_gap_deg",
    "buffer_peak_Nm",
    "contact_ms",
    "torque_ratio",
    "depth_mm",
    "command_clips",
    "motion_clips",
    "peak_seated_mNm",
    "minimum_during_motion_deg",
)
TIME_SIGNALS = (
    "drift_mm",
    "rotation_deg",
    "min_normal_N",
    "support_peak_N",
    "static_cost_Nm2",
)
DURATION_KEYS = (
    "first_position_ms",
    "first_orientation_ms",
    "first_support_ms",
    "first_lost_contact_ms",
    "final_slope_mm_s",
)


def margin(src, dst, feed=False):
    name = "feed" if feed else "margin"
    trials = load(src / f"buffer/{name}/metrics.json", 384 if feed else 128)
    rows = []
    groups = {}
    for key, v in trials.items():
        if feed:
            case, pct, ctl, direction = key.split("_")
            buf = "1"
            label = f"{pct}_{ctl}_{direction}"
            if (
                pct not in ("80", "100", "120")
                or ctl not in ("0", "1")
                or v["factor"] != int(pct) / 100
                or v["compensate"] != bool(int(ctl))
            ):
                raise ValueError(f"Wrong assumed or actual buffer {key}")
        else:
            case, buf, direction = key.split("_")
            label = buf + "_" + direction
        if (
            v["case"] != int(case)
            or v["buffer"] != bool(int(buf))
            or v["seed"] != (73256710 if feed else 29716532) + 101 * v["case"]
            or v["axis"] != 17
            or v["digit"] != 4
            or v["sign"] != (-1 if direction == "enter" else 1)
            or max(v["max_shift_per_joint_deg"][:17]) != v["adjacent_paired_deg"]
        ):
            raise ValueError(f"Mismatched stop test {key}")
        row = {
            "setting": label,
            **{k: x for k, x in v.items() if k != "max_shift_per_joint_deg"},
        }
        rows.append(row)
        groups.setdefault(row["setting"], []).append(row)
    save(dst, name, rows)
    summaries = {
        name: {
            **summarize(batch, MARGIN_SIGNALS),
            "pass": sum(v["pass"] for v in batch),
            "clipped": sum(v["command_clips"] > 0 for v in batch),
            "saturated": sum(v["torque_ratio"] >= 1 - 1e-6 for v in batch),
        }
        for name, batch in groups.items()
    }
    if not feed:
        return summaries
    tests = {}
    for pct in (80, 100, 120):
        for move in ("enter", "leave"):
            a, b = [
                {v["case"]: v for v in groups[f"{pct}_{use}_{move}"]} for use in (0, 1)
            ]
            tests[f"{pct}_{move}"] = {
                k: compare(a, b, k)
                for k in ("last_max_deg", "last_pp_deg", "amplitude_deg")
            }
    return {"settings": summaries, "paired": tests}


def duration(src, dst):
    """Record cumulative limits rather than scoring only the four snapshots."""
    trials = load(src / "buffer/duration/metrics.json", 128)
    ratio = load(FOLDER / "reserve.json")["ratio"]
    rows, points = [], []
    group, ends = {}, {}
    for key, v in trials.items():
        case, solver, mode = key.split("_")
        bare = mode == "stock"
        off = mode in ("sudden", "fade")
        t = v["test"]
        base = trials[case + "_native_stock"]
        fixed = {"system", "mode", "solver", "springs", "ratios", "buffer", "fade_ms"}
        if (
            t["seed"] != 40978111 + 101 * int(case)
            or t["duration"] != 120
            or t["solver"] != solver
            or t["control"] != "capped"
            or t["mode"] != ("soft_cut" if off else "powered")
            or t["fade_ms"] != (520 if mode == "fade" else 0)
            or t["ratios"] != (None if bare else ratio)
            or t["system"] != ("stock" if bare else "spiral")
            or t["springs"] == bare
            or t["buffer"] == bare
            or v["percent"] != (50 if bare else 0)
            or v["external"]
            or v["actuator_replay_error_Nm"] > 1e-10
            or any(v[k] != base[k] for k in LINKS[:2])
            or any(t[k] != base["test"][k] for k in t if k not in fixed)
            or (off and (v["motor_peak_all_dark_Nm"] or v["hold_Nm2s"]))
            or (not off and not v["fast"])
        ):
            raise ValueError(f"Hold protocol changed for {key}")
        title = solver + "_" + mode
        tags = {
            "case": case,
            "solver": solver,
            "mode": mode,
            "arm": title,
            **pick(t, DETAILS),
        }
        rows.append(
            {
                **tags,
                **pick(
                    v,
                    LINKS
                    + ENDPOINTS
                    + RESERVE
                    + BUFFER
                    + DURATION_KEYS
                    + ("travel_axis",),
                ),
                "motor_peak_all_dark_Nm": v.get("motor_peak_all_dark_Nm"),
            }
        )
        ends.setdefault(title, {})[case] = v
        for s in ("30", "60", "90", "120"):
            u = v["checkpoints"][s]
            if s == "120" and any(v[k] != x for k, x in u.items()):
                raise ValueError(f"Final point inconsistent {key}")
            points.append({**tags, "second": s, **u})
            group.setdefault(title + "_" + s, []).append(u)
    save(dst, "duration", rows)
    save(dst, "duration_limits", points)
    stats = summarize_arms(
        ends, [(s + "_stock", s + "_powered") for s in ("native", "tangent")], 16
    )
    stats["times"] = {
        k: {
            **summarize(batch, TIME_SIGNALS),
            "aligned": sum(v["aligned"] for v in batch),
            "retained": sum(v["retained"] for v in batch),
            "position_over": sum(v["drift_mm"] > 10 for v in batch),
            "orientation_over": sum(v["rotation_deg"] > 10 for v in batch),
        }
        for k, batch in group.items()
    }
    return stats
