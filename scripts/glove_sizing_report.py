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
