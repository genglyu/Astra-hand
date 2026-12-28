"""Verify paired end-of-travel tests and publish all outcomes, including drift."""

from pathlib import Path

from glove_results import compare, load, pick, save
from glove_sizing_report import (
    BUFFER,
    DETAILS,
    ENDPOINTS,
    LINKS,
    RESERVE,
    endpoint_summary,
)

WEIGHTS = Path(__file__).resolve().parents[1] / "models/glove/reserve.json"
STOP_SIGNALS = (
    RESERVE + BUFFER + ("depth_prop_mm", "depth_self_mm", "hold_peak_torque_Nm")
)
STOP_ARRAYS = ("local_peak_Nm", "native_peak_Nm", "local_stop_ms")


def details(v):
    return {f"{k}_{j:02}": x for k in STOP_ARRAYS for j, x in enumerate(v[k])}


def consistent(key, v, ratio, mode):
    t = v["test"]
    if (
        t["ratios"] != ratio
        or t["control"] != "capped"
        or t["system"] != "spiral"
        or not t["springs"]
        or t["mode"] != ("powered" if mode == "powered" else "soft_cut")
        or t["fade_ms"] != (520 if mode == "fade" else 0)
        or v["external"]
        or v["actuator_replay_error_Nm"] > 1e-10
        or (
            mode != "powered"
            and (
                v["motor_peak_all_dark_Nm"]
                or v["hold_Nm2s"]
                or v["hold_peak_torque_Nm"]
            )
        )
    ):
        raise ValueError(f"Unexpected physical setup {key}")


def check_stop_arrays(key, v):
    if (
        max(v["native_peak_Nm"]) != v["joint_stop_Nm"]
        or any(len(v[k]) != 22 for k in STOP_ARRAYS)
        or any(
            v[k][i] for k in ("local_peak_Nm", "local_stop_ms") for i in (3, 5, 6, 7, 8)
        )
    ):
        raise ValueError(f"Unexpected end-stop simulation {key}")


def end_stops(src, dst):
    settings = load(WEIGHTS)
    protocol = src / "buffer"
    rows = []
    results = {}
    for phase, n, seed0 in (("end_pilot", 24, 40978111), ("end_pairs", 144, 21378260)):
        data = load(protocol / phase / "metrics.json", n)
        groups = {}
        for key, v in data.items():
            case, solver, mode, kind = key.split("_")
            t = v["test"]
            wide = kind == "all"
            consistent(key, v, settings["ratio"], mode)
            check_stop_arrays(key, v)
            if (
                t["seed"] != seed0 + 101 * int(case)
                or t["solver"] != solver
                or t["duration"] != 120
                or t["buffer"] == wide
                or t["end_stops"] != wide
                or (phase == "end_pilot" and not wide)
            ):
                raise ValueError(f"Wrong stop setup {key}")
            if phase == "end_pairs":
                base = data[f"{case}_{solver}_{mode}_single"]
                if any(v[k] != base[k] for k in LINKS[:2]) or any(
                    t[k] != base["test"][k]
                    for k in t
                    if k not in ("buffer", "end_stops")
                ):
                    raise ValueError(f"Unpaired physical conditions {key}")
            group = f"{solver}_{mode}_{kind}"
            groups.setdefault(group, {})[case] = v
            rows.append(
                {
                    "phase": phase,
                    "case": case,
                    "arm": group,
                    "solver": solver,
                    "mode": mode,
                    "stop": kind,
                    **pick(t, DETAILS),
                    **pick(v, LINKS + ENDPOINTS + STOP_SIGNALS + ("travel_axis",)),
                    "motor_peak_all_dark_Nm": v.get("motor_peak_all_dark_Nm"),
                    **{
                        f"pose_{s}": v["checkpoints"][str(s)]["aligned"]
                        for s in (30, 60, 90, 120)
                    },
                    **details(v),
                }
            )
        arms = {
            name: endpoint_summary(list(block.values()), STOP_SIGNALS)
            for name, block in groups.items()
        }
        paired = {}
        if phase == "end_pairs":
            for name in sorted(groups):
                if not name.endswith("_all"):
                    continue
                base = groups[name.removesuffix("_all") + "_single"]
                paired[name] = {
                    k: compare(base, groups[name], k)
                    for k in (
                        "reopen_max_abs_deg",
                        "reopen_max_pp_deg",
                        "rotation_deg",
                        "drift_mm",
                        "final_normal_N",
                        "travel_excess_deg",
                    )
                }
        results[phase] = {"arms": arms, "paired": paired}
    save(dst, "end_stops", rows)
    return results


REOPEN_SIGNALS = STOP_SIGNALS + (
    "first_step_Nm",
    "torque_step_Nm",
    "entry_error_deg",
    "opening_rms_deg",
    "normal_release_N",
)
MATCHED = LINKS + (
    "posture_sha256",
    "drive_sha256",
    "close_Nm2s",
    "hold_Nm2s",
    "hold_peak_torque_Nm",
    "rotation_deg",
    "drift_mm",
    "final_normal_N",
    "retained",
    "aligned",
)
REOPEN_EFFECTS = (
    "reopen_max_abs_deg",
    "reopen_max_pp_deg",
    "opening_rms_deg",
    "entry_error_deg",
    "first_step_Nm",
    "torque_step_Nm",
    "normal_release_N",
    "release_inter_peak_N",
    "reopen_Nm2s",
    "active_work_J",
    "clear_ms",
)


def reopen(src, dst):
    """Group by supply and stop strength. Each group has its own 16 paired hands."""
    settings = load(WEIGHTS)
    raw = load(src / "buffer/reopen/metrics.json", 288)
    groups = {}
    rows = []
    for key, v in raw.items():
        case, mode, pct, enabled = key.split("_")
        original = raw[f"{case}_{mode}_{pct}_0"]
        t = v["test"]
        consistent(key, v, settings["ratio"], mode)
        if (
            t["seed"] != 23081462 + 101 * int(case)
            or t["duration"] != 30
            or not t["end_stops"]
            or t["buffer"]
            or t["stop_scale"] != int(pct) / 100
            or t["stop_compensation"] != bool(int(enabled))
            or v["off_peak_Nm"] != v.get("motor_peak_all_dark_Nm")
            or v["first_clear_ms"] != v["clear_ms"]
            or len(v["terminal_deg"]) != 22
            or max(v["terminal_deg"]) != v["reopen_max_abs_deg"]
            or v["terminal_deg"][v["terminal_axis"]] != v["reopen_max_abs_deg"]
            or any(v[k] != original[k] for k in MATCHED)
            or any(t[k] != original["test"][k] for k in t if k != "stop_compensation")
        ):
            raise ValueError(f"Inconsistent release pair {key}")
        name = f"{mode}_{pct}_{enabled}"
        groups.setdefault(name, {})[case] = v
        rows.append(
            {
                "case": case,
                "arm": name,
                "mode": mode,
                "percent": pct,
                "compensation": enabled,
                **pick(t, DETAILS),
                **pick(
                    v,
                    MATCHED
                    + ENDPOINTS
                    + REOPEN_SIGNALS
                    + ("terminal_axis", "travel_axis"),
                ),
                "motor_peak_all_dark_Nm": v.get("motor_peak_all_dark_Nm"),
                **{f"terminal_{j:02}_deg": x for j, x in enumerate(v["terminal_deg"])},
            }
        )
    effects = {}
    for mode in ("powered", "fade", "sudden"):
        for pct in (80, 100, 120):
            name = f"{mode}_{pct}"
            a, b = (groups[name + suffix] for suffix in ("_0", "_1"))
            if set(a) != {f"{i:03}" for i in range(16)}:
                raise ValueError(f"Missing hold conditions {name}")
            effects[name] = {k: compare(a, b, k) for k in REOPEN_EFFECTS}
    save(dst, "reopen", rows)
    return {
        "arms": {
            k: endpoint_summary(list(g.values()), REOPEN_SIGNALS)
            for k, g in groups.items()
        },
        "paired": effects,
    }
