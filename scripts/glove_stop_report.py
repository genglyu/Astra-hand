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
        or max(v["native_peak_Nm"]) != v["joint_stop_Nm"]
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
