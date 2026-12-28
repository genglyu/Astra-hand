"""Recompute matched stationary end-stop and single-joint interventions without MuJoCo."""

from glove_results import compare, load, pick, save, summarize
from glove_sizing_report import DETAILS, ENDPOINTS, endpoint_summary
from glove_stop_report import MATCHED, REOPEN_SIGNALS, WEIGHTS, consistent

PREVIOUS = (
    "release_pose_sha256",
    "release_drive_sha256",
    "command_sha256",
    "effort_upto_Nm2s",
    "moving_step_Nm",
    "torque_step_Nm",
    "first_step_Nm",
)
EXTRA = (
    "effort_upto_Nm2s",
    "effort_after_Nm2s",
    "max_after_deg",
    "load_after_N",
    "inter_after_N",
    "moving_step_Nm",
    "tail_step_Nm",
    "last_over_0_10_ms",
    "early_ms_before_tail",
    "worst_tail_velocity_deg_s",
    "unchanged_target_deg",
    "peak_amp_deg",
)
MEASURES = REOPEN_SIGNALS + EXTRA
EFFECTS = (
    "reopen_max_abs_deg",
    "reopen_max_pp_deg",
    "peak_amp_deg",
    "reopen_Nm2s",
    "tail_step_Nm",
    "moving_step_Nm",
)
METHODS = ("raw", "all", "late", "local")
AXES = (4, 11, 15, 20)
PARTS = ("q", "command", "tau", "feed", "passive")
NEIGHBOR = tuple(
    prefix + "_" + k
    for prefix in ("axis", "same", "neighbor", "parallel", "quiet")
    for k in PARTS
)


def verify_motion(key, v, raw, ratio, policy):
    case, mode, pct, _ = key.split("_")
    t = v["test"]
    consistent(key, v, ratio, mode)
    if (
        t["seed"] != 15479310 + 101 * int(case)
        or t["duration"] != 30
        or not t["end_stops"]
        or t["buffer"]
        or t["stop_scale"] != int(pct) / 100
        or t["stop_compensation"] != (policy == "all")
        or t["stop_settle"] != (policy if policy in ("late", "local") else None)
        or any(
            t[k] != x
            for k, x in raw["test"].items()
            if k not in ("stop_settle", "stop_compensation", "only_axis")
        )
        or any(v[k] != raw[k] for k in MATCHED)
        or (policy != "all" and any(v[k] != raw[k] for k in PREVIOUS))
        or v["command_sha256"] != raw["command_sha256"]
        or v["terminal_deg"][v["terminal_axis"]] != max(v["terminal_deg"])
        or v["reopen_max_abs_deg"] != max(v["terminal_deg"])
        or abs(v["effort_upto_Nm2s"] + v["effort_after_Nm2s"] - v["reopen_Nm2s"])
        > 1e-10
    ):
        raise ValueError(f"Unmatched terminal correction {key}")
    errors = v["errors_20ms_deg"]
    if (
        len(errors) != (61 if mode == "powered" else 81)
        or max(errors) != v["max_after_deg"]
        or max(errors[-30:]) != v["reopen_max_abs_deg"]
    ):
        raise ValueError(f"Bad time course {key}")


def terminal(src, dst):
    ratio = load(WEIGHTS)["ratio"]
    data = load(src / "buffer/settle_test/metrics.json", 576)
    rows, curves = [], []
    groups = {}
    for key, v in data.items():
        case, mode, pct, method = key.split("_")
        parent = f"{case}_{mode}_{pct}_raw"
        verify_motion(key, v, data[parent], ratio, method)
        arm = f"{mode}_{pct}_{method}"
        groups.setdefault(arm, {})[case] = v
        tags = {
            "key": key,
            "arm": arm,
            "case": case,
            "mode": mode,
            "percent": pct,
            "method": method,
        }
        rows.append(
            {
                **tags,
                **pick(v["test"], DETAILS),
                **pick(
                    v,
                    MATCHED
                    + ENDPOINTS
                    + MEASURES
                    + PREVIOUS
                    + (
                        "peak_hz",
                        "peak_joint",
                        "terminal_axis",
                        "travel_axis",
                        "other_positions_sha256",
                        "other_commands_sha256",
                        "other_motors_sha256",
                    ),
                ),
                "motor_peak_all_dark_Nm": v.get("motor_peak_all_dark_Nm"),
                **{f"terminal_{j:02}_deg": x for j, x in enumerate(v["terminal_deg"])},
            }
        )
        u = v["errors_20ms_deg"]
        curves.append(
            {
                "key": key,
                **{f"ms_{20 * i:04}": u[i] if i < len(u) else None for i in range(81)},
            }
        )
    pairs = {}
    for mode in ("powered", "sudden", "fade"):
        for pct in (80, 100, 120):
            kind = f"{mode}_{pct}"
            chosen = groups[kind + "_local"]
            if set(chosen) != {f"{i:03}" for i in range(16)}:
                raise ValueError(f"Incomplete condition {kind}")
            for method in METHODS[:-1]:
                key = f"{kind}_{method}"
                pairs[key] = {k: compare(groups[key], chosen, k) for k in EFFECTS}
    save(dst, "settle", rows)
    save(dst, "settle_trace", curves)
    return {
        "arms": {
            k: endpoint_summary(list(g.values()), MEASURES) for k, g in groups.items()
        },
        "local_vs": pairs,
    }


def neighbors(src, dst, fingers):
    ratio = load(WEIGHTS)["ratio"]
    data = load(src / "buffer/neighbor/metrics.json", 16)
    original = load(src / "buffer/settle_test/metrics.json", 576)
    rows = []
    for case, record in data.items():
        for variant, policy in (("raw", "raw"), ("all", "local")):
            v = record[variant]
            baseline = original[f"{case}_sudden_120_{policy}"]
            if v["test"]["only_axis"] is not None or any(
                v[k] != x for k, x in baseline.items() if k != "test"
            ):
                raise ValueError(f"Failed to reproduce {policy} in {case}")
        for axis in AXES:
            item = record[str(axis)]
            trial = item["row"]
            verify_motion(
                f"{case}_sudden_120_{axis}", trial, record["raw"], ratio, "local"
            )
            if trial["test"]["only_axis"] != axis:
                raise ValueError("Unmatched axis")
            values = {}
            digit = fingers[axis]
            for k in PARTS:
                x = item["only"][k]
                values.update({f"{k}_{i:02}": z for i, z in enumerate(x)})
                values[f"axis_{k}"] = x[axis]
                values[f"same_{k}"] = max(
                    z for j, z in enumerate(x) if j != axis and fingers[j] == digit
                )
                values[f"neighbor_{k}"] = max(
                    z for j, z in enumerate(x) if fingers[j] != digit
                )
                values[f"parallel_{k}"] = max(item["together"][k])
                values[f"quiet_{k}"] = max(item["quiet"][k])
            rows.append(
                {
                    "case": case,
                    "axis": axis,
                    "digit": digit,
                    **pick(trial["test"], DETAILS),
                    **pick(
                        trial,
                        PREVIOUS
                        + ENDPOINTS
                        + (
                            "load_after_N",
                            "inter_after_N",
                            "travel_excess_deg",
                            "motor_peak_all_dark_Nm",
                        ),
                    ),
                    **values,
                }
            )
    save(dst, "neighbor", rows)
    return {
        str(j): summarize([v for v in rows if v["axis"] == j], NEIGHBOR) for j in AXES
    }
