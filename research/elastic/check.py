"""Cross-check compact Wave results. Only NumPy and the Git checkout are needed."""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "reports/elastic"
sys.path.insert(0, str(ROOT / "scripts"))
from glove_digest import (
    CROSS_HASH,
    CROSS_PLANTS,
    CROSS_TRACK,
    FINGERS,
    FLAGS,
    RELEASE,
    RMS,
    SERVOS,
    SIZED_PULSES,
)
from glove_mixed_report import LOAD_EFFECTS, LOAD_MEASURES, LOAD_MODES
from glove_response import WEIGHTS, read_weights
from glove_results import describe, paired
from glove_settle_report import (
    AXES,
    EFFECTS,
    MEASURES,
    METHODS,
    NEIGHBOR,
    PARTS,
    PREVIOUS,
)
from glove_sizing_report import (
    BUFFER,
    CLEARANCE,
    ENDPOINTS,
    MARGIN_SIGNALS,
    RESERVE,
    RESERVE_COSTS,
    TIME_SIGNALS,
)
from glove_stop_report import MATCHED, REOPEN_EFFECTS, REOPEN_SIGNALS, STOP_SIGNALS


def data(name, n):
    with (BASE / f"{name}.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == n, (name, len(rows), n)
    return rows


def check_stats(batch, key, stats):
    values = [float(v[key]) for v in batch]
    calc = describe(values)
    for k in calc:
        np.testing.assert_allclose(calc[k], stats[key][k], rtol=1e-11, atol=1e-12)


def grouped(rows, *keys):
    groups = defaultdict(list)
    for v in rows:
        groups[tuple(v[k] for k in keys)].append(v)
    return groups


def check_pair(first, second, key, target, *, reduction=True):
    def index(items):
        a = {int(row["seed"]): float(row[key]) for row in items}
        assert len(a) == len(items)
        return a

    x, y = index(first), index(second)
    assert x.keys() == y.keys()
    ids = sorted(x)
    stats = paired([x[k] for k in ids], [y[k] for k in ids], reduction=reduction)
    assert stats.keys() == target.keys()
    for k, v in stats.items():
        np.testing.assert_allclose(v, target[k], rtol=1e-10, atol=1e-10)


def check_tracking_scores(cases, stats):
    for v in cases:
        valid = (
            not int(v["firmware_violations"])
            and float(v["depth_mm"]) <= 0.01
            and float(v["max_effort_ratio"]) < 1
            and float(v["max_velocity_ratio"]) < 1
        )
        quiet = (
            float(v["peak_amp_deg"]) < 0.025 and float(v["worst_tail_pp_deg"]) < 0.10
        )
        precise = (
            float(v[RMS]) <= 0.5
            and float(v["overshoot_deg"]) <= 0.5
            and float(v["worst_tail_abs_deg"]) <= 0.25
        )
        assert [v[k] for k in FLAGS] == [
            str(k) for k in (quiet and precise and valid, quiet, precise, valid)
        ]
    for key in FLAGS:
        assert sum(v[key] == "True" for v in cases) == stats[key]
    assert {v["case"] for v in cases if v["pass"] == "False"} == set(stats["failures"])


def check_cross(report):
    groups = [
        check_characteristics(report, k, t) for k, t in (("cross", 2), ("cross6", 6))
    ]
    a, b = groups
    assert len(report["advance"]) == 18
    for (arm,), seq in a.items():
        raw = sorted(seq, key=lambda v: v["case"])
        new = sorted(b[arm,], key=lambda v: v["case"])
        for p, q in zip(raw, new, strict=True):
            for k in p:
                if k == "firmware_violations":
                    break
                if k != "estimate_ms":
                    assert p[k] == q[k]
            assert all(p[k] == q[k] for k in CROSS_HASH)
        check_pair(raw, new, RMS, report["advance"][arm])


def check_characteristics(report, tag, lead):
    rows = data(tag, 2304)
    arms = grouped(rows, "arm")
    trials = report[tag]["groups"]
    pairs = report[tag]["effects"]
    assert len(trials) == len(arms) == len(pairs) == 18
    for (name,), batch in arms.items():
        stats = trials[name]
        assert stats["n"] == len(batch) == 128
        assert {int(v["case"]) for v in batch} == set(range(128))
        check_tracking_scores(batch, stats)
        for key in CROSS_TRACK:
            check_stats(batch, key, stats)
        for v in batch:
            assert int(v["estimate_ms"]) == lead
            assert v["servo"] in SERVOS and v["plant"] in CROSS_PLANTS
            assert name == v["plant"] + "_" + v["servo"]
            assert (float(v["shape"]), float(v["slide"])) == CROSS_PLANTS[v["plant"]]
            assert int(v["seed"]) == 78064219 + 101 * int(v["case"])
            assert all(len(v[k]) == 64 for k in CROSS_HASH)
    for group in grouped(rows, "case").values():
        assert len(group) == 18 and len({v["arm"] for v in group}) == 18
        for k in (
            "seed",
            "scale",
            "scatter",
            "friction",
            "damping",
            "torque",
            "kd",
            "mass_error",
            "encoder_ms",
            "transmit_ms",
            "duration",
            "wrist",
            *CROSS_HASH[:2],
        ):
            assert len({v[k] for v in group}) == 1
        assert len({v["unit_sha256"] for v in group}) == 6
        for subset in grouped(group, "plant").values():
            assert len(subset) == 3 and len({v["unit_sha256"] for v in subset}) == 1
    for plant in CROSS_PLANTS:
        for j, left in enumerate(SERVOS):
            for right in SERVOS[j + 1 :]:
                check_pair(
                    arms[plant + "_" + left,],
                    arms[plant + "_" + right,],
                    RMS,
                    pairs[f"{plant}_{left}_to_{right}"],
                )
    return arms


def check_mixed(report):
    from glove_mixed_report import AXES as FITTED
    from glove_mixed_report import KINDS, LABELS, SEED
    from glove_mixed_report import METHODS as TYPES

    info = report["mixed"]
    calibration = info["calibration"]
    scans = data("selection", 864)
    groups = grouped(scans, "unit", "axis")
    assert len(groups) == 288
    selected = []
    for (unit, axis), seq in groups.items():
        assert int(unit) in range(18) and int(axis) in FITTED
        assert [v["model"] for v in seq] == list(KINDS)
        assert (
            len({v["plant"] for v in seq})
            == len({v["truth_half_mNm"] for v in seq})
            == 1
        )
        assert all(
            0 <= float(v["half_band_mNm"])
            and 0 <= float(v["damping_Nms"])
            and 0 <= float(v["rms_mNm"])
            for v in seq
        )
        minimum = min(float(v["select_rms_mNm"]) for v in seq)
        accepted = next(v for v in seq if float(v["select_rms_mNm"]) <= minimum + 0.10)
        assert [v for v in seq if v["chosen"] == "True"] == [accepted]
        selected.append(accepted)
    assert (
        sum(int(v["outside_range"]) for v in selected) == calibration["outside_range"]
    )
    assert sum(int(v["test_samples"]) for v in selected) == calibration["n_test"]
    for k in ("rms_mNm", "half_band_mNm", "truth_half_mNm"):
        check_stats(selected, k, calibration["selected"])
    for label in LABELS:
        stats = calibration["types"][label]
        subset = [v for v in selected if v["plant"] == label]
        assert stats["n"] == len(subset) == 48
        assert all(len(batch) == 3 for batch in grouped(subset, "axis").values())
        for model in (*KINDS, "chosen"):
            rows = (
                subset
                if model == "chosen"
                else [v for v in scans if v["model"] == model and v["plant"] == label]
            )
            if model != "chosen":
                assert (
                    sum(v["model"] == model for v in subset) == stats["counts"][model]
                )
            assert len(rows) == 48
            check_stats(rows, "rms_mNm", {"rms_mNm": stats["error_mNm"][model]})
    control = data("selected_control", 1080)
    packages = grouped(control, "unit", "method")
    assert len(packages) == 90
    assert all(
        len({v["controller_sha256"] for v in group}) == 1 for group in packages.values()
    )
    for (idx,), group in grouped(control, "index").items():
        assert [v["method"] for v in group] == list(TYPES)
        assert all(
            int(v["seed"]) == SEED + 982851 + 101 * int(idx)
            and int(v["unit"]) == int(idx) % 18
            and int(v["estimate_ms"]) == 6
            for v in group
        )
        for key in ("encoder_ms", "transmit_ms", "duration", "wrist", *CROSS_HASH):
            assert len({v[key] for v in group}) == 1
    assert len({v["unit_sha256"] for v in control}) == 18
    for group in grouped(control, "unit").values():
        assert len({v["unit_sha256"] for v in group}) == 1
    summary = grouped(data("selected_units", 90), "method")
    for (method,), seq in grouped(control, "method").items():
        arm = info["arms"][method]
        assert (
            arm["n"] == len(seq) == 216 and len({int(v["index"]) for v in seq}) == 216
        )
        for k in CROSS_TRACK:
            check_stats(seq, k, arm)
        check_tracking_scores([{**v, "case": int(v["index"])} for v in seq], arm)
        for row in summary[method,]:
            part = packages[row["unit"], method]
            assert len(part) == int(row["n"]) == 12 and int(row["passed"]) == sum(
                v["pass"] == "True" for v in part
            )
            for col in CROSS_TRACK:
                assert np.median([float(v[col]) for v in part]) == float(row[col])
        if method != "chosen":
            pair = [
                [{**v, "seed": v["unit"]} for v in summary[z,]]
                for z in (method, "chosen")
            ]
            check_pair(*pair, RMS, info["effects"][method])


def check_mixed_load(report):
    trials = data("mixed_load", 432)
    cohort = report["mixed_load"]
    position = grouped(trials, "index")
    assert set(position) == {(str(i),) for i in range(72)}
    calibrated = {
        (r["unit"], r["method"]): (r["unit_sha256"], r["controller_sha256"])
        for r in data("selected_control", 1080)
    }
    for (index,), items in position.items():
        conditions = {v["mode"]: v for v in items}
        assert set(conditions) == set(LOAD_MODES)
        for k in (
            "seed",
            "mass",
            "mu",
            "radius",
            "wrist",
            "roll",
            "offset",
            "kp",
            "kd",
            "loss",
            "encoder_ms",
            "transmit_ms",
            "noise_deg",
            "quantum_deg",
            "bias_deg",
            "noise_sha256",
            "initial_sha256",
            "reference_sha256",
        ):
            assert len({r[k] for r in items}) == 1
        assert (
            conditions["chosen"]["close_sha256"] == conditions["sudden"]["close_sha256"]
        )
        for v in items:
            unit = v["unit"]
            k = v["mode"]
            assert int(unit) == int(index) % 18 and int(
                v["seed"]
            ) == 41682035 + 101 * int(index)
            assert int(v["estimate_ms"]) == 2
            plain = k == "stock"
            cut = k in ("sudden", "fade")
            assert (int(v["percent"]), v["end_stops"], v["stop_settle"]) == (
                (50, "False", "") if plain else (0, "True", "local")
            )
            assert v["system"] == ("stock" if plain else "spiral")
            assert int(v["fade_ms"]) == (520 if k == "fade" else 0)
            if plain:
                assert not v["unit_sha256"] and not v["controller_sha256"]
            else:
                assert calibrated[(unit, "chosen" if cut else k)] == (
                    v["unit_sha256"],
                    v["controller_sha256"],
                )
            if cut:
                for channel in (
                    "hold_Nm2s",
                    "motor_peak_all_dark_Nm",
                    "off_peak_Nm",
                    "static_cost_Nm2",
                ):
                    assert float(v[channel]) == 0.0
            for channel in ("late_inter_N", "late_self_N", "late_load_N", "external"):
                assert float(v[channel]) == 0.0
            assert float(v["actuator_replay_error_Nm"]) < 1e-10
            np.testing.assert_allclose(
                sum(float(v[key + "_Nm2s"]) for key in ("close", "hold", "reopen")),
                float(v["cycle_Nm2s"]),
                atol=1e-12,
                rtol=0,
            )
            retained = (
                float(v["support_peak_N"]) <= 0.01
                and float(v["min_normal_N"]) > 1
                and float(v["drift_mm"]) < 35
            )
            assert (v["retained"] == "True") == retained
            assert (v["aligned"] == "True") == (
                retained
                and float(v["rotation_deg"]) <= 10
                and float(v["drift_mm"]) <= 10
            )
    for (mode,), rows in grouped(trials, "mode").items():
        stats = cohort["arms"][mode]
        assert stats["n"] == len(rows) == 72
        for k in LOAD_MEASURES:
            check_stats(rows, k, stats)
        for key in ("aligned", "retained", "opened", "released"):
            assert stats[key] == sum(v[key] == "True" for v in rows)
        assert stats["failed_pose"] == [
            int(v["index"]) for v in rows if v["aligned"] == "False"
        ]
        assert stats["violations"] == sum(int(v["firmware_violations"]) for v in rows)
        assert stats["with_saturation"] == sum(int(v["saturated"]) > 0 for v in rows)
        assert stats["over_stop"] == sum(
            float(v["travel_excess_deg"]) > 1e-6 for v in rows
        )
    units = data("mixed_load_units", 108)
    compare = grouped(units, "against", "mode")
    for ref in ("stock", "nominal", "memory"):
        arms = {}
        for mode in (ref, "chosen"):
            values = {v["unit"]: v for v in compare[(ref, mode)]}
            assert len(values) == 18
            for unit, v in values.items():
                experiments = [
                    r
                    for r in trials
                    if r["mode"] == mode
                    and r["unit"] == unit
                    and all(
                        x["aligned"] == "True"
                        for x in position[(r["index"],)]
                        if x["mode"] in (ref, "chosen")
                    )
                ]
                assert len(experiments) == int(v["count"])
                for metric in LOAD_EFFECTS:
                    assert float(v[metric]) == np.median(
                        [float(x[metric]) for x in experiments]
                    )
            arms[mode] = values
        for metric in LOAD_EFFECTS:
            x, y = (
                [float(arms[m][str(j)][metric]) for j in range(18)]
                for m in (ref, "chosen")
            )
            assert paired(x, y, reduction=True) == cohort["reduction_pct"][ref][metric]
    for (mode, solver), series in grouped(
        data("mixed_load_review", 42), "mode", "solver"
    ).items():
        prior = next(x for x in position[("62",)] if x["mode"] == mode)
        assert [int(r["t_s"]) for r in series] == [0, 1, 5, 10, 20, 25, 30]
        for r in series:
            for k in (
                "unit_sha256",
                "controller_sha256",
                "initial_sha256",
                "noise_sha256",
            ):
                assert r[k] == prior[k]
            if solver == "native":
                for k in (
                    "posture_sha256",
                    "hold_Nm2s",
                    "rotation_deg",
                    "aligned",
                    "retained",
                ):
                    assert r[k] == prior[k]
            assert (float(r["rotation_deg"]) > 10) == bool(r["first_orientation_ms"])
            assert float(r["angle_deg"]) <= float(r["rotation_deg"])
            if mode != "chosen":
                assert float(r["hold_Nm2s"]) == 0.0


def check_restore(report):
    from glove_mixed_report import (
        RESTORE_FIELDS,
        RESTORE_GROUPS,
        RESTORE_REF,
        compared_to,
    )

    rows = data("restore_pairs", 2088)
    previous = {(v["index"], v["mode"]): v for v in data("mixed_load", 432)}
    checks = report["restore"]
    summaries = {(r["group"], r["rule"]): r for r in data("restore_summary", 17)}
    assert checks.keys() == RESTORE_GROUPS.keys()
    by_case = grouped(rows, "group", "index", "mode")
    assert len(by_case) == 504
    for group, (n, seed) in RESTORE_GROUPS.items():
        methods = set(RESTORE_REF)
        if group in ("validation", "final"):
            methods.remove("planned")
        if group == "final":
            methods.remove("buffer")
        assert set(checks[group]) == methods
        for i in range(n):
            reference = previous[str(i % 18), "chosen"]
            for mode in ("sudden", "fade"):
                batch = by_case[group, str(i), mode]
                arms = {v["rule"]: v for v in batch}
                assert set(arms) == methods and len(batch) == len(methods)
                original = arms["advance"]
                if group == "reviewed":
                    v = previous[str(i), mode]
                    for k in original.keys() & v.keys():
                        assert original[k] == v[k], (i, mode, k)
                for k in ("unit_sha256", "controller_sha256"):
                    assert original[k] == reference[k]
                for k in (
                    "unit_sha256",
                    "controller_sha256",
                    "initial_sha256",
                    "noise_sha256",
                    "drive_sha256",
                    "posture_sha256",
                    "before_restore_N",
                    "dark_peak_N",
                    "onset_dark_ms",
                    "before_restore_ms",
                    "aligned",
                    "retained",
                    "rotation_deg",
                    "drift_mm",
                ):
                    assert len({a[k] for a in batch}) == 1
                for arm, v in arms.items():
                    assert int(v["seed"]) == seed + i * 101 and int(v["unit"]) == i % 18
                    assert v["compared_to"] == compared_to(group, arm)
                    base = arms[v["compared_to"]]
                    changes = np.array(
                        [float(v[f"change_{j:02}_deg"]) for j in range(22)]
                    )
                    assert (
                        min(changes) >= 0
                        and max(changes)
                        <= (1 if v["compared_to"] != "advance" else 4) + 1e-9
                    )
                    if v["compared_to"] != "advance":
                        assert not np.any(changes[[3, 5, 6, 7, 8]])
                    if not np.any(changes):
                        for k in (
                            "ref_sha256",
                            "command_sha256",
                            "release_drive_sha256",
                            "stroke_peak_N",
                            "travel_excess_deg",
                        ):
                            assert v[k] == base[k]
                    else:
                        assert v["ref_sha256"] != base["ref_sha256"]
                    for k in ("off_peak_Nm", "hold_Nm2s", "external"):
                        assert float(v[k]) == 0
                    assert float(v["actuator_replay_error_Nm"]) < 1e-10
                    assert float(v["travel_excess_deg"]) >= float(
                        v["release_excess_deg"]
                    )
                    assert (v["aligned"] == "True") == (
                        v["retained"] == "True"
                        and float(v["drift_mm"]) <= 10
                        and float(v["rotation_deg"]) <= 10
                    )
                    assert float(v["before_restore_N"]) <= float(v["dark_peak_N"])
                    assert int(v["first_gt_ms"]) == 0
                    last = int(v["last_gt_ms"])
                    assert 0 < int(v["duration_gt_ms"]) <= last + 1
                    assert (float(v["stroke_peak_N"]) > 0.1) == (last >= 400)
                    assert (float(v["clear_peak_N"]) > 0.1) == (
                        last >= int(v["clear_ms"])
                    )
                    peak = max(float(v[k]) for k in ("stroke_peak_N", "restore_peak_N"))
                    assert peak == float(v["release_inter_peak_N"])
                    assert all(
                        float(v[k]) <= peak
                        for k in (
                            "thumb_index_N",
                            "thumb_middle_N",
                            "thumb_ring_N",
                            "thumb_small_N",
                            "other_pairs_N",
                        )
                    )
        for method in methods:
            batch = [v for v in rows if v["group"] == group and v["rule"] == method]
            stats = checks[group][method]
            assert len(batch) == stats["n"] == 2 * n
            for key in RESTORE_FIELDS:
                check_stats(batch, key, stats)
            for k in ("opened", "retained", "aligned", "released"):
                assert stats[k] == sum(v[k] == "True" for v in batch)
            for k in (
                "before_restore_N",
                "restore_peak_N",
                "stroke_peak_N",
                "clear_peak_N",
                "reopen_max_abs_deg",
            ):
                assert stats[k + "_gt"] == sum(float(v[k]) > 0.1 for v in batch)
            assert stats["saturations"] == sum(int(r["saturated"]) > 0 for r in batch)
            assert stats["violations"] == sum(
                int(r["firmware_violations"]) for r in batch
            )
            assert stats["past_limit"] == [
                [int(r["index"]), r["mode"]]
                for r in batch
                if float(r["travel_excess_deg"]) > 1e-6
            ]
            affected = {
                str(j): sum(float(v[f"change_{j:02}_deg"]) > 1e-10 for v in batch)
                for j in range(22)
            }
            assert stats["affected_axes"] == {k: n for k, n in affected.items() if n}
            summary = summaries[group, method]
            for column, key in {
                "n": "n",
                "held": "retained",
                "aligned": "aligned",
                "released": "released",
                "opened": "opened",
                "pre_contact": "before_restore_N_gt",
                "restore_contact": "restore_peak_N_gt",
                "stroke_contact": "stroke_peak_N_gt",
                "after_load_contact": "clear_peak_N_gt",
                "saturated": "saturations",
                "violations": "violations",
                "above_terminal_limit": "reopen_max_abs_deg_gt",
            }.items():
                assert int(summary[column]) == stats[key]
            assert int(summary["past_limit"]) == len(stats["past_limit"])
            for k, value in summary.items():
                if k.startswith(("max_", "median_")):
                    which, measure = k.split("_", 1)
                    assert float(value) == stats[measure][which]


def check_restore_trace(report):
    samples = data("restore_trace", 1401)
    assert [int(v["ms"]) for v in samples] == list(range(1401))
    arms = {
        r["rule"]: r
        for r in data("restore_pairs", 2088)
        if r["group"] == "reviewed" and r["index"] == "55" and r["mode"] == "fade"
    }
    for rule, goal in [("advance", 4.0), ("guard", 2.0), ("rebound", 1.0)]:

        def values(field, rule=rule):
            x = np.array([float(v[f"{rule}_{field}"]) for v in samples])
            assert np.all(np.isfinite(x))
            return x

        observed = values("actual_deg")
        target = values("target_deg")
        force = values("ring_pinky_N")
        total = values("inter_N")
        assert np.all(observed >= 0) and np.all(observed < 6)
        np.testing.assert_allclose(target[468], goal, atol=1e-12, rtol=0)
        np.testing.assert_allclose(
            target[0], float(samples[0]["advance_target_deg"]), atol=1e-12, rtol=0
        )
        assert not values("ring_ref_delta_deg").any()
        assert np.all((force >= 0) & (force <= total))
        assert np.all(values("thumb_N") <= total)
        stats = arms[rule]
        assert total[:400].max() == float(stats["restore_peak_N"])
        assert total[400:].max() == float(stats["stroke_peak_N"])
        assert np.flatnonzero(total > 0.1)[-1] == int(stats["last_gt_ms"])
        np.testing.assert_array_equal(force[400:], total[400:])
        assert not values("hand_load_N")[int(stats["clear_ms"]) :].any()
        if rule == "guard":
            assert force.argmax() == 468
            assert observed[468] > 3
        if rule == "rebound":
            assert not force.any()


def check_curves(report):
    from glove_mixed_report import AXES as ACTIVE
    from glove_mixed_report import METHODS as CHOICES

    text = (BASE / "curves.html").read_text()
    template = (ROOT / "research/elastic/curves.template").read_text()
    prefix, suffix = template.split("DATA_PLACEHOLDER")
    assert text.startswith(prefix) and text.endswith(suffix)
    payload = json.loads(text[len(prefix) : -len(suffix)])
    assert (
        payload["names"]
        == json.loads((ROOT / "deploy/spiral_edge/manifest.json").read_text())["joints"]
    )
    limits = np.array(payload["limits"])
    assert limits.shape == (22, 2) and np.all(limits[:, 0] < limits[:, 1])
    assert len(payload["sets"]) == 20
    chosen = {
        (int(v["unit"]), int(v["axis"])): v
        for v in data("selection", 864)
        if v["chosen"] == "True"
    }
    count = 0
    for unit, arm in enumerate(payload["sets"], start=-2):
        assert sorted(int(k) for k in arm["laws"]) == list(ACTIVE)
        for pos, j in enumerate(ACTIVE):
            law = arm["laws"][str(j)]
            x, y = np.asarray(law["t"]).reshape(-1, 2).T
            assert np.all(np.diff(x) > 0) and np.all(np.diff(y) <= 0)
            assert x[0] <= limits[j, 0] < limits[j, 1] <= x[-1]
            r = np.asarray(law["w"])
            m = np.asarray(law["h"])
            assert r.shape == m.shape and (m >= 0).all() and (r > 0).all()
            if unit >= 0:
                record = chosen[unit, j]
                assert law["model"] == record["model"]
                assert law["rms"] == round(float(record["rms_mNm"]), 4)
                assert abs(m.sum() / 1000 - float(record["half_band_mNm"])) < 1e-8
            else:
                assert law["model"] == "memory" and law["rms"] is None
            old = limits[j, 1]
            history = r.copy()
            for angles, torques in arm["test"]:
                q = angles[j]
                history = np.clip(history + q - old, -r, r)
                expected = np.interp(q, x, y) - m @ (history / r)
                assert abs(expected - torques[pos]) < 0.51
                count += 1
                old = q
    assert count == 2560
    for k in ("cross", "cross6"):
        assert payload["scores"][k] == [
            [
                report[k]["groups"][shape + "_" + model][RMS]["median"]
                for model in SERVOS
            ]
            for shape in CROSS_PLANTS
        ]
    groups = report["mixed"]["arms"]
    assert payload["scores"]["mix"] == [
        [groups[key]["pass"], groups[key]["n"], groups[key][RMS]["median"]]
        for key in CHOICES
    ]


def check_tracking(report):
    batches = grouped(data("tracking", 12 * 512), "run")
    assert len(batches) == 12
    for (name,), cases in batches.items():
        stats = report["tracking"][name]
        assert len(cases) == stats["n"] == 512
        assert len({v["seed"] for v in cases}) == 512
        check_stats(cases, RMS, stats)
        check_tracking_scores(cases, stats)
    for key, p in report["comparisons"].items():
        a, b = key.split("_to_")
        check_pair(batches[a,], batches[b,], RMS, p["rms_reduction_percent"])
    s = grouped(data("oscillation", 3600), "controller", "movement")
    sweep = grouped(data("modes", 1122), "controller")
    for (k,), scan in sweep.items():
        assert len({(u["axis"], u["encoder_ms"]) for u in scan}) == 374
        assert (
            max(float(row["gain"]) for row in scan)
            == report["stability"][k]["worst"]["gain"]
        )
        for p in ("curl", "extend"):
            assert [int(v["ms"]) for v in s[k, p]] == list(range(600))
    signal = [float(v["pip_error_deg"]) for v in s["project", "curl"]]
    assert np.isclose(
        np.ptp(signal), report["stability"]["project"]["trial"]["worst_tail_pp_deg"]
    )


def check_load(v):
    motor = np.array([float(v[f"rms_{i:02}_Nm"]) for i in range(22)])
    assert min(motor) >= 0 and np.isclose(
        motor @ motor, float(v["static_cost_Nm2"]), rtol=1e-10, atol=1e-10
    )
    retained = (
        float(v["support_peak_N"]) <= 0.01
        and float(v["min_normal_N"]) > 1.0
        and float(v["drift_mm"]) < 35
    )
    assert str(retained) == v["retained"]
    assert (
        str(retained and float(v["drift_mm"]) <= 10 and float(v["rotation_deg"]) <= 10)
        == v["aligned"]
    )
    if v["policy"] == "off":
        assert not motor.any()
        if "terminal_motor_ratio" in v:
            assert float(v["terminal_motor_ratio"]) == 0
        else:
            assert float(v["motor_peak_all_dark_Nm"]) == float(v["hold_Nm2s"]) == 0


def check_holds(report):
    rows = data("hold", 484 + 64 + 256 + 128 + 4)
    holds = grouped(rows, "run", "policy")
    for (run, method), batch in holds.items():
        s = report["hold"][run][method]
        assert len(batch) == s["n"]
        for v in batch:
            check_load(v)
            if run not in ("grip", "integrated", "nominal", "traction"):
                assert v["schedule"] == "timed"
        for key in ("retained", "aligned"):
            assert s[key] == sum(v[key] == "True" for v in batch)
        check_stats(batch, "static_cost_Nm2", s)
        check_stats(batch, "rotation_deg", s)
        if (
            method in ("transfer", "brace")
            and "stock" in report["hold"][run]
            and s["n"] > 1
        ):
            key = "static_cost_Nm2"
            metric = (
                ("brace_" if method == "brace" else "") + "reduction_percent_" + key
            )
            check_pair(holds[run, "stock"], batch, key, report["hold"][run][metric])
    for k in ("stock", "transfer", "brace", "off"):
        params = lambda v: (v["seed"], v["radius"], v["mass"], v["mu"])
        assert {params(v) for v in holds["validation_tangent", k]} == {
            params(v) for v in holds["validation", k] if int(v["case"][:3]) < 32
        }
    for run, n, arms in (
        ("thumb", 12, 10),
        ("duty", 32, 10),
        ("duty_tangent", 16, 10),
        ("duty_long", 6, 4),
    ):
        check_cycle_costs(report, run, n, arms)


def check_cycle_costs(report, run, n, arms):
    variants = defaultdict(list)
    for v in data(run, n * arms):
        check_load(v)
        variants[v["case"].split("_")[1]].append(v)
        assert np.isclose(
            sum(float(v[k + "_Nm2s"]) for k in ("close", "hold", "reopen")),
            float(v["cycle_Nm2s"]),
            rtol=1e-12,
        )
    assert len(variants) == arms
    for name, trial in variants.items():
        assert len(trial) == n
        s = report[run][name]
        assert sum(v["aligned"] == "True" for v in trial) == s["aligned"]
        if run != "thumb":
            assert (
                sum(float(v["travel_excess_deg"]) > 1e-6 for v in trial)
                == s["past_stop"]
            )
        for k in ("thumb_static_Nm2", "static_cost_Nm2", "cycle_Nm2s"):
            check_stats(trial, k, s)
            check_pair(variants["stock"], trial, k, s["reduction_percent_" + k])


def check_design_arms(rows, record, seed0, n, arm_count):
    arms = grouped(rows, "arm")
    assert len(arms) == len(record["arms"]) == arm_count
    for seed, batch in grouped(rows, "seed").items():
        assert len(batch) == arm_count
        for k in (
            "case",
            "mass",
            "mu",
            "radius",
            "wrist",
            "solver",
            "initial_sha256",
            "reference_sha256",
        ):
            assert len({v[k] for v in batch}) == 1
        assert int(seed[0]) == seed0 + 101 * int(batch[0]["case"])
        if arm_count == 10:
            for group in (("damped", "active"), ("stock",), ("passive",)):
                assert (
                    len({v["close_sha256"] for v in batch if v["policy"] in group}) == 1
                )
    for (key,), batch in arms.items():
        s = record["arms"][key]
        assert len(batch) == s["n"] == n
        for v in batch:
            check_load(v)
            if arm_count == 10:
                peak = [float(v[f"emulation_{j:02}_Nm"]) for j in range(22)]
                assert bool(max(peak)) == (key == "active000")
                assert not any(peak[j] for j in (3, 5, 6, 7, 8, 17))
            assert np.isclose(
                sum(float(v[q + "_Nm2s"]) for q in ("close", "hold", "reopen")),
                float(v["cycle_Nm2s"]),
                rtol=1e-12,
            )
        for k in ("retained", "aligned", "released", "opened"):
            assert sum(v[k] == "True" for v in batch) == s[k]
        for k in (
            "travel_excess_deg",
            "firmware_violations",
            "saturated",
            "feed_clips",
        ):
            assert sum(float(v[k]) > 1e-6 for v in batch) == s[k + "_events"]
        subset = [v for v in batch if v["aligned"] == "True"]
        assert (s["pose_ok"] is None) == (not subset)
        if subset:
            for k in RESERVE_COSTS:
                check_stats(subset, k, s["pose_ok"])
    for key, t in record["comparisons"].items():
        a, b = key.split("_to_")
        ids = [{v["case"] for v in arms[p,] if v["aligned"] == "True"} for p in (a, b)]
        common = ids[0] & ids[1]
        assert sorted(common) == t["cases"]
        pair = [[v for v in arms[p,] if v["case"] in common] for p in (a, b)]
        if not common:
            assert set(t) == {"cases"}
            continue
        for k in RESERVE_COSTS:
            check_pair(*pair, k, t[k])


def check_reserve(report):
    check_design_arms(data("reserve", 480), report["reserve"], 60095417, 48, 10)
    s = report["sizing"]
    fit = json.loads((ROOT / "models/glove/reserve.json").read_text())
    details = data("element_fit", 16)
    assert (
        [int(v["axis"]) for v in details]
        == fit["joints"]
        == [0, 1, 2, 4, 9, 10, 11, 12, 13, 14, 15, 16, 18, 19, 20, 21]
    )
    for v, r in zip(details, fit["ratio"], strict=True):
        ms, ss = [float(v[f"mean_{k}_Nm2"]) for k in ("ms", "ss")]
        assert (
            r
            == float(v["relative"])
            == np.clip((ms + 0.0002) / (ss + 0.0004), 0.25, 1.0)
        )
        assert r * (0.5 if int(v["axis"]) < 5 else 1.0) == float(v["absolute"])
    phases = grouped(data("sizing", 448), "phase")
    for name in ("verify", "tangent", "off", "long"):
        batch = phases[name,]
        assert all(int(v["seed"]) not in fit["seeds"] for v in batch)
        check_design_arms(batch, s[name], 80541261, 64 if name == "verify" else 16, 4)
    weights = data(
        "joint_weights", len(s["verify"]["comparisons"]["stock_to_fitted"]["cases"])
    )
    d = {(v["arm"], v["case"]): v for v in phases["verify",]}

    def power(arm, case):
        row = d[arm, case]
        return np.square([float(row[f"rms_{j:02}_Nm"]) for j in range(22)])

    for v in weights:
        delta = power("fitted", v["case"]) - power("stock", v["case"])
        assert float(v["added_Nm2"]) == delta.clip(min=0).sum()
        assert float(v["removed_Nm2"]) == (-delta).clip(min=0).sum()
    for ratio, count in s["weight_sensitivity"].items():
        assert (
            sum(
                float(v["removed_Nm2"]) > float(ratio) * float(v["added_Nm2"])
                for v in weights
            )
            == count
        )


def check_release(report):
    trials = data("unload", 32 * 5 + 12 * 6 + 32 * 4)
    by_arm = grouped(trials, "run", "policy", "thumb_percent", "method")
    assert len(by_arm) == 15
    for (run, mode, thumb, method), batch in by_arm.items():
        size = 12 if run == "release_sides" else 32
        seed = 99035027 if run == "release_pairs" else 16571093
        stats = report["release"][run][f"{mode}{int(thumb):03}_{method}"]
        assert len(batch) == stats["n"] == size
        assert {int(v["case"]) for v in batch} == set(range(size))
        assert all(int(v["seed"]) == seed + 101 * int(v["case"]) for v in batch)
        for key in ("pre_excess_deg", "release_excess_deg"):
            assert sum(float(v[key]) > 1e-6 for v in batch) == stats[key + "_events"]
        for key in ("aligned", "retained", "released", "opened"):
            assert sum(v[key] == "True" for v in batch) == stats[key]
        for key in ("saturated", "firmware_violations"):
            assert sum(int(v[key]) != 0 for v in batch) == stats[key + "_events"]
        for key in RELEASE:
            check_stats(batch, key, stats)
    for batch in grouped(trials, "run", "policy", "thumb_percent", "seed").values():
        assert len({v["start_sha256"] for v in batch}) == 1
        arms = {row["method"]: row for row in batch}
        for arm, v in arms.items():
            moved = [i for i in range(22) if float(v[f"advance_{i:02}_deg"])]
            assert all(abs(float(v[f"advance_{i:02}_deg"])) <= 4.000001 for i in moved)
            assert not moved or arm in ("early", "advance", "short")
            other = {"early": "step", "advance": "ramp", "short": "quick"}.get(arm)
            if other in arms:
                for digit in set(range(5)) - {FINGERS[i] for i in moved}:
                    assert v[f"command_{digit}"] == arms[other][f"command_{digit}"]
    traces = grouped(data("unload_trace", 4750), "method")
    for (method,), rows in traces.items():
        assert [int(r["ms"]) for r in rows] == list(range(-200, 1700, 2))
        ref = next(
            v for v in by_arm["release", "transfer", "50", method] if v["case"] == "0"
        )
        assert (
            min(float(r["pinky_CMC_deg"]) for r in rows)
            >= -float(ref["release_excess_deg"]) - 1e-10
        )


def check_endpoints(batch, stats, keys):
    assert len(batch) == stats["n"]
    for k in ENDPOINTS:
        assert sum(v[k] == "True" for v in batch) == stats[k]
    for k in keys:
        check_stats(batch, k, stats)
        if k + "_events" in stats:
            assert sum(float(v[k]) > 1e-6 for v in batch) == stats[k + "_events"]


def check_clearance(report):
    rows = data("clearance", 280)
    for (phase, key), batch in grouped(rows, "phase", "group").items():
        s = report["clearance"][phase][key]
        assert len(batch) == (12 if phase == "counterexample" else 64)
        check_endpoints(batch, s, RESERVE + CLEARANCE)
    # Reject any cross-digit controller change. Mechanical contact may still move other digits.
    for (phase, seed, arm), batch in grouped(rows, "phase", "seed", "arm").items():
        assert len(batch) == 2 and {r["rule"] for r in batch} == {"period", "fixed"}
        offset = 80541261 if phase == "counterexample" else 19276548
        assert int(seed) == offset + 101 * int(batch[0]["case"])
        for k in ("held_sha256", "static_cost_Nm2", "rotation_deg", "drift_mm"):
            assert batch[0][k] == batch[1][k]
        for v in batch:
            for j in range(22):
                shift = float(v[f"advance_{j:02}_deg"])
                if shift:
                    assert j == 17 and abs(shift) <= 4.000001
            assert float(v["travel_excess_deg"]) == max(
                float(v[k + "_excess_deg"]) for k in ("before", "after")
            )
        for j in range(4):
            assert batch[0][f"command_{j}"] == batch[1][f"command_{j}"]


def check_buffer(report):
    rows = data("buffer", 320)
    for (phase, key), batch in grouped(rows, "phase", "group").items():
        assert len(batch) == (16 if phase == "pilot" else 48)
        check_endpoints(batch, report["buffer"][phase][key], RESERVE + BUFFER)
    for (phase, seed, method), batch in grouped(rows, "phase", "seed", "mode").items():
        assert len(batch) == 2 and {v["buffer"] for v in batch} == {"0", "1"}
        assert int(seed) == (80541261 if phase == "pilot" else 50731798) + 101 * int(
            batch[0]["case"]
        )
        for k in (
            "initial_sha256",
            "reference_sha256",
            "mass",
            "mu",
            "radius",
            "wrist",
        ):
            assert batch[0][k] == batch[1][k]
        for v in batch:
            assert float(v["travel_excess_deg"]) == max(
                float(v[k + "_excess_deg"]) for k in ("close", "hold", "release")
            )
            if method != "powered":
                assert (
                    float(v["motor_peak_all_dark_Nm"]) == float(v["hold_Nm2s"]) == 0.0
                )
            pad = int(v["buffer"])
            z = np.clip(1 - float(v["min_gap_deg"]), 0, 1)
            assert np.isclose(
                float(v["buffer_peak_Nm"]),
                pad * 0.05285 * z * z * (3 - 2 * z),
                atol=1e-12,
            )
            assert bool(int(v["contact_ms"])) == bool(pad and z)
    examples = data("buffer_trace", report["buffer"]["trace_rows"])
    for (pad,), batch in grouped(examples, "buffer").items():
        ref = next(
            v
            for v in rows
            if v["phase"] == "pilot" and v["case"] == "012" and v["buffer"] == pad
        )
        assert set(range(0, 30000, 10)).issubset(int(v["ms"]) for v in batch)
        assert all(0 <= int(v["ms"]) < 30000 for v in batch)
        assert not any(float(v["motor_Nm"]) for v in batch)
        gaps = np.array([float(v["gap_deg"]) for v in batch])
        z = (1 - gaps).clip(0, 1)
        np.testing.assert_allclose(
            [float(v["pad_Nm"]) for v in batch],
            int(pad) * 0.05285 * z * z * (3 - 2 * z),
            rtol=0,
            atol=1e-12,
        )
        assert np.isclose(gaps.min(), float(ref["min_gap_deg"]))


def check_terminal(report):
    tracks = data("settle", 576)
    windows = {v["key"]: v for v in data("settle_trace", 576)}
    s = report["settle"]
    assert len(s["arms"]) == 36 and len(s["local_vs"]) == 27
    by_name = grouped(tracks, "arm")
    assert len(windows) == len(tracks) and len(by_name) == 36
    for (name,), batch in by_name.items():
        check_endpoints(batch, s["arms"][name], MEASURES)
        assert {int(v["case"]) for v in batch} == set(range(16))
        if name.endswith("_local"):
            continue
        alt = by_name[name.rsplit("_", 1)[0] + "_local",]
        for key in EFFECTS:
            check_pair(batch, alt, key, s["local_vs"][name][key], reduction=False)
    for (case, mode, pct), batch in grouped(tracks, "case", "mode", "percent").items():
        assert len(batch) == 4 and {v["method"] for v in batch} == set(METHODS)
        raw = next(v for v in batch if v["method"] == "raw")
        for v in batch:
            assert v["arm"] == "_".join((mode, pct, v["method"]))
            assert v["key"] == case + "_" + v["arm"]
            assert int(v["seed"]) == 15479310 + 101 * int(case)
            for k in MATCHED + (
                "seed",
                "mass",
                "radius",
                "wrist",
                "mu",
                "command_sha256",
            ):
                assert v[k] == raw[k]
            if v["method"] != "all":
                for k in PREVIOUS:
                    assert v[k] == raw[k]
            if mode != "powered":
                assert float(v["motor_peak_all_dark_Nm"]) == float(v["hold_Nm2s"]) == 0
            assert np.isclose(
                float(v["reopen_Nm2s"]),
                float(v["effort_upto_Nm2s"]) + float(v["effort_after_Nm2s"]),
                atol=1e-11,
                rtol=1e-11,
            )
            err = [float(v[f"terminal_{j:02}_deg"]) for j in range(22)]
            assert max(err) == float(v["reopen_max_abs_deg"])
            assert err.index(max(err)) == int(v["terminal_axis"])
            trace = windows[v["key"]]
            count = 61 if mode == "powered" else 81
            y = [float(trace[f"ms_{20 * j:04}"]) for j in range(count)]
            assert all(trace[f"ms_{20 * j:04}"] == "" for j in range(count, 81))
            assert max(y) == float(v["max_after_deg"]) and max(y[-30:]) == max(err)
            misses = [i for i, z in enumerate(y) if z > 0.10]
            t = int(v["last_over_0_10_ms"])
            assert (t - 1) // 20 == misses[-1] if misses else t == 0
            assert int(v["early_ms_before_tail"]) == 20 * count - 600
            assert 4 <= float(v["peak_hz"]) <= 100
            assert 0 <= int(v["peak_joint"]) < 22
    joint_data = data("neighbor", 64)
    raw_by_case = {r["case"]: r for r in by_name["sudden_120_raw",]}
    assert {int(v["axis"]) for v in joint_data} == set(AXES)
    for (k,), rows in grouped(joint_data, "axis").items():
        axis = int(k)
        s = report["neighbor"][k]
        assert len(rows) == s["n"] == 16 and {r["case"] for r in rows} == set(
            raw_by_case
        )
        for col in NEIGHBOR:
            check_stats(rows, col, s)
        for v in rows:
            raw = raw_by_case[v["case"]]
            assert int(v["digit"]) == FINGERS[axis]
            for col in PREVIOUS + (
                "seed",
                "mass",
                "radius",
                "mu",
                "wrist",
                "motor_peak_all_dark_Nm",
            ):
                assert v[col] == raw[col]
            for col in PARTS:
                x = [float(v[f"{col}_{j:02}"]) for j in range(22)]
                assert min(x) >= 0 and x[axis] == float(v[f"axis_{col}"])
                assert max(
                    x[j] for j in range(22) if FINGERS[j] != FINGERS[axis]
                ) == float(v[f"neighbor_{col}"])
                assert max(
                    x[j] for j in range(22) if FINGERS[j] == FINGERS[axis] and j != axis
                ) == float(v[f"same_{col}"])


def check_reopen(report):
    rows = data("reopen", 288)
    stats = report["reopen"]
    groups = grouped(rows, "arm")
    assert len(groups) == len(stats["arms"]) == 18
    assert len(stats["paired"]) == 9
    for (arm,), group in groups.items():
        check_endpoints(group, stats["arms"][arm], REOPEN_SIGNALS)
        assert {int(v["case"]) for v in group} == set(range(16))
    for (case, mode, pct), pair in grouped(rows, "case", "mode", "percent").items():
        assert len(pair) == 2 and {v["compensation"] for v in pair} == {"0", "1"}
        for key in MATCHED + ("seed", "mass", "radius", "mu", "wrist"):
            assert pair[0][key] == pair[1][key]
        for v in pair:
            assert v["arm"] == f"{mode}_{pct}_{v['compensation']}"
            assert int(v["seed"]) == 23081462 + 101 * int(case)
            assert len(v["drive_sha256"]) == len(v["posture_sha256"]) == 64
            peak = [float(v[f"terminal_{j:02}_deg"]) for j in range(22)]
            assert max(peak) == float(v["reopen_max_abs_deg"])
            assert peak.index(max(peak)) == int(v["terminal_axis"])
            assert float(v["travel_excess_deg"]) == max(
                float(v[k + "_excess_deg"]) for k in ("close", "hold", "release")
            )
            assert float(v["first_step_Nm"]) <= float(v["torque_step_Nm"])
            if mode != "powered":
                assert (
                    float(v["motor_peak_all_dark_Nm"])
                    == float(v["hold_peak_torque_Nm"])
                    == float(v["hold_Nm2s"])
                    == 0
                )
            else:
                assert (
                    not v["motor_peak_all_dark_Nm"]
                    and float(v["hold_peak_torque_Nm"]) > 0
                )
    for mode in ("powered", "fade", "sudden"):
        for pct in (80, 100, 120):
            name = f"{mode}_{pct}"
            a, b = (groups[name + s,] for s in ("_0", "_1"))
            for key in REOPEN_EFFECTS:
                check_pair(a, b, key, stats["paired"][name][key], reduction=False)


def check_end_stops(report):
    rows = data("end_stops", 168)
    for v in rows:
        base = 40978111 if v["phase"] == "end_pilot" else 21378260
        assert int(v["seed"]) == base + 101 * int(v["case"])
        assert v["aligned"] == v["pose_120"]
        flags = [v[f"pose_{s}"] == "True" for s in (30, 60, 90, 120)]
        assert flags == sorted(flags, reverse=True)
        if v["mode"] != "powered":
            assert (
                float(v["motor_peak_all_dark_Nm"])
                == float(v["hold_peak_torque_Nm"])
                == float(v["hold_Nm2s"])
                == 0.0
            )
        native = np.array([float(v[f"native_peak_Nm_{j:02}"]) for j in range(22)])
        assert native.max() == float(v["joint_stop_Nm"])
        for j in range(22):
            peak = float(v[f"local_peak_Nm_{j:02}"])
            ms = int(v[f"local_stop_ms_{j:02}"])
            assert 0 <= peak <= 0.130000001 and bool(peak) == bool(ms)
            if j in (3, 5, 6, 7, 8) or (j != 17 and v["stop"] == "single"):
                assert peak == 0
    for (phase,), records in grouped(rows, "phase").items():
        d = report["end_stops"][phase]
        blocks = grouped(records, "arm")
        for (arm,), group in blocks.items():
            check_endpoints(group, d["arms"][arm], STOP_SIGNALS)
            assert len(group) == (4 if phase == "end_pilot" else 12)
        if phase == "end_pairs":
            for pair in grouped(records, "case", "solver", "mode").values():
                assert len(pair) == 2 and {v["stop"] for v in pair} == {"all", "single"}
                for k in (
                    "seed",
                    "mass",
                    "radius",
                    "wrist",
                    "mu",
                    "initial_sha256",
                    "reference_sha256",
                ):
                    assert pair[0][k] == pair[1][k]
            for k, tests in d["paired"].items():
                a = blocks[k.removesuffix("_all") + "_single",]
                for metric, stats in tests.items():
                    check_pair(a, blocks[k,], metric, stats, reduction=False)


def check_duration(report):
    raw = data("duration", 128)
    limits = data("duration_limits", 512)
    results = report["duration"]
    pair = grouped(raw, "arm")
    assert len(pair) == 8
    for (seed,), batch in grouped(raw, "seed").items():
        assert int(seed) == 40978111 + 101 * int(batch[0]["case"])
        assert len(batch) == 8
        for key in (
            "mass",
            "mu",
            "radius",
            "wrist",
            "initial_sha256",
            "reference_sha256",
        ):
            assert len({v[key] for v in batch}) == 1
    for (arm,), batch in pair.items():
        r = results["arms"][arm]
        assert len(batch) == r["n"] == 16
        for k in ENDPOINTS:
            assert sum(v[k] == "True" for v in batch) == r[k]
        for v in batch:
            if v["mode"] in ("fade", "sudden"):
                assert (
                    float(v["motor_peak_all_dark_Nm"]) == float(v["hold_Nm2s"]) == 0.0
                )
            assert float(v["travel_excess_deg"]) == max(
                float(v[k + "_excess_deg"]) for k in ("close", "hold", "release")
            )
        assert r["travel_excess_deg_events"] == sum(
            float(v["travel_excess_deg"]) > 1e-6 for v in batch
        )
    for name, entry in results["comparisons"].items():
        a, b = name.split("_to_")
        ids = set.intersection(
            *({v["case"] for v in pair[k,] if v["aligned"] == "True"} for k in (a, b))
        )
        assert sorted(ids) == entry["cases"]
        if ids:
            first, second = [[v for v in pair[k,] if v["case"] in ids] for k in (a, b)]
            for k in RESERVE_COSTS:
                check_pair(first, second, k, entry[k])
    refs = {(v["arm"], v["case"]): v for v in raw}
    for tag, group in grouped(limits, "arm", "case").items():
        assert [int(v["second"]) for v in group] == [30, 60, 90, 120]
        r = refs[tag]
        for k in TIME_SIGNALS + ("retained", "aligned"):
            assert group[-1][k] == r[k]
        for k in ("drift_mm", "rotation_deg", "support_peak_N"):
            assert np.all(np.diff([float(v[k]) for v in group]) >= 0)
        for v in group:
            held = (
                float(v["min_normal_N"]) > 1
                and float(v["support_peak_N"]) <= 0.01
                and float(v["drift_mm"]) < 35
            )
            assert held == (v["retained"] == "True")
            assert (
                held and float(v["rotation_deg"]) <= 10 and float(v["drift_mm"]) <= 10
            ) == (v["aligned"] == "True")
            for k, signal in (
                ("first_position_ms", "drift_mm"),
                ("first_orientation_ms", "rotation_deg"),
            ):
                assert (bool(r[k]) and int(r[k]) <= 1000 * int(v["second"])) == (
                    float(v[signal]) > 10
                )
    for (arm, sec), group in grouped(limits, "arm", "second").items():
        r = results["times"][arm + "_" + sec]
        assert len(group) == r["n"] == 16
        for k in TIME_SIGNALS:
            check_stats(group, k, r)
        for k in ("retained", "aligned"):
            assert sum(v[k] == "True" for v in group) == r[k]
        for k, field in (
            ("position_over", "drift_mm"),
            ("orientation_over", "rotation_deg"),
        ):
            assert sum(float(v[field]) > 10 for v in group) == r[k]


def check_margin(report):
    for name, seed0, n in (("margin", 29716532, 128), ("feed", 73256710, 384)):
        feed = name == "feed"
        arms = grouped(data(name, n), "setting")
        results = report["buffer_feed"]["settings"] if feed else report["buffer_motion"]
        assert len(arms) == len(results) == n // 32
        for (setting,), batch in arms.items():
            r = results[setting]
            assert len(batch) == r["n"] == 32
            assert {int(v["seed"]) for v in batch} == {
                seed0 + 101 * i for i in range(32)
            }
            for v in batch:
                assert int(v["seed"]) == seed0 + 101 * int(v["case"])
                assert int(v["axis"]) == 17
                assert int(v["sign"]) == (-1 if setting.endswith("_enter") else 1)
                if feed:
                    pct, on, _ = setting.split("_")
                    assert float(v["factor"]) == int(pct) / 100 and (
                        v["compensate"] == "True"
                    ) == bool(int(on))
                assert (float(v["buffer_peak_Nm"]) > 0) == (v["buffer"] == "True")
                passed = (
                    0.8 <= float(v["amplitude_deg"]) <= 1.2
                    and float(v["last_max_deg"]) <= 0.25
                    and float(v["last_pp_deg"]) <= 0.2
                )
                assert (v["pass"] == "True") == passed
            for k in MARGIN_SIGNALS:
                check_stats(batch, k, r)
            assert sum(v["pass"] == "True" for v in batch) == r["pass"]
            assert sum(int(v["command_clips"]) > 0 for v in batch) == r["clipped"]
            assert (
                sum(float(v["torque_ratio"]) >= 1 - 1e-6 for v in batch)
                == r["saturated"]
            )
        if feed:
            for pair, stats in report["buffer_feed"]["paired"].items():
                pct, move = pair.split("_")
                for k, m in stats.items():
                    check_pair(
                        arms[f"{pct}_0_{move}",],
                        arms[f"{pct}_1_{move}",],
                        k,
                        m,
                        reduction=False,
                    )


def check_common_pulses(report, loaded):
    hands = data("coupling_by_hand", 48)
    for (seed,), batch in grouped(hands, "seed").items():
        assert len(batch) == 4
        groups = {
            name: {v["case"]: v for v in loaded[name,] if v["seed"] == seed}
            for name in SIZED_PULSES
        }
        assert all(len(g) == 44 for g in groups.values())
        same = [
            k
            for k in groups["plain_pad"]
            if all(float(g[k]["target_before_N"]) > 0.1 for g in groups.values())
        ]
        for setup in ("plain", "buffered"):
            for key, a in groups[setup + "_seated"].items():
                b = groups[setup + "_pad"][key]
                assert a["target_before_N"] == b["target_before_N"]
                assert a["buffer_quiet_peak_Nm"] == b["buffer_quiet_peak_Nm"]
        for row in batch:
            group = groups[row["run"]]
            assert int(row["common_n"]) == len(same)
            subset = [group[k] for k in same]
            assert int(row["in_band"]) == sum(
                0.8 <= float(v["actual_deg"]) <= 1.2 for v in subset
            )
            for k in ("peak_other_deg", "raw_peak_other_deg", "delta_object_mm"):
                assert float(row[k]) == np.median([float(v[k]) for v in subset])
            assert float(row["worst_other_deg"]) == max(
                float(v["peak_other_deg"]) for v in subset
            )
            assert float(row["worst_axis_error_deg"]) == max(
                abs(float(v["actual_deg"]) - 1) for v in subset
            )
            assert int(row["all_past_stop"]) == sum(
                float(v["past_stop_deg"]) > 1e-6 for v in group.values()
            )
            assert int(row["all_buffer_active"]) == sum(
                float(v["buffer_peak_Nm"]) > 0 for v in group.values()
            )
            if row["run"].startswith("plain"):
                assert not int(row["all_buffer_active"])
            for v in group.values():
                assert float(v["buffer_peak_Nm"]) <= 0.05285001
                axis = int(v["largest_other_axis"])
                assert FINGERS[axis] != int(v["digit"])
                assert v[f"response_{axis:02}_deg"] == v["peak_other_deg"]
    arms = grouped(hands, "run")
    for name, r in report["coupling_by_hand"].items():
        a, b = name.split("_to_")
        for k, target in r.items():
            check_pair(arms[a,], arms[b,], k, target, reduction=False)


def check_paths(report, loaded):
    rows = data("paths", 196)
    sample = next(
        r
        for r in rows
        if r["roots"] == "both"
        and r["policy"] == "pad"
        and r["case"] == "014_01"
        and r["mode"] == "normal"
    )
    example = data("path_trace", 3904)
    logs = {k: np.array([float(v[k]) for v in example]) for k in example[0]}
    np.testing.assert_array_equal(logs["ms"], np.arange(3904))
    np.testing.assert_array_equal(logs["thumb_ref_deg"], logs["no_load_thumb_ref_deg"])
    for key in (
        "middle_ref_deg",
        "no_load_middle_ref_deg",
        "no_load_middle_deg",
        "no_load_object_mm",
        "no_load_middle_contact_N",
        "no_load_middle_spring_Nm",
        "no_load_middle_motor_Nm",
    ):
        assert not logs[key].any()
    assert abs(logs["middle_deg"]).max() == float(sample["peak_other_deg"])
    assert int(np.argmax(abs(logs["middle_deg"]))) == int(sample["peak_delay_ms"])
    assert logs["object_mm"].max() == float(sample["delta_object_mm"])
    np.testing.assert_allclose(
        logs["thumb_deg"][-250:].mean(),
        float(sample["actual_deg"]),
        rtol=0.0,
        atol=1e-12,
    )
    cases = grouped(rows, "policy", "seed", "roots")
    original = grouped(data("stock_paths", 96), "policy", "seed")
    assert len(original) == 24
    for (policy, seed), stock in original.items():
        assert len(stock) == 4
        reference = cases[policy, seed, "both"]
        assert {v["case"] for v in stock} == {v["case"] for v in reference}
        assert {v["axis"] for v in stock} == {v["axis"] for v in reference}
        assert len({v["before_sha256"] for v in stock}) == 1
        assert len({v["before_force_N"] for v in stock}) == 1
        test = {r["mode"]: r for r in stock}
        assert set(test) == {"normal", "no_digits", "no_load", "neither"}
        for v in stock:
            assert (
                v["roots"] == "both"
                and v["system"] == "stock"
                and v["reserve_pct"] == "50"
            )
            for field in (
                "other_command_deg",
                "spring_Nm",
                "peak_other_passive_Nm",
                "digit_pair_peak_N",
            ):
                assert float(v[field]) == 0.0
        assert test["normal"]["both_retained"] == "True"
        assert float(test["normal"]["peak_other_deg"]) > 0.0
        assert float(test["normal"]["digit_load_peak_N"]) > 0.0
        assert test["normal"]["peak_other_deg"] == test["no_digits"]["peak_other_deg"]
        for mode in ("no_load", "neither"):
            assert not float(test[mode]["peak_other_deg"])
            assert not float(test[mode]["digit_load_peak_N"])
    assert {r["roots"] for r in rows} == {"shared", "both", "plant", "reference"}
    for (policy, seed, roots), batch in cases.items():
        pairing = loaded[("buffered_" + policy,)]
        worst = max(
            (
                r
                for r in pairing
                if r["seed"] == seed and float(r["target_before_N"]) > 0.1
            ),
            key=lambda r: float(r["peak_other_deg"]),
        )
        assert {r["case"] for r in batch} == {worst["case"]}
        assert {r["axis"] for r in batch} == {worst["axis"]}
        assert len({r["before_sha256"] for r in batch}) == 1
        probes = {r["mode"]: r for r in batch}
        assert len(probes) == len(batch)
        for mode, r in probes.items():
            assert float(r["other_command_deg"]) == 0.0
            assert FINGERS[int(r["axis"])] != FINGERS[int(r["largest_other_axis"])]
            assert len(r["before_sha256"]) == 64
            if mode in ("no_digits", "neither"):
                assert float(r["digit_pair_peak_N"]) == 0.0
            if mode in ("no_load", "neither"):
                assert float(r["digit_load_peak_N"]) == 0.0
        if roots in ("plant", "reference"):
            assert set(probes) == {"neither"}
            assert (policy, worst["case"]) in (("seated", "010_09"), ("pad", "016_18"))
            continue
        assert set(probes) == {"normal", "no_load", "no_digits", "neither"}
        assert (
            probes["normal"]["peak_other_deg"] == probes["no_digits"]["peak_other_deg"]
        )
        assert float(probes["normal"]["digit_pair_peak_N"]) == 0
        if roots == "both":
            for mode in ("no_load", "neither"):
                for key in (
                    "peak_other_deg",
                    "peak_other_feed_Nm",
                    "first_other_bias_Nm",
                ):
                    assert float(probes[mode][key]) == 0.0
                for key in (
                    "peak_other_torque_Nm",
                    "peak_other_velocity_rad_s",
                    "peak_other_passive_Nm",
                ):
                    assert float(probes[mode][key]) < 1e-13
        if roots == "shared":
            for key in (
                "peak_other_deg",
                "delta_object_mm",
                "actual_deg",
                "peak_other_torque_Nm",
            ):
                np.testing.assert_allclose(
                    float(probes["normal"][key]),
                    float(worst[key]),
                    rtol=0.0,
                    atol=1e-10,
                )
    for (roots, mode), batch in grouped(rows, "roots", "mode").items():
        s = report["paths"][roots][mode]
        assert s["n"] == len(batch) == (24 if roots in ("shared", "both") else 2)
        assert s["retained"] == sum(r["both_retained"] == "True" for r in batch)
        assert s["exact"] == sum(float(r["peak_other_deg"]) == 0.0 for r in batch)
        for k in (
            "peak_other_deg",
            "delta_object_mm",
            "digit_pair_peak_N",
            "digit_load_peak_N",
            "peak_other_torque_Nm",
            "peak_other_feed_Nm",
        ):
            check_stats(batch, k, s)


def check_digits(report):
    read_weights()
    with np.load(WEIGHTS, allow_pickle=False) as m:
        training = set(m["seeds"])
    assert len(training) == 8
    free = grouped(data("isolation", 1408), "run")
    for (name,), items in free.items():
        assert len({(v["seed"], v["axis"]) for v in items}) == 352
        for v in items:
            assert int(v["digit"]) == FINGERS[int(v["axis"])]
        for k, summary in report["exercises"][name]["isolate"]["pulse"].items():
            check_stats(
                items,
                k,
                {k: dict(zip(("min", "median", "p95", "max"), summary, strict=True))},
            )
    loaded = grouped(data("coupling", 128 + 5 * 176 + 7 * 528), "run")
    check_common_pulses(report, loaded)
    check_paths(report, loaded)
    for (name,), items in loaded.items():
        s = report["coupling"][name]
        assert len(items) == s["n"] and len({v["case"] for v in items}) == len(items)
        check_stats(items, "peak_other_deg", s)
        for row in items:
            axis = int(row["axis"])
            assert FINGERS[axis] == int(row["digit"])
            peak = max(
                float(row[f"response_{j:02}_deg"])
                for j in range(22)
                if FINGERS[axis] != FINGERS[j]
            )
            assert peak == float(row["peak_other_deg"])
            assert float(row["helper_deg"]) <= 2.50001
        if not name.startswith("unseen_") and name not in SIZED_PULSES:
            continue
        assert len(items) == 528
        assert not training.intersection(int(v["seed"]) for v in items)
        for block in grouped(items, "seed", "axis").values():
            assert len(block) == 2 and {float(v["sign"]) for v in block} == {-1.0, 1.0}
            assert block[0]["target_before_N"] == block[1]["target_before_N"]
        for contact, part in ((True, "contact"), (False, "idle")):
            subset = [
                v for v in items if (float(v["target_before_N"]) > 0.1) == contact
            ]
            assert len(subset) == s[part]["n"]
            check_stats(subset, "peak_other_deg", s[part])
            check_stats(subset, "raw_peak_other_deg", s[part])
            check_stats(subset, "helper_deg", s[part])
            assert (
                sum(0.8 <= float(v["actual_deg"]) <= 1.2 for v in subset)
                == s[part]["response_between_0.8_and_1.2_deg"]
            )
            assert (
                sum(v["both_retained"] == "True" for v in subset) == s[part]["retained"]
            )


def check_cycles(report):
    phases = grouped(data("cycle", 1568), "run", "group", "policy")
    for labels, rows in phases.items():
        s = report["cycles"]["/".join(labels)]
        assert len(rows) == s["n"] and all(
            not float(v["motor_peak_all_dark_Nm"]) for v in rows
        )
        for k in ("closing", "dark", "enable", "stroke"):
            assert (
                sum(float(v[k + "_peak_N"]) > 0.1 for v in rows) == s[k + "_over_0.1N"]
            )
        check_stats(rows, "reopen_all_max_abs_deg", s)
        check_stats(rows, "stroke_rms_22_deg", s)


def check_bench(report):
    bench = grouped(data("bench", 288), "model")
    for (name,), items in bench.items():
        assert len({(r["unit"], r["axis"]) for r in items}) == 96
        check_stats(items, "rms_mNm", report["bench"][name]["held_out"])
    for (name,), items in grouped(data("calibrated", 768), "model").items():
        s = report["bench"][name]
        assert len(items) == 192
        assert sum(r["pass"] == "True" for r in items) == s["accepted"]
        check_stats(items, RMS, s)
        for unit, m in enumerate(s["per_hand_rms_median_deg"]):
            batch = [float(v[RMS]) for v in items if int(v["unit"]) == unit]
            assert len(batch) == 32 and np.isclose(np.median(batch), m)


def check_replays(report):
    rows = data("replays", 24)
    summary = report["replays"]
    assert len({v["sha256"] for v in rows}) == summary["units"] == 6
    assert len({v["unit"] for v in rows}) == 6
    for unit in grouped(rows, "unit").values():
        assert len({v["sha256"] for v in unit}) == 1
        assert {v["test"] for v in unit} == {
            "extend",
            "reverse",
            "extend_balanced",
            "reverse_balanced",
        }
    assert sum(int(v["samples"]) for v in rows) == summary["total_samples"]
    assert sum(int(v["over_2ms"]) for v in rows) == summary["over_2ms"]
    for v in rows:
        assert int(v["samples"]) == int(v["ticks"]) * int(v["repeats"])
        assert max(float(v["max_abs_rad"]), float(v["max_abs_Nm"])) <= 1e-9
    for k in ("max_abs_rad", "max_abs_Nm", "max_us", "bytes"):
        check_stats(rows, k, summary)


def main():
    if not __debug__:
        raise SystemExit("Disable Python optimization for these checks")
    report = json.loads((BASE / "summary.json").read_text())
    for fn in (
        check_tracking,
        check_cross,
        check_mixed,
        check_mixed_load,
        check_restore,
        check_restore_trace,
        check_curves,
        check_digits,
        check_bench,
        check_cycles,
        check_holds,
        check_release,
        check_reserve,
        check_clearance,
        check_buffer,
        check_margin,
        check_duration,
        check_end_stops,
        check_reopen,
        check_terminal,
        check_replays,
    ):
        fn(report)
        print(fn.__name__, "ok")


if __name__ == "__main__":
    main()
