"""Offline comparisons for already-computed frozen desk readouts.

The complete logs can include placements without a spin or with no saved
sensor stream. A missing archive is unknown, never a rejected prediction.
"""

from functools import cache

import numpy as np
from desk_segments import END, decision, grade
from desk_signals import CLOCK, capture_name, sample_path
from observer import LEADS, STEP, TIME

FIELDS = ("mass_g", "offset_mm", "friction")
TIMES = (240, 720)
HEADS = ("sensor", "memory")
RULES = ("recorded", "old_angles", "rgb", "fusion")


def rounded(value):
    return round(float(value), 6) if np.isfinite(value) else None


@cache
def score_model():
    from pick_world import build

    return build()


def labels(folder, rows, packets):
    """Only this scoring step sees simulator poses, after the replay."""
    out = []
    raw_serial = -1
    for p in packets:
        row = rows[p.serial]
        s = p.spin
        target = row["spin"][s.index]
        file = sample_path(folder, p.serial, s)
        if file.exists():
            with np.load(file) as z:
                assert bool(z["truth_pass"]) == target["success"]
                np.testing.assert_allclose(
                    z["truth_z"], np.asarray(row["case"]["z"]) * [1, p.order, 1]
                )
                pose = z["truth_pose"][:, :6]
        else:
            from pass_judge import views

            if p.serial != raw_serial:
                raw_serial = p.serial
                with np.load(folder / capture_name(row["case"])) as z:
                    q = z["q"]
            x, axis, _, _ = views(
                score_model(), q[s.start : s.end + 1], s.event["side"], p.order
            )
            pose = np.column_stack([x, axis])
        assert pose.shape == (END + 1, 6)
        np.testing.assert_allclose(
            pose[[0, -1]], [target["start"], target["end"]], atol=1e-5, rtol=1e-6
        )
        out.append(pose[STEP::STEP])
    return np.stack(out)


def template(row, mode, series, present):
    complete = sum(int(s.complete) for s in series)
    if not series:
        status = "no_spin"
    elif not complete:
        status = "incomplete"
    elif not present:
        status = "not_saved"
    elif complete < len(series):
        status = "truncated"
    else:
        status = "available"
    case = row["case"]
    assert case["sign"] * case["z"][1] > 0
    return {
        "mode": mode,
        "id": row["id"],
        "group": case["group"],
        "pair": case["pair"],
        "sign": case["sign"],
        "true_mm": rounded(case["z"][1]),
        "status": status,
        "spins": len(series),
        "saved": len(present),
        "resets": sum(int(s.first) for s in series),
        "probe_missing": int(
            bool(series) and series[0].complete and series[0].event["probe_valid"] < 2
        ),
        "early_end": int(row["sensor_stop"] and len(series) < 3),
        "verified_at_least_once": int(
            any(all(grade(row, s)) for s in series if s.complete)
        ),
    }


def per_placement(mode, row, series, indices, packets, r):
    record = template(row, mode, series, indices)
    truth = np.asarray(row["case"]["z"])
    assert not indices or [packets[i].spin for i in indices] == [
        s for s in series if s.complete
    ]
    no_archive = record["status"] == "not_saved"
    order = np.asarray([packets[i].order for i in indices], dtype=np.int8)
    if indices:
        record["views"] = int(r.y["valid"][indices].sum())
    else:
        record["views"] = None
    for rule in RULES:

        def permit(i, rule=rule):
            if rule == "recorded":
                e = packets[i].spin.event
                return e["retained"] and e["forecast"]["approved"]
            return bool(r.stop[rule][i])

        stop = next((packets[i].spin.index for i in indices if permit(i)), None)
        fields = decision(row, series, stop)
        for key, value in fields.items():
            record[f"{rule}_{key}"] = None if no_archive else value
    for head in HEADS:
        if indices:
            direction = r.sign if head == "sensor" else r.report
            reports = direction[indices] * order[:, None]
            emitted = np.argwhere(reports)
        else:
            emitted = []
        called = bool(len(emitted))
        record[head + "_ever"] = None if no_archive else int(called)
        record[head + "_wrong"] = (
            None if no_archive else int(called and np.any(reports * truth[1] < 0))
        )
        record[head + "_reversed"] = (
            None if no_archive else int(called and reports.min() < 0 < reports.max())
        )
        if called:
            k, t = emitted[0]
            first = packets[indices[k]].spin
            record[head + "_first_ms"] = int(first.start - series[0].start + CLOCK[t])
            record[head + "_first_wrong"] = int(reports[k, t] * truth[1] < 0)
        else:
            record[head + "_first_ms"] = None
            record[head + "_first_wrong"] = None
        for t in TIMES:
            # Count every later tick in that grip, including all repeat turns.
            # A new handover restarts the local display clock.
            if indices:
                since = np.stack([CLOCK + packets[i].spin.turn * END for i in indices])
                later = reports[since >= t]
            record[f"{head}_{t}_onward"] = (
                None if no_archive else int(called and later.any())
            )
            record[f"{head}_{t}_onward_wrong"] = (
                None if no_archive else int(called and (later * truth[1] < 0).any())
            )
            sign = int(reports[0, t // STEP]) if indices else 0
            record[f"{head}_{t}_sign"] = None if no_archive else sign
    for t in TIMES:
        j = t // STEP
        x = indices[0] if indices else None
        for k, key in enumerate(FIELDS):
            if x is None:
                observed = np.nan
            else:
                observed = r.values[x, j, k]
            known = np.isfinite(observed)
            sign = order[0] if known and k == 1 else 1
            record[f"{t}_{key}"] = rounded(observed * sign)
            record[f"{t}_{key}_ae"] = rounded(abs(observed * sign - truth[k]))
            actor = packets[x].d[int(t >= 720), k] if known else np.nan
            record[f"{t}_{key}_actor_ae"] = rounded(abs(actor * sign - truth[k]))
    return record


def placements(folder, rows, spins, packets, r):
    positions = [[] for _ in rows]
    for i, p in enumerate(packets):
        positions[p.serial].append(i)
    fields = []
    for row, series, indices in zip(rows, spins, positions, strict=True):
        fields.append(per_placement(folder.name, row, series, indices, packets, r))
    return fields


def errors(pred, target):
    dist = np.linalg.norm(pred[..., :3] - target[..., :3], axis=-1)
    angle = np.degrees(
        np.arccos(np.clip((pred[..., 3:6] * target[..., 3:6]).sum(-1), -1, 1))
    )
    return dist, angle


def pose_scores(packets, r, target):
    """Use future truth at exactly h. A reversal refers to a directed axis."""
    ids = np.array([p.serial for p in packets])

    def cases(mask):
        return int(np.unique(ids[np.any(mask, 1)]).size)

    def quantiles(x):
        return [rounded(x.mean()), rounded(np.quantile(x, 0.9))] if x.size else None

    result = {}
    reversals = []
    for j, h in enumerate(LEADS):
        result[h] = {}
        for stage, lo, hi in (
            ("settle", 0, 240),
            ("motion", 240, 2640),
            ("brake", 2640, END),
        ):
            window = (CLOCK >= lo) & (CLOCK + h <= hi)
            label = target[:, TIME[window] + h // STEP - 1]
            prediction = r.y["pose"][:, window, j, :]
            distance, deg = errors(prediction, label)
            issued = r.lead_ok[:, window, j]
            width = r.y["width"][:, window, j]
            age = r.y["age"][:, window]
            near = np.linalg.norm(label[..., :3] - [3, -24, 140], axis=-1) < 104
            flip = deg > 90
            fail = issued & flip
            for x, y in np.argwhere(fail):
                p = packets[x]
                reversals.append(
                    {
                        "id": p.serial,
                        "round": p.spin.index + 1,
                        "segment": p.spin.segment + 1,
                        "stage": stage,
                        "t_ms": int(CLOCK[window][y]),
                        "lead_ms": h,
                        "age_ms": int(age[x, y]),
                        "angle_deg": rounded(deg[x, y]),
                        "width_deg": rounded(width[x, y, 1]),
                        "near": bool(near[x, y]),
                    }
                )
            entry = {
                "available": int(issued.size),
                "reported": int(issued.sum()),
                "cases": cases(issued),
                "unfiltered_flips": int(flip.sum()),
                "unfiltered_flip_cases": cases(flip),
                "flips": int(fail.sum()),
                "flip_cases": cases(fail),
                "away": int((issued & ~near).sum()),
                "away_flips": int((fail & ~near).sum()),
                "age_140_plus": int((issued & (age >= 140)).sum()),
                "age_140_plus_flips": int((fail & (age >= 140)).sum()),
                "mm_mean_p90": quantiles(distance[issued]),
                "deg_mean_p90": quantiles(deg[issued]),
                "within_width": (
                    [
                        rounded((distance[issued] <= width[..., 0][issued]).mean()),
                        rounded((deg[issued] <= width[..., 1][issued]).mean()),
                    ]
                    if issued.any()
                    else None
                ),
            }
            if h == 20:
                old_mm, old_axis = errors(r.old[:, window, :6], label)
                entry["old_same_ticks"] = {
                    "flips": int(((old_axis > 90) & issued).sum()),
                    "flip_cases": cases((old_axis > 90) & issued),
                    "mm_mean_p90": quantiles(old_mm[issued]),
                    "deg_mean_p90": quantiles(old_axis[issued]),
                }
            result[h][stage] = entry
    return result, reversals


def direction_failures(rows, packets, r):
    """Retain the first and last offending ticks and all affected turns."""
    records = []
    for i, packet in enumerate(packets):
        truth = rows[packet.serial]["case"]["z"][1]
        for name, calls, prediction in (
            ("sensor", r.sign, r.y["properties"][..., 0]),
            ("memory", r.report, r.values[..., 1]),
        ):
            bad = np.flatnonzero(calls[i] * packet.order * truth < 0)
            if not len(bad):
                continue
            groups = np.split(bad, np.flatnonzero(np.diff(bad) > 1) + 1)
            s = packet.spin
            first = bad[0]
            records.append(
                {
                    "head": name,
                    "id": packet.serial,
                    "segment": s.segment + 1,
                    "round": s.index + 1,
                    "within_segment": s.turn + 1,
                    "order": packet.order,
                    "true_mm": rounded(truth),
                    "first_mm": rounded(prediction[i, first] * packet.order),
                    "first_age_ms": int(r.y["age"][i, first]),
                    "wrong_ticks": len(bad),
                    "intervals_ms_inclusive": [
                        [int(CLOCK[block[0]]), int(CLOCK[block[-1]])]
                        for block in groups
                    ],
                }
            )
    return records
