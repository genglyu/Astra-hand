"""Read the complete desk event logs, including cases with no rotation episode.

Probe and 720 ms columns are actor estimates, never a substitute for the
streaming visual observer. The latter is run separately on recorded signals.
"""

import argparse
import itertools

import numpy as np
from desk_segments import (
    OUT,
    Pairs,
    actor_reading,
    count_decisions,
    csv_rows,
    decision,
    digest,
    dump,
    paths,
    sign_of,
    split,
    validate,
)


def event_features(section):
    readings = actor_reading(section)
    return {
        "start": readings[0],
        "revision": readings[1],
        "signs": [sign_of(s) for s in readings],
    }


def signature(row, proto, mode):
    spins = split(row["events"], row["elapsed_ms"])
    assert len(spins) == len(row["spin"]) <= 3
    # Entries below are controller-side data. No comparison with physical
    # labels is made until the estimates and approvals have been determined.
    recorded = [s for s in spins if s.complete]
    fresh = [s for s in recorded if s.first]
    features = [event_features(s) for s in fresh]
    old = next(
        (
            s.index
            for s in recorded
            if s.event["retained"] and s.event["forecast"]["approved"]
        ),
        None,
    )
    # The unchanged property rule requires all three offset sources >=2 mm
    # with one sign. A missing or very small initial estimate blocks that
    # grip even on later turns. This gives a bound, not a predicted readout.
    blocked = [abs(s.event["before"][1]) < 2 for s in fresh]
    late = [abs(s.event["after"][1]) >= 6 for s in fresh]
    z = row["case"]["z"]
    direction = int(np.sign(z[1]))
    i = row["id"]
    old_grade = decision(row, spins, old)
    if proto["stop_on_confidence"]:
        assert bool(old_grade["round"]) == row["sensor_stop"]
        assert bool(old_grade["confirmed"]) == row["confirmed_success"]
        if old is not None:
            assert old == len(spins) - 1
    else:
        assert not row["sensor_stop"]
    audit = row.get("landing_audit")
    if audit is not None:
        assert audit["prefix_ms"] == (
            row["elapsed_ms"] if old is None else spins[old].end
        )
    dropped = [] if audit is None else audit["drops_ms"]
    verified = [] if audit is None else audit["verified_holds_ms"]
    recovered = any(b > a for a in dropped for b in verified)
    # Retention and probe events define online history. Only after scoring,
    # audit any undetected physical return within a repeated sensor chain.
    hidden_drop = sum(
        any(spins[s.index - s.turn].start < t <= s.start for t in dropped)
        for s in recorded
        if not s.first
    )
    if "grip_delta_mm_deg" in proto:
        delta = proto["grip_delta_mm_deg"][i // 2]
    else:
        delta = [0.0] * 5
    fields = {
        "mode": mode,
        "id": i,
        "group": row["case"]["group"],
        "pair": row["case"]["pair"],
        "sign": row["case"]["sign"],
        "offset_mm": round(z[1], 6),
        "delta_3d_mm": round(float(np.linalg.norm(delta[:3])), 6),
        "delta_yz_deg": round(float(np.linalg.norm(delta[3:])), 6),
        "spins": len(spins),
        "complete": len(recorded),
        "segments": len(fresh),
        "placements_again": row["regrips"],
        "more_than_one_handover": int(len(fresh) > 1),
        "axis_frame_changed": int(
            any(
                a.event["direction"] != b.event["direction"]
                for a, b in itertools.pairwise(fresh)
            )
        ),
        "hand_changed": int(
            any(
                a.event["side"] != b.event["side"] for a, b in itertools.pairwise(fresh)
            )
        ),
        "empty_probe": sum(s.event["probe_valid"] < 2 for s in fresh),
        "empty_then_strong": sum(
            s.event["probe_valid"] < 2 and use
            for s, use in zip(fresh, late, strict=True)
        ),
        "blocked_segments": sum(blocked),
        "all_segments_blocked": int(bool(fresh) and all(blocked)),
        "blocked_but_strong_revision": int(bool(fresh) and all(blocked) and any(late)),
        "blank_round": sum(s.event["forecast"]["readable"] == 0 for s in recorded),
        "held": int(row["held"]),
        "transferred": int(row["transferred"]),
        "safe": int(row["safe"]),
        "success": int(row["success"]),
        "sensor_stop": int(row["sensor_stop"]),
        "early_stop": int(row["sensor_stop"] and len(spins) < 3),
        "prior_call_round": old_grade["round"],
        "prior_wrong_local": old_grade["wrong_local"],
        "prior_invalid_prefix": old_grade["prior_invalid"],
        "prior_both_invalid": old_grade["both_invalid"],
        "prior_confirmed": old_grade["confirmed"],
        "first_claim_end_ms": 0 if old is None else spins[old].end,
        "drops": len(dropped) if audit is not None else None,
        "recovered": int(recovered) if audit is not None else None,
        "repeats_after_unseen_drop": hidden_drop if audit is not None else None,
        "reason": row["reason"],
    }
    for k, field in enumerate(("start", "revision")):
        calls = [f["signs"][k] for f in features]
        first = calls[0] if calls else 0
        ok = bool(features and features[0][field][1])
        first_est = features[0][field][0] if ok else None
        fields.update(
            {
                f"{field}_valid": int(ok),
                f"{field}_offset_mm": round(float(first_est[1]), 6) if ok else None,
                f"{field}_sign": first,
                f"{field}_first_wrong": int(first != 0 and first != direction),
                f"{field}_raw_wrong": int(ok and first_est[1] * direction < 0),
                f"{field}_ever": int(any(calls)),
                f"{field}_ever_wrong": int(
                    any(s != 0 and s != direction for s in calls)
                ),
            }
        )
        for j, key in enumerate(("mass", "offset", "friction")):
            fields[f"{field}_{key}_ae"] = (
                round(float(abs(first_est[j] - z[j])), 7) if ok else None
            )
    trail = []
    for segment, feat in zip(fresh, features, strict=True):
        e = segment.event
        trail.append(
            {
                "mode": mode,
                "id": i,
                "group": row["case"]["group"],
                "pair": row["case"]["pair"],
                "sign": row["case"]["sign"],
                "segment": segment.segment + 1,
                "round": segment.index + 1,
                "receiving_hand": ("right", "left")[e["side"]],
                "axis_order": e["direction"],
                "start_ms": segment.start,
                "probe_valid": e["probe_valid"],
                "initial_mm": round(float(feat["start"][0][1]), 6),
                "initial_sign": feat["signs"][0],
                "at720_mm": round(float(feat["revision"][0][1]), 6),
                "at720_sign": feat["signs"][1],
                "true_mm": round(z[1], 6),
            }
        )
    return fields, old_grade, trail


def summary(pairs, fields, mask):
    select = np.asarray(mask, bool)

    def col(key):
        return np.asarray([f[key] for f in fields], float)

    def count(key):
        return int(np.nansum(col(key)[select]))

    totals = {
        k: count(k)
        for k in (
            "spins",
            "complete",
            "segments",
            "more_than_one_handover",
            "axis_frame_changed",
            "hand_changed",
            "empty_probe",
            "empty_then_strong",
            "blocked_segments",
            "all_segments_blocked",
            "blocked_but_strong_revision",
            "blank_round",
            "transferred",
            "safe",
            "success",
            "sensor_stop",
            "early_stop",
            "prior_wrong_local",
            "prior_invalid_prefix",
            "prior_both_invalid",
            "prior_confirmed",
        )
    }
    totals["memory_max_reportable"] = int(
        ((col("segments") > 0) & (col("all_segments_blocked") == 0) & select).sum()
    )
    if fields[0]["drops"] is not None:
        totals["dropped"] = int(((col("drops") > 0) & select).sum())
        totals["recovered"] = count("recovered")
        totals["repeats_after_unseen_drop"] = count("repeats_after_unseen_drop")
    totals.update(
        {
            "placements": int(select.sum()),
            "pairs": int(select[pairs.pairs].all(1).sum()),
            "no_spin": int(((col("spins") == 0) & select).sum()),
            "uncompleted": count("spins") - count("complete"),
            "set_down": int(((col("placements_again") > 0) & select).sum()),
            "prior_called": int(((col("prior_call_round") > 0) & select).sum()),
        }
    )
    for label in ("start", "revision"):
        signs = col(label + "_sign")
        wrong = col(label + "_first_wrong").astype(bool)
        active = select & (signs != 0)
        valid = select & (col(label + "_valid") > 0)
        totals[label] = {
            "valid_values": int(valid.sum()),
            "raw_wrong": count(label + "_raw_wrong"),
            "first_reported": int(active.sum()),
            "first_silent": int((select & ~active).sum()),
            "first_wrong": int((wrong & select).sum()),
            "both_correct": int((active & ~wrong)[pairs.pairs].all(1).sum()),
            "ever_reported": count(label + "_ever"),
            "ever_wrong": count(label + "_ever_wrong"),
            "mae": [
                round(float(col(f"{label}_{p}_ae")[valid].mean()), 5)
                for p in ("mass", "offset", "friction")
            ]
            if valid.any()
            else None,
        }
    a, b = col("start_sign"), col("revision_sign")
    truth = np.sign(col("offset_mm"))
    both = select & (a != 0) & (b != 0)
    totals["jointly_reported"] = int(both.sum())
    totals["corrected_sign"] = int((both & (a != truth) & (b == truth)).sum())
    totals["new_wrong_sign"] = int((both & (a == truth) & (b != truth)).sum())
    totals["lost_report"] = int((select & (a != 0) & (b == 0)).sum())
    totals["gained_report"] = int((select & (a == 0) & (b != 0)).sum())
    if select.all():
        common = (col("start_valid") > 0) & (col("revision_valid") > 0)
        totals["same_inputs"] = {
            "valid_at_both": int(common.sum()),
            "wrong_raw_before": int(col("start_raw_wrong")[common].sum()),
            "wrong_raw_after": int(col("revision_raw_wrong")[common].sum()),
            "coverage_delta_pp": pairs.delta(a != 0, b != 0),
            "mae_change": [
                pairs.delta(col(f"start_{k}_ae"), col(f"revision_{k}_ae"), common, 1)
                for k in ("mass", "offset", "friction")
            ],
        }
    return totals


def compare(pairs, first, second):
    assert len(first) == len(second) == pairs.n

    def col(rows, key):
        return np.asarray([r[key] for r in rows], float)

    output = {}
    for key in (
        "success",
        "prior_confirmed",
        "prior_wrong_local",
        "start_first_wrong",
        "revision_first_wrong",
        "start_ever_wrong",
        "revision_ever_wrong",
    ):
        a, b = col(first, key), col(second, key)
        output[key + "_pp"] = pairs.delta(a, b)
    for name in ("start", "revision"):
        a, b = col(first, name + "_sign"), col(second, name + "_sign")
        truth = np.sign(col(first, "offset_mm"))
        shared = (a != 0) & (b != 0)
        valid = (col(first, name + "_valid") != 0) & (col(second, name + "_valid") != 0)
        output[name] = {
            "both_valid": int(valid.sum()),
            "both_valid_wrong_before": int(
                col(first, name + "_raw_wrong")[valid].sum()
            ),
            "both_valid_wrong_after": int(
                col(second, name + "_raw_wrong")[valid].sum()
            ),
            "raw_error_delta_pp": pairs.delta(
                col(first, name + "_raw_wrong"), col(second, name + "_raw_wrong"), valid
            ),
            "both_reported": int(shared.sum()),
            "before_only": int(((a != 0) & (b == 0)).sum()),
            "after_only": int(((a == 0) & (b != 0)).sum()),
            "correct_to_wrong": int((shared & (a == truth) & (b != truth)).sum()),
            "wrong_to_correct": int((shared & (a != truth) & (b == truth)).sum()),
            "coverage_delta_pp": pairs.delta(a != 0, b != 0),
            "mae_delta": [
                pairs.delta(
                    col(first, f"{name}_{k}_ae"),
                    col(second, f"{name}_{k}_ae"),
                    valid,
                    1,
                )
                for k in ("mass", "offset", "friction")
            ],
        }
    return output


def run(scope):
    result = {}
    files = paths(scope)
    details = []
    segments = []
    grouped = []
    reference = None
    for folder in files:
        mode = folder.name
        proto, rows = validate(folder, scope)
        if reference is None:
            reference = proto["cases"]
        else:
            assert reference == proto["cases"]
        pairs = Pairs(rows)
        cases = []
        calls = []
        for row in rows:
            case, approval, history = signature(row, proto, mode)
            cases.append(case)
            calls.append(approval)
            segments.extend(history)
        details.extend(cases)
        grouped.append(cases)
        mask = np.ones(len(rows), bool)
        entry = {
            "protocol_sha256": digest(folder / "protocol.json"),
            "results_sha256": digest(folder / "results.jsonl"),
            "raw_archives": len(list(folder.glob("*.npz"))),
            "sensor_samples": len(list((folder / "samples").glob("*.npz"))),
            "logged_decisions": count_decisions(calls),
            "all": summary(pairs, cases, mask),
            "group": {
                g: summary(pairs, cases, pairs.group == g)
                for g in dict.fromkeys(pairs.group.tolist())
            },
        }
        result[mode] = entry
        one = entry["all"]
        print(
            scope,
            mode,
            one["placements"],
            one["spins"],
            one["segments"],
            one["start"],
            one["revision"],
            entry["logged_decisions"],
            flush=True,
        )
    if len(files) == 2:
        result["paired"] = compare(pairs, *grouped)
    dump(OUT / (scope + "_events.json"), result)
    csv_rows(OUT / (scope + "_events.csv"), details)
    csv_rows(OUT / (scope + "_segments.csv"), segments)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "scope", choices=("grips", "corners", "sweep", "mesa_sweep", "mesa_grips")
    )
    run(p.parse_args().scope)
