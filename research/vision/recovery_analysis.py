"""Audit the preregistered, passive supplement. No new decisions feed the actor."""

import argparse
import json
from collections import Counter
from copy import copy

import numpy as np
from desk_readout import collect, predict
from desk_segments import (
    HERE,
    ORIGINAL,
    OUT,
    Pairs,
    csv_rows,
    digest,
    dump,
    paths,
    validate,
)
from desk_signals import CLOCK, PHOTOS, sample_path
from monitor import load
from recovery import RESPONSE_EXPOSURES, REVISION, supplement

OUTPUT = OUT.parent / "recovery"
HEADS = ("original", "combined", "supplement")


def independence(protocol):
    def key(case):
        return (*case["xy"], case["yaw"], case["roll"], case["height"])

    new = {key(c) for c in protocol["cases"]}
    assert len(new) == 48
    checked = {}
    for path in sorted(ORIGINAL.glob("**/protocol.json")):
        cfg = json.loads(path.read_text())
        c = cfg.get("cases")
        if (
            not c
            or not isinstance(c[0], dict)
            or not all(k in c[0] for k in ("xy", "yaw", "roll", "height"))
        ):
            continue
        old = {key(item) for item in c}
        assert not new & old
        checked[str(path.parent.relative_to(ORIGINAL))] = len(old)
    return checked


def verify_exposures(packets, base, provisional, traces):
    from pen_response import FRAMES

    assert (-20, *FRAMES[1:]) == RESPONSE_EXPOSURES and FRAMES[0] == 0
    for j, (p, rule) in enumerate(zip(packets, traces, strict=True)):
        if rule.trigger is None:
            assert not provisional[j].any()
            continue
        t = rule.trigger
        assert p.spin.first and rule.weak and rule.ever_armed
        assert 840 <= t <= 3340 and t % 40 == 0
        assert rule.proof == (t - 100, t - 60, t - 20) and min(rule.proof) > REVISION
        assert rule.revision_count >= 5
        indices = np.asarray([(s + 20) // 20 for s in rule.proof])
        assert base.y["valid"][j, indices].all()
        assert np.all(base.y["age"][j, indices] == 20)
        assert np.all(base.sign[j, indices] == provisional[j, t // 20])
        assert not provisional[j, : t // 20].any()
        assert np.sign(p.d[1, 1]) == provisional[j, t // 20]


def mask_controls(packets, base):
    late = []
    for p in packets:
        clone = copy(p)
        clone.images = p.images.copy()
        clone.images[PHOTOS > REVISION] = np.nan
        late.append(clone)
    assets = load(dual=True)
    changed = predict(late, assets)
    # All turns are masked. Memory in a repeat legitimately depends on the
    # preceding masked turn. Only a fresh grip has identical prior history.
    first = np.asarray([p.spin.first for p in packets])
    for name in ("report", "sign", "values", "lead_ok"):
        same_history = first if name in ("report", "values") else slice(None)
        np.testing.assert_array_equal(
            getattr(base, name)[same_history, :37],
            getattr(changed, name)[same_history, :37],
        )
    _, before_mask, original_traces = supplement(packets, base)
    assert not before_mask[:, :37].any()
    _, after, trace = supplement(late, changed)
    assert [x.ever_armed for x in trace] == [x.ever_armed for x in original_traces]
    _, blank, blocked = supplement(packets, predict(packets, assets, blind=True))
    assert not (after.any() or blank.any())
    return {
        "tested_rounds": len(packets),
        "late_only_mask_triggers": sum(x.trigger is not None for x in trace),
        "all_missing_triggers": sum(x.trigger is not None for x in blocked),
    }


def outcome(calls, truth):
    good = calls == truth
    bad = calls == -truth
    nz = calls[calls != 0]
    longest = 0
    for row in bad:
        d = np.diff(np.r_[0, row.astype(int), 0])
        longest = max(
            longest, int((np.flatnonzero(d < 0) - np.flatnonzero(d > 0)).max(initial=0))
        )
    return {
        "issued": int(bool(len(nz))),
        "wrong": int(bad.any()),
        "first_wrong": int(bool(len(nz)) and nz[0] != truth),
        "last_wrong": int(bool(len(nz)) and nz[-1] != truth),
        "ticks": int(good.sum() + bad.sum()),
        "wrong_ticks": int(bad.sum()),
        "longest_wrong": longest,
    }


def per_case(mode, row, series, indices, packets, calls, traces):
    z = row["case"]
    assert z["sign"] * z["z"][1] > 0
    missing = not indices and any(s.complete for s in series)
    orders = np.array([packets[i].order for i in indices], int)[:, None]
    fields = {
        "mode": mode,
        "id": row["id"],
        "group": z["group"],
        "pair": z["pair"],
        "sign": z["sign"],
        "offset_mm": round(z["z"][1], 6),
        "spins": len(series),
        "saved": len(indices),
        "not_saved": int(missing),
        "early": int(row["sensor_stop"] and len(series) < 3),
        "weak": int(any(traces[i].weak for i in indices)),
        "armed": int(any(traces[i].ever_armed for i in indices)),
    }
    trigger = next((traces[i] for i in indices if traces[i].trigger is not None), None)
    fields["delay_ms"] = trigger.trigger - REVISION if trigger else None
    fields["first_exposures_ms"] = (
        "|".join(map(str, trigger.proof)) if trigger else None
    )
    for head, raw in zip(HEADS, calls, strict=True):
        data = outcome(raw[indices] * orders, z["sign"])
        fields.update(
            {
                head + "_" + key: None if missing else value
                for key, value in data.items()
            }
        )
    if not missing:
        assert bool(trigger) == bool(fields["supplement_issued"])
        assert fields["combined_issued"] >= fields["original_issued"]
    return fields


def rounds(mode, packets, traces):
    result = []
    for p, x in zip(packets, traces, strict=True):
        result.append(
            {
                "mode": mode,
                "id": p.serial,
                "round": p.spin.index + 1,
                "grip": p.spin.segment + 1,
                "turn_in_grip": p.spin.turn + 1,
                "probe_valid": x.probe_valid if p.spin.first else None,
                "weak": int(x.weak),
                "revision_frames_if_weak": x.revision_count if x.weak else None,
                "armed": int(x.ever_armed),
                "longest_chain": x.longest,
                "reset_count": x.restarts,
                "trigger_ms": x.trigger,
                "proof_ms": "|".join(map(str, x.proof)) if x.proof else None,
                "revoked_ms": x.revoked,
                "end_status": x.reason,
            }
        )
    return result


def summary(fields, pairs, mask, *, intervals=False):
    def col(key):
        return np.asarray([row[key] for row in fields], float)

    def count(condition):
        return int((condition & mask).sum())

    available = col("saved") > 0
    known = col("not_saved") == 0
    result = {
        "placements": int(mask.sum()),
        "pairs": int(mask[pairs.pairs].all(1).sum()),
        "no_spin": count(col("spins") == 0),
        "without_record": count(~known),
        "observed": count(available),
        "early": count(col("early") > 0),
        "weak": count(col("weak") > 0),
        "armed": count(col("armed") > 0),
    }
    before = col("original_issued") > 0
    extra = col("supplement_issued") > 0
    new = ~before & extra
    result["newly_covered"] = count(new)
    result["newly_covered_wrong"] = count(new & (col("supplement_wrong") > 0))
    result["already_covered"] = count(before & extra)
    result["still_silent_after_weak"] = count((col("weak") > 0) & ~before & ~extra)
    delays = col("delay_ms")[mask & extra]
    result["ms_from_revision_min_p50_p90_max"] = (
        np.quantile(delays, [0, 0.5, 0.9, 1.0]).round(2).tolist()
        if delays.size
        else None
    )
    result["minimum_exposure_ms"] = min(
        (
            int(x["first_exposures_ms"].split("|")[0])
            for x, k in zip(fields, mask, strict=True)
            if k and x["first_exposures_ms"]
        ),
        default=None,
    )
    for head in HEADS:
        active = col(head + "_issued") > 0
        wrong = col(head + "_wrong") > 0
        result[head] = {
            "reported": count(active),
            "silent_observed": count(available & ~active),
            "no_report_including_empty": count(known & ~active),
            "wrong_once_or_more": count(wrong),
            "first_wrong": count(col(head + "_first_wrong") > 0),
            "last_wrong": count(col(head + "_last_wrong") > 0),
            "both_correct": int((mask & active & ~wrong)[pairs.pairs].all(1).sum()),
            "wrong_ticks": int(np.nansum(col(head + "_wrong_ticks")[mask])),
            "longest_wrong_run": int(
                np.max(col(head + "_longest_wrong")[mask & known], initial=0)
            ),
            "wrong_ids": np.flatnonzero(mask & wrong).tolist(),
        }
    if intervals:
        assert known.all()
        for item in ("issued", "wrong"):
            result[item + "_change_pp"] = pairs.delta(
                col("original_" + item), col("combined_" + item)
            )
    return result


def wrong_intervals(rows, packets, base, combined, provisional):
    """Score completed streams after emission. Timings are relative to each spin."""
    result = []
    for i, packet in enumerate(packets):
        case = rows[packet.serial]["case"]
        emitted = packet.order * combined[i]
        wrong = emitted * case["sign"] < 0
        edges = np.diff(np.r_[0, wrong.astype(int), 0])
        for first, end in zip(
            np.flatnonzero(edges > 0), np.flatnonzero(edges < 0), strict=True
        ):
            result.append(
                {
                    "id": packet.serial,
                    "round": packet.spin.index + 1,
                    "grip": packet.spin.segment + 1,
                    "first_ms": int(CLOCK[first]),
                    "last_ms": int(CLOCK[end - 1]),
                    "wrong_ticks": int(end - first),
                    "actual_mm": round(float(case["z"][1]), 6),
                    "actor_before_mm": round(float(packet.order * packet.d[0, 1]), 6),
                    "actor_after_mm": round(float(packet.order * packet.d[1, 1]), 6),
                    "supplement_only_ticks": int(
                        np.count_nonzero(
                            (base.report[i, first:end] == 0)
                            & (provisional[i, first:end] != 0)
                        )
                    ),
                    "first_memory_mm": round(
                        float(packet.order * base.values[i, first, 1]), 6
                    )
                    if base.report[i, first]
                    else None,
                }
            )
    return result


def evaluate(scope, folder):
    proto, rows = validate(folder, scope)
    fresh = scope == "mesa_recovery"
    if fresh:
        reference = json.loads((OUTPUT / "logic.json").read_text())
        for earlier in reference.values():
            assert earlier["supplement_sha256"] == digest(HERE / "recovery.py")
            assert earlier["preregistered_plan_sha256"] == digest(HERE / "RECOVERY.md")
    previous = independence(proto) if fresh else None
    spins, packets, base, proof = collect(folder, rows)
    if fresh:
        expected = [
            sample_path(folder, i, s)
            for i, series in enumerate(spins)
            for s in series
            if s.complete
        ]
        assert sorted((folder / "samples").glob("*.npz")) == expected
        for row, series in zip(rows, spins, strict=True):
            approved = next(
                (
                    s
                    for s in series
                    if s.complete
                    and s.event["retained"]
                    and s.event["forecast"]["approved"]
                ),
                None,
            )
            assert (approved is not None) == row["sensor_stop"]
            assert not approved or approved.index == len(series) - 1
    combined, provisional, traces = supplement(packets, base)
    verify_exposures(packets, base, provisional, traces)
    audit = mask_controls(packets, base)
    calls = (base.report, combined, provisional)
    positions = [[] for _ in rows]
    for i, p in enumerate(packets):
        positions[p.serial].append(i)
    fields = [
        per_case(folder.name, row, series, ix, packets, calls, traces)
        for row, series, ix in zip(rows, spins, positions, strict=True)
    ]
    pairs = Pairs(rows)
    all_cases = summary(fields, pairs, np.ones(len(rows), bool), intervals=fresh)
    traces_table = rounds(folder.name, packets, traces)
    result = {
        "protocol_sha256": digest(folder / "protocol.json"),
        "results_sha256": digest(folder / "results.jsonl"),
        "supplement_sha256": digest(HERE / "recovery.py"),
        "preregistered_plan_sha256": digest(HERE / "RECOVERY.md"),
        "sensor_replay": proof,
        "perturbation_check": audit,
        "all": all_cases,
        "round_end_status": dict(Counter(x.reason for x in traces)),
        "non_triggering_weak_grips": dict(
            Counter(x.reason for x in traces if x.weak and x.trigger is None)
        ),
    }
    if fresh:
        result["wrong_intervals"] = wrong_intervals(
            rows, packets, base, combined, provisional
        )
        assert (
            sum(item["wrong_ticks"] for item in result["wrong_intervals"])
            == all_cases["combined"]["wrong_ticks"]
        )
        result["cross_checked_prior_scenes"] = previous
        result["observed_stop_events"] = sum(r["sensor_stop"] for r in rows)
        result["confirmed_stop_events"] = sum(r["confirmed_success"] for r in rows)
        result["incomplete_spins"] = sum(not s.complete for v in spins for s in v)
        subsets = {name: pairs.group == name for name in dict.fromkeys(pairs.group)}
        subsets["near_balance"] = np.array([abs(x["case"]["z"][1]) < 6 for x in rows])
        result["strata"] = {
            k: summary(fields, pairs, mask) for k, mask in subsets.items()
        }
    print(
        scope,
        folder.name,
        "observed",
        all_cases["observed"],
        "original",
        all_cases["original"]["reported"],
        "added",
        all_cases["newly_covered"],
        "wrong_added",
        all_cases["supplement"]["wrong_once_or_more"],
        "ages",
        all_cases["ms_from_revision_min_p50_p90_max"],
        flush=True,
    )
    return fields, traces_table, result


def run(mode):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fields, turns, results = [], [], {}
    scopes = ("grips", "corners", "sweep") if mode == "logic" else ("mesa_recovery",)
    for scope in scopes:
        for folder in paths(scope):
            data, traces, report = evaluate(scope, folder)
            fields.extend(data)
            turns.extend(traces)
            results[folder.name] = report
    csv_rows(OUTPUT / (mode + "_placements.csv"), fields)
    csv_rows(OUTPUT / (mode + "_rounds.csv"), turns)
    dump(OUTPUT / (mode + ".json"), results)


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("mode", choices=("logic", "holdout"))
    run(arg.parse_args().mode)
