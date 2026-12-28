"""Post hoc ablation. Count an unchanged initial actor estimate only once.

This reads the completed frozen records. Neither the supplemental readout nor
a new control trajectory is involved. Holdout completion is checked first.
"""

import json

import numpy as np
from desk_readout import predict
from desk_segments import (
    HERE,
    OUT,
    Pairs,
    csv_rows,
    digest,
    dump,
    paths,
    split,
    validate,
)
from desk_signals import CLOCK, PHOTOS, compact, sample_path
from monitor import load
from property_filter import STAGE, load_weights
from recovery import RESPONSE_EXPOSURES, REVISION


def once_only(packets, base):
    images = np.flatnonzero(np.isin(PHOTOS, RESPONSE_EXPOSURES))
    np.testing.assert_array_equal(PHOTOS[images], RESPONSE_EXPOSURES)
    weights = load_weights()
    result = np.zeros_like(base.report)
    altered = np.zeros_like(base.used)
    same_source = np.zeros_like(base.used)
    ledger = []
    for j, p in enumerate(packets):
        if p.spin.first:
            initial = p.d[0, 1]
            count = 0
            total = 0.0
            enough = np.isfinite(p.images[images]).all(1).sum() >= 5
            # Until the update the result does not depend on this count.
            renewed = (CLOCK >= REVISION) & enough
        else:
            renewed = np.full(len(CLOCK), enough, bool)
        duplicate = ~renewed
        current = p.actor[:, 1]
        assert (initial == current[duplicate]).all()
        active = base.used[j]
        cumulative = total + np.where(active, base.y["properties"][j, :, 0], 0).cumsum(
            dtype=float
        )
        n = count + active.cumsum()
        avg = cumulative / np.maximum(n, 1)
        total = cumulative[-1]
        count = n[-1]
        w = weights[STAGE[p.spin.turn], 1]
        sources = np.column_stack((np.full(len(CLOCK), initial), current, avg))
        unique = w.copy()
        unique[duplicate, 1] = 0
        unique[duplicate] /= unique[duplicate].sum(-1, keepdims=True)
        consistent = (sources >= 2).all(1) | (sources <= -2).all(1)

        def emit(c, sources=sources, active=active, consistent=consistent):
            value = (sources * c).sum(1)
            sign = np.where(
                active & consistent & (abs(value) >= 6), np.sign(value), 0
            ).astype(np.int8)
            return value, sign

        previous, replayed = emit(w)
        changed, after = emit(unique)
        np.testing.assert_array_equal(replayed, base.report[j])
        np.testing.assert_array_equal(after[renewed], replayed[renewed])
        assert not (after * replayed < 0).any()
        result[j] = after
        altered[j] = duplicate & active
        same_source[j] = duplicate
        # Keep a trace for every affected report, including those preserved.
        for i in np.flatnonzero(duplicate & ((replayed != 0) | (after != 0))):
            ledger.append(
                {
                    "id": p.serial,
                    "grip": p.spin.segment + 1,
                    "round": p.spin.index + 1,
                    "t_ms": int(CLOCK[i]),
                    "initial_mm": round(float(p.order * initial), 6),
                    "mean_mm": round(float(p.order * avg[i]), 6),
                    "original_mm": round(float(p.order * previous[i]), 6)
                    if replayed[i]
                    else None,
                    "once_mm": round(float(p.order * changed[i]), 6)
                    if after[i]
                    else None,
                }
            )
    return result, altered, same_source, ledger


def describe(signal, times, truth):
    emit = signal != 0
    bad = signal * truth < 0
    selected = signal[emit]
    return {
        "called": int(emit.any()),
        "wrong": int(bad.any()),
        "correct_only": int(emit.any() and not bad.any()),
        "first_wrong": int(bool(selected.size) and selected[0] * truth < 0),
        "last_wrong": int(bool(selected.size) and selected[-1] * truth < 0),
        "first_report_ms": int(times[emit][0]) if emit.any() else None,
        "first_error_ms": int(times[bad][0]) if bad.any() else None,
        "wrong_ticks": int(bad.sum()),
        "issued_ticks": int(emit.sum()),
    }


def score(mode, rows, packets, base, next_, altered, same_source):
    ids = np.asarray([p.serial for p in packets])
    order = np.asarray([p.order for p in packets])[:, None]
    start = np.asarray([p.spin.start for p in packets])
    fields = []
    for row in rows:
        x = row["id"]
        sel = ids == x
        clock = start[sel, None] + CLOCK
        if sel.any():
            clock -= start[sel][0]
        c = row["case"]
        item = {
            "mode": mode,
            "id": x,
            "group": c["group"],
            "pair": c["pair"],
            "sign": c["sign"],
            "recorded_turns": int(sel.sum()),
            "same_source_ticks": int(same_source[sel].sum()),
            "eligible_shared_ticks": int(altered[sel].sum()),
        }
        for k, v in (("original", base.report), ("once", next_)):
            d = describe(v[sel] * order[sel], clock, c["sign"])
            item.update({k + "_" + name: value for name, value in d.items()})
        fields.append(item)
    return fields


def summary(fields, pairs):
    def col(k):
        return np.array([r[k] for r in fields], float)

    a, b = col("original_called") > 0, col("once_called") > 0
    both = a & b
    correct_a, correct_b = (
        col("original_correct_only") > 0,
        col("once_correct_only") > 0,
    )
    delay = col("once_first_report_ms") - col("original_first_report_ms")
    result = {
        "placements": len(fields),
        "no_turn": int((col("recorded_turns") == 0).sum()),
        "same_source_ticks": int(col("same_source_ticks").sum()),
        "coincident_input_eligible_ticks": int(col("eligible_shared_ticks").sum()),
        "new_abstentions": int((a & ~b).sum()),
        "new_reports": int((~a & b).sum()),
        "lost_correct_only": int((correct_a & ~correct_b).sum()),
        "gained_correct_only": int((~correct_a & correct_b).sum()),
        "both_report": int(both.sum()),
        "later": int((delay > 0).sum()),
        "earlier": int((delay < 0).sum()),
        "ms_to_first_report_delta": pairs.delta(
            col("original_first_report_ms"), col("once_first_report_ms"), both, 1
        ),
    }
    for k in ("original", "once"):
        result[k] = {
            field: int(col(k + "_" + field).sum())
            for field in (
                "called",
                "wrong",
                "first_wrong",
                "last_wrong",
                "correct_only",
                "wrong_ticks",
                "issued_ticks",
            )
        }
        result[k]["error_ids"] = np.flatnonzero(col(k + "_wrong")).tolist()
        at = col(k + "_first_error_ms")
        result[k]["earliest_wrong_ms"] = (
            int(np.nanmin(at)) if np.isfinite(at).any() else None
        )
        t = col(k + "_first_report_ms")
        result[k]["p50_p90_first_report_ms"] = (
            np.nanquantile(t, [0.5, 0.9]).round(3).tolist()
            if np.isfinite(t).any()
            else None
        )
    for field in ("called", "wrong", "correct_only"):
        result[field + "_change_pp"] = pairs.delta(
            col("original_" + field), col("once_" + field)
        )
    return result


def run():
    # The supplement is scored against the frozen baseline first.
    holdout = json.loads((OUT.parent / "recovery/holdout.json").read_text())["frozen"]
    results = {}
    all_fields = []
    changes = []
    for scope in ("mesa_sweep", "mesa_grips", "mesa_recovery"):
        for folder in paths(scope):
            _, rows = validate(folder, scope)
            mode = folder.name
            check = (
                holdout
                if scope == "mesa_recovery"
                else json.loads((OUT / (scope + "_readout.json")).read_text())[mode]
            )
            assert check["results_sha256"] == digest(folder / "results.jsonl")
            packets = [
                compact(sample_path(folder, row["id"], s), row["id"], s)
                for row in rows
                for s in split(row["events"], row["elapsed_ms"])
                if s.complete
            ]
            base = predict(packets, load(dual=True))
            new, altered, duplicate, ledger = once_only(packets, base)
            fields = score(mode, rows, packets, base, new, altered, duplicate)
            result = summary(fields, Pairs(rows))
            reference = check["all"][
                "original" if scope == "mesa_recovery" else "memory"
            ]
            assert result["original"]["called"] == reference["reported"]
            assert result["original"]["wrong"] == reference["wrong_once_or_more"]
            result["results_sha256"] = check["results_sha256"]
            result["plan_sha256"] = digest(HERE / "ABLATION.md")
            result["same_source_output_ticks"] = len(ledger)
            all_fields.extend(fields)
            results[mode] = result
            selected = [
                item
                for item in ledger
                if (item["original_mm"] is None) != (item["once_mm"] is None)
                or (mode == "planned" and item["id"] == 135)
            ]
            changes.extend({"mode": mode, **item} for item in selected)
            print(mode, result["original"], result["once"], flush=True)
    dump(OUT / "once.json", results)
    csv_rows(OUT / "once_cases.csv", all_fields)
    csv_rows(OUT / "once_changes.csv", changes)


if __name__ == "__main__":
    run()
