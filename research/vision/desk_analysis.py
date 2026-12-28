"""Evaluate archived raw examples or a complete frozen Mesa sample export."""

import argparse

import numpy as np
from desk_diagnostics import incidents, tradeoff
from desk_readout import collect
from desk_score import (
    FIELDS,
    HEADS,
    RULES,
    TIMES,
    direction_failures,
    labels,
    placements,
    pose_scores,
    rounded,
)
from desk_segments import OUT, Pairs, csv_rows, digest, dump, paths, validate
from desk_signals import capture_name, sample_path


def column(fields, key):
    return np.array([r[key] for r in fields], float)


def selected(fields, mask, pairs, detail=False):
    def col(key):
        return column(fields, key)

    active = mask & (col("saved") > 0)
    missing = mask & np.array([v["status"] == "not_saved" for v in fields])
    known = mask & ~missing

    def n(bits):
        return int((mask & bits).sum())

    def pair_count(bits):
        return int((mask & bits)[pairs.pairs].all(1).sum())

    def count_if(key):
        return n(col(key) > 0)

    summary = {
        "placements": int(mask.sum()),
        "pairs": pair_count(mask),
        "no_spin": n(col("spins") == 0),
        "incomplete_without_samples": n(
            (col("spins") > 0) & (col("saved") == 0) & ~missing
        ),
        "not_saved": n(missing),
        "observed": n(active),
        "observed_pairs": pair_count(active),
        "no_views": n(active & (col("views") == 0)),
        "observed_early_end": n(active & (col("early_end") > 0)),
        "observed_restarts": n(active & (col("resets") > 1)),
        "observed_probe_missing": n(active & (col("probe_missing") > 0)),
        "observed_spins": int(col("saved")[active].sum()),
        "at_least_one_confirmable": n(known & (col("verified_at_least_once") > 0)),
    }
    assert (
        n(active)
        + summary["not_saved"]
        + summary["no_spin"]
        + summary["incomplete_without_samples"]
        == summary["placements"]
    )
    truth = col("sign")
    for head in HEADS:
        issued = col(head + "_ever") > 0
        wrong = col(head + "_wrong") > 0
        first = col(head + "_first_ms")[mask & issued]
        summary[head] = {
            "reported": n(issued),
            "silent_observed": n(active & ~issued),
            "wrong_once_or_more": n(wrong),
            "both_in_pair_without_error": pair_count(issued & ~wrong),
            "first_wrong": count_if(head + "_first_wrong"),
            "changed_sign": count_if(head + "_reversed"),
            "first_ms_p50_p90": np.quantile(first, [0.5, 0.9]).round(3).tolist()
            if len(first)
            else None,
        }
        for t in TIMES:
            call = col(f"{head}_{t}_sign")
            summary[head][t] = {
                "reported": n(abs(call) > 0),
                "wrong": n(call * truth < 0),
                "from_then_on": count_if(f"{head}_{t}_onward"),
                "from_then_on_wrong": count_if(f"{head}_{t}_onward_wrong"),
                "both_in_pair_correct": pair_count(call * truth > 0),
            }
    summary["stops"] = {}
    for rule in RULES:
        call = col(rule + "_round") > 0
        result = {
            key: count_if(f"{rule}_{key}")
            for key in ("wrong_local", "prior_invalid", "confirmed")
        }
        assert sum(result.values()) == n(call)
        result["both_invalid"] = count_if(rule + "_both_invalid")
        assert result["both_invalid"] <= result["wrong_local"]
        result.update(
            called=n(call),
            abstained_with_inputs=n(active & ~call),
            known_no_call=n(known & ~call),
            paired_confirmed=pair_count(col(rule + "_confirmed") > 0),
            missed=n(
                known
                & (col("verified_at_least_once") > 0)
                & ~(col(rule + "_confirmed") > 0)
            ),
        )
        summary["stops"][rule] = result
    if detail:
        summary["common_mae"] = {}
        for t in TIMES:
            slot = {}
            for field in FIELDS:
                a = col(f"{t}_{field}_actor_ae")
                b = col(f"{t}_{field}_ae")
                ok = active & np.isfinite(b)
                assert (ok == (active & np.isfinite(a))).all()
                slot[field] = {
                    "n": n(ok),
                    "actor": rounded(a[ok].mean()) if ok.any() else None,
                    "memory": rounded(b[ok].mean()) if ok.any() else None,
                    "delta": pairs.delta(a, b, ok, scale=1),
                }
            summary["common_mae"][t] = slot
    return summary


def paired(fields_a, fields_b, pairs):
    def col(which, key):
        return column(which, key)

    assert [(x["id"], x["group"], x["pair"], x["sign"]) for x in fields_a] == [
        (x["id"], x["group"], x["pair"], x["sign"]) for x in fields_b
    ]
    known = np.array(
        [
            r["status"] != "not_saved" and s["status"] != "not_saved"
            for r, s in zip(fields_a, fields_b, strict=True)
        ]
    )
    active = (col(fields_a, "saved") > 0) & (col(fields_b, "saved") > 0)
    out = {"joint_known": int(known.sum()), "joint_active": int(active.sum())}
    for head in HEADS:
        for item in ("ever", "wrong"):
            name = f"{head}_{item}"
            a, b = col(fields_a, name), col(fields_b, name)
            out[name + "_pp"] = pairs.delta(a, b, known)
            out[name + "_changes"] = [
                int(((a == 1) & (b == 0) & known).sum()),
                int(((a == 0) & (b == 1) & known).sum()),
            ]
    for t in TIMES:
        for field in FIELDS:
            name = f"{t}_{field}_ae"
            a, b = col(fields_a, name), col(fields_b, name)
            both = np.isfinite(a) & np.isfinite(b)
            out[name] = {"paired": int(both.sum()), "delta": pairs.delta(a, b, both, 1)}
    for rule in RULES:
        for item in ("wrong_local", "prior_invalid", "confirmed"):
            k = f"{rule}_{item}"
            out[k + "_pp"] = pairs.delta(col(fields_a, k), col(fields_b, k), known)
    return out


def evaluate(folder, scope):
    proto, rows = validate(folder, scope)
    pairs = Pairs(rows)
    spins, packets, r, proof = collect(folder, rows)
    assert {file.name for file in folder.glob("*.npz")} == {
        capture_name(c) for c in proto["cases"] if c["pair"] == 0
    }
    if scope.startswith("mesa_"):
        expected = [
            sample_path(folder, i, s)
            for i, series in enumerate(spins)
            for s in series
            if s.complete
        ]
        assert sorted((folder / "samples").glob("*.npz")) == expected
    fields = placements(folder, rows, spins, packets, r)
    mask = np.ones(len(rows), bool)
    overall = selected(fields, mask, pairs, True)
    entry = {
        "results_sha256": digest(folder / "results.jsonl"),
        "proof": proof,
        "all": overall,
    }
    observed = column(fields, "saved") > 0
    if scope.startswith("mesa_"):
        assert not overall["not_saved"]
        by_group = {g: pairs.group == g for g in dict.fromkeys(pairs.group.tolist())}
        by_group.update(
            probe_missing=observed & (column(fields, "probe_missing") > 0),
            probe_seen=observed & (column(fields, "probe_missing") == 0),
            near_balance=np.abs(column(fields, "true_mm")) < 6,
            negative=column(fields, "sign") < 0,
            positive=column(fields, "sign") > 0,
        )
        entry["split"] = {
            name: selected(fields, keep, pairs) for name, keep in by_group.items()
        }
    if packets:
        entry["direction_failures"] = direction_failures(rows, packets, r)
        entry["timing"] = incidents(packets, rows, r)
        entry["abstention"] = tradeoff(fields, rows, spins, r, packets)
        target = labels(folder, rows, packets)
        entry["pose"], entry["reversals"] = pose_scores(packets, r, target)
        entry["reversal_cases"] = len({item["id"] for item in entry["reversals"]})
    return fields, entry, pairs


def run(scope):
    result = {}
    data = []
    for folder in paths(scope):
        fields, entry, pairs = evaluate(folder, scope)
        result[folder.name] = entry
        data.append(fields)
        score = entry["all"]
        print(
            scope,
            folder.name,
            "observed",
            score["observed"],
            "sensor",
            score["sensor"]["reported"],
            score["sensor"]["wrong_once_or_more"],
            "memory",
            score["memory"]["reported"],
            score["memory"]["wrong_once_or_more"],
            "fusion",
            score["stops"]["fusion"],
            "reversals",
            len(entry.get("reversals", [])),
            flush=True,
        )
    if len(data) == 2 and scope.startswith("mesa_"):
        result["paired"] = paired(*data, pairs)
    dump(OUT / (scope + "_readout.json"), result)
    csv_rows(OUT / (scope + "_readout.csv"), [r for group in data for r in group])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "scope", choices=("grips", "corners", "sweep", "mesa_sweep", "mesa_grips")
    )
    run(p.parse_args().scope)
