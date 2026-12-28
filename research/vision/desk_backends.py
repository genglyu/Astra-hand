"""Compare entire matched scene lists across independent EGL backends."""

import argparse

import numpy as np
from desk_events import signature
from desk_images import inspect
from desk_segments import OUT, Pairs, csv_rows, digest, dump, paths, validate


def compare_event(pair, protos, mode):
    a, b = pair
    assert a["id"] == b["id"] and a["case"] == b["case"]
    old, new = (signature(r, p, mode)[0] for r, p in zip(pair, protos, strict=True))
    record = {k: old[k] for k in ("mode", "id", "group", "pair", "sign")}
    for key in (
        "spins",
        "segments",
        "held",
        "transferred",
        "success",
        "safe",
        "prior_call_round",
        "prior_confirmed",
        "prior_wrong_local",
        "prior_invalid_prefix",
        "start_sign",
        "revision_sign",
        "start_raw_wrong",
        "revision_raw_wrong",
        "start_offset_mm",
        "revision_offset_mm",
        "first_claim_end_ms",
        "drops",
        "recovered",
    ):
        record["original_" + key] = old[key]
        record["mesa_" + key] = new[key]
    record["same_spin_events"] = int(
        [e for e in a["events"] if e["state"] == "spin"]
        == [e for e in b["events"] if e["state"] == "spin"]
    )
    if "landing_audit" in a:
        for key in ("prefix_ms", "motor_sha256", "position_sha256"):
            v, w = (r["landing_audit"][key] for r in pair)
            record[f"original_{key}"] = v
            record[f"mesa_{key}"] = w
            record["same_" + key] = int(v == w)
        record["identical_prefix"] = int(
            all(
                record["same_" + k]
                for k in ("prefix_ms", "motor_sha256", "position_sha256")
            )
        )
    return record


def comparison(data, mask, pairs, detail=False):
    n = int(mask.sum())

    def get(k):
        return np.array([r[k] for r in data], float)

    result = {"placements": n, "pairs": n // 2}
    result["both_no_spin"] = int(
        (mask & (get("original_spins") == 0) & (get("mesa_spins") == 0)).sum()
    )
    for key in (
        "same_spin_events",
        "same_prefix_ms",
        "same_motor_sha256",
        "same_position_sha256",
        "identical_prefix",
    ):
        if key in data[0]:
            result[key] = int(get(key)[mask].sum())
    for field in (
        "held",
        "transferred",
        "success",
        "safe",
        "prior_call_round",
        "prior_confirmed",
        "prior_wrong_local",
        "prior_invalid_prefix",
        "start_sign",
        "revision_sign",
        "start_raw_wrong",
        "revision_raw_wrong",
        "drops",
        "recovered",
    ):
        if data[0]["original_" + field] is None:
            continue
        a, b = (get(source + field) != 0 for source in ("original_", "mesa_"))
        result[field] = {
            "original": int(a[mask].sum()),
            "mesa": int(b[mask].sum()),
            "lost": int((a & ~b & mask).sum()),
            "gained": int((b & ~a & mask).sum()),
        }
        if detail:
            result[field]["delta_pp"] = pairs.delta(a, b, mask)
    for k in ("start", "revision"):
        f, g = (get(source + k + "_offset_mm") for source in ("original_", "mesa_"))
        shared = mask & np.isfinite(f) & np.isfinite(g)
        diff = abs(f[shared] - g[shared])
        result[k + "_shared"] = {
            "measured_in_both": int(shared.sum()),
            "absolute_difference_mm_mean_p90": np.round(
                [diff.mean(), np.quantile(diff, 0.9)], 5
            ).tolist()
            if diff.size
            else None,
            "opposite_signs": int((shared & (f * g < 0)).sum()),
            "opposite_both_reported": int(
                (shared & (f * g < 0) & (abs(f) >= 6) & (abs(g) >= 6)).sum()
            ),
        }
    return result


def run(scope):
    out = {}
    detailed = []
    camera = []
    for a, b in zip(paths(scope), paths("mesa_" + scope), strict=True):
        left, original = validate(a, scope)
        right, second = validate(b, "mesa_" + scope)
        assert left == right and a.name == b.name
        mode = a.name
        pairs = Pairs(original)
        rows = list(zip(original, second, strict=True))
        data = [compare_event(row, (left, right), mode) for row in rows]
        images, records = inspect(a, b, rows)
        out[mode] = {
            "protocol_sha256": digest(a / "protocol.json"),
            "original_sha256": digest(a / "results.jsonl"),
            "mesa_sha256": digest(b / "results.jsonl"),
            "all": comparison(data, np.ones(len(data), bool), pairs, True),
            "strata": {
                k: comparison(data, pairs.group == k, pairs)
                for k in dict.fromkeys(pairs.group)
            },
            "cameras": images,
        }
        detailed.extend(data)
        camera.extend({"mode": mode, **item} for item in records)
        print(
            scope,
            mode,
            "paired",
            len(data),
            "same prefixes",
            out[mode]["all"].get("identical_prefix"),
            "success",
            out[mode]["all"]["success"],
            "first approval",
            out[mode]["all"]["prior_confirmed"],
            flush=True,
        )
    dump(OUT / (scope + "_backends.json"), out)
    csv_rows(OUT / (scope + "_backends.csv"), detailed)
    csv_rows(OUT / (scope + "_images.csv"), camera)


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("scope", choices=("sweep", "grips"))
    run(arg.parse_args().scope)
