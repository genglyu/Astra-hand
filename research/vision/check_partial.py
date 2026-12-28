"""Post-run audit of directional errors, control, first approvals and cue geometry."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from bands_development import OUT as BANDS
from bands_development import TIMES, hidden
from calibrated import PARAMETERS, calibrated_model, gain
from confidence import approve, current, signed_offset
from dataset import FROZEN, REPORT, Trials, closed, desk, read_rows
from evaluate import (
    CLOCK,
    first_stop,
    frozen,
    initial,
    motion_error,
    rounded,
    stats,
    write_csv,
)
from observer import LEADS, STEP, TIME, permission, replay, retained
from partial import infer, project
from partial_loop import BASE, DEV, MODES, assignments, protocol
from pen_protocol import checksum
from turn_bank import CAMERA

COEFFICIENTS = Path(__file__).parent / "confidence.npz"
EXPOSURES = np.flatnonzero([hidden(t) for t in CAMERA])
ISSUED = (CAMERA[EXPOSURES] - STEP) // STEP
assert np.array_equal(CLOCK[ISSUED] + 20, CAMERA[EXPOSURES])


def data_for(phase, mode):
    source = BASE / phase
    assert json.loads((source / "protocol.json").read_text()) == protocol(phase)
    reference = mode == "reference"
    cases, records, arrays = [], [], defaultdict(list)
    lines = read_rows(source / "results.jsonl")
    for (idx, case, sign, condition), line in zip(
        assignments(phase), lines, strict=True
    ):
        if mode != condition and not reference:
            continue
        path = (DEV if reference else source) / f"{idx:04d}.npz"
        with np.load(path) as z:
            item = json.loads(str(z["meta"]))
            if reference:
                assert phase == "pilot" and item["mode"] == "one_side"
            else:
                assert line == item
            assert item["sign"] == sign and item["group"] == case["group"]
            assert item["pair"] == case["pair"]
            for key in z.files:
                if key != "meta":
                    arrays[key].append(z[key])
        i = len(cases)
        cases.append(item)
        for j, section in enumerate(item["rows"]):
            records.append(
                {
                    "id": i,
                    "index": j,
                    "z": item["z"],
                    "prefix": section["prefix_safe"],
                    "reasons": section["reasons"],
                }
            )
    data = {k: np.concatenate(a) for k, a in arrays.items()}
    if not reference:
        data["actor_px"] = data["px"]
        data["px"] = data["strict"].astype("f")
    assert not np.isfinite(data["px"][:, EXPOSURES]).any()
    assert len(cases) == (108 if phase == "pilot" else 240)
    return Trials(cases, records, data)


def rotations(data, y, h, mode, reversals):
    j = LEADS.index(h)
    use = (CLOCK >= 240) & (CLOCK + h <= 2640)
    target = TIME[use] + h // STEP - 1
    mm, angle = motion_error(y["pose"][:, use, j], data.data["pose"][:, target])
    near = data.data["near"][:, target]
    accepted = current(y, h)[:, use]
    widths = y["width"][:, use, j]
    basic = (y["age"][:, use] <= 260) & (widths[..., 0] <= 15) & (widths[..., 1] <= 20)
    reversed_axis = angle > 90
    for i, j in np.argwhere(accepted & reversed_axis):
        tick = TIME[use][j]
        idx = data.ids[i]
        reversals.append(
            [
                mode,
                idx,
                data.groups[idx],
                data.cases[idx]["pair"],
                data.cases[idx]["sign"],
                int(data.index[i]) + 1,
                int(CLOCK[tick]),
                h,
                int(near[i, j]),
                rounded(angle[i, j]),
                rounded(mm[i, j]),
                int(y["age"][i, tick]),
            ]
        )

    def entry(mask):
        return {
            "windows": int(mask.sum()),
            "errors": int((mask & reversed_axis).sum()),
            "cases_with_error": len(np.unique(data.ids[(mask & reversed_axis).any(1)])),
            "mm": stats(mm[mask]),
            "deg": stats(angle[mask]),
        }

    return {
        "near": entry(near),
        "basic_near": entry(near & basic),
        "current_near": entry(near & accepted),
        "away": entry(~near),
        "basic_away": entry(~near & basic),
        "current_away": entry(~near & accepted),
    }


def belief(data, y):
    first = data.index == 0
    offset = signed_offset(y)[first]
    correct = np.sign(data.z[first, 1])
    out = {}
    for group in ("all", "opposite", "mixed", "stress"):
        test = (
            np.ones(len(correct), bool)
            if group == "all"
            else data.groups[data.ids[first]] == group
        )
        if not test.any():
            continue
        report = out[group] = {}
        for t in (240, 720, 3340):
            v = offset[:, t // STEP]
            active = test & (v != 0)
            right = (v == correct) & active
            ok = np.zeros(data.n, bool)
            ok[data.ids[first]] = right
            report[str(t)] = {
                "available": int(test.sum()),
                "reported": int(active.sum()),
                "wrong": int((active & ~right).sum()),
                "both": int(ok[data.pairs].all(1).sum()),
            }
    return out


def cue_stats(data, y):
    a = data.data
    v = a["features"]
    cues = a["cue"][:, EXPOSURES].reshape(len(v), len(ISSUED), 2, 2)
    valid = np.isfinite(cues).all((-1, -2))
    guess = y["pose"][:, ISSUED, 0]
    answer = project(a["pose"][:, ISSUED])
    original = project(guess)
    true_dir = answer[..., 1, :] - answer[..., 0, :]
    est_dir = cues[..., 1, :] - cues[..., 0, :]
    reversed_line = (true_dir * est_dir).sum(-1) < 0
    error = np.linalg.norm(cues - answer, axis=-1).max(-1)
    prior_error = np.linalg.norm(original - answer, axis=-1).max(-1)

    def summary(x):
        s = x[valid]
        if not len(s):
            return None
        return [rounded(z) for z in np.quantile(s, [0.5, 0.9, 0.99, 1])]

    backwards = identity_changed = shuffled = 0
    # The stress transformations use only the extracted color blobs.
    for i, j in np.argwhere((v[..., 2] >= 110).sum(-1) >= 2):
        blob = v[i, j]
        k = ISSUED[j]
        args = (guess[i, j], y["width"][i, k, 0], y["age"][i, k] + 20)
        backwards += int(infer(blob[::-1], *args) is not None)
        identity_changed += int(infer(blob[[3, 4, 5, 0, 1, 2]], *args) is not None)
        shuffled += int(infer(blob[[2, 1, 0, 5, 4, 3]], *args) is not None)
    return {
        "opportunities": int(valid.size),
        "two_patches": int(((v[..., 2] >= 110).sum(-1) >= 2).sum()),
        "proposals": int(valid.sum()),
        "proposed_placements": len(np.unique(data.ids[valid.any(1)])),
        "applied": sum(s.get("hints_used", 0) for c in data.cases for s in c["rows"]),
        "reversed": int((reversed_line & valid).sum()),
        "reversed_placements": len(np.unique(data.ids[(reversed_line & valid).any(1)])),
        "over_3_px": int((error > 3).sum()),
        "over_10_px": int((error > 10).sum()),
        "prior_max_endpoint_px": summary(prior_error),
        "cue_max_endpoint_px": summary(error),
        "accepted_after_label_reversal": backwards,
        "accepted_after_triplet_swap": identity_changed,
        "accepted_after_local_reversal": shuffled,
    }


def signals(data):
    q, u, px, again, d = [data.data[k] for k in ("q", "u", "px", "repeat", "d")]
    model, parameters = calibrated_model()
    with np.load(Path(__file__).parent / "horizons.npz") as weights:
        raw = dict(model, accept=float(weights["accept"]))
    y = replay(model, q, u, px, again)
    y["width"] = y["width"] * gain(parameters, CLOCK, y["age"])
    previous, allowed = frozen(dict(np.load(FROZEN)), q, u, px, again, d)
    with np.load(COEFFICIENTS) as z:
        coefficients = dict(z)
    assert str(coefficients["prior_sha256"]) == checksum(FROZEN)
    assert str(coefficients["calibration_sha256"]) == checksum(PARAMETERS)
    gates = {
        "frozen": allowed & retained(q, u),
        "horizons": permission(raw, y, q, u)["approved"],
        "rgb": permission(model, y, q, u)["approved"],
        "fusion": approve(coefficients, model, y, previous, q, u),
    }
    return y, {k: first_stop(data, a) for k, a in gates.items()}


def paired_delta(data, after, before):
    delta = 100 * (after.astype(float) - before)
    return [rounded(delta.mean()), *data.interval(delta)]


def analyze(data, mode, rows, errors, reversals):
    y, stops = signals(data)
    result = initial(data)
    result["both_full"] = int(
        data.scatter(data.qualified).any(1)[data.pairs].all(1).sum()
    )
    if "rows" in data.cases[0]:
        held = np.array([not any(a["slip"] for a in c["rows"]) for c in data.cases])
        result["never_slip"] = int(held.sum())
        result["qualified_and_no_slip"] = int(
            (held & data.scatter(data.qualified).any(1)).sum()
        )
    result["pose"] = {h: rotations(data, y, h, mode, reversals) for h in LEADS}
    result["offset"] = belief(data, y)
    if "cue" in data.data:
        result["cues"] = cue_stats(data, y)
    result["stop"] = {}
    for name, (record, keep, valid, wrong) in stops.items():
        delta = 100 * (valid.astype(float) - stops["frozen"][2])
        record["delta_full_pp"] = [rounded(delta.mean()), *data.interval(delta)]
        record["false_local_pairs"] = int(wrong[data.pairs].any(1).sum())
        record["false_local_delta_pp"] = paired_delta(data, wrong, stops["frozen"][3])
        called = keep.any(1)
        record["precision_full_interval"] = data.interval(valid, called)
        if not wrong.any():
            record["zero_false_pair_upper95"] = rounded(
                1 - 0.05 ** (1 / len(data.pairs))
            )
        result["stop"][name] = record
        for i in np.where(keep.any(1) & ~valid)[0]:
            j = int(keep[i].argmax())
            row = data.records[np.where((data.ids == i) & (data.index == j))[0][0]]
            errors.append(
                [
                    mode,
                    name,
                    i,
                    data.groups[i],
                    data.cases[i]["pair"],
                    data.cases[i]["sign"],
                    j + 1,
                    int(row["prefix"]),
                    "|".join(row["reasons"]),
                ]
            )
    qualified = data.scatter(data.qualified)
    for i, c in enumerate(data.cases):
        seq = qualified[i]
        line = [mode, i, c["group"], c["pair"], c["sign"], *seq.astype(int).tolist()]
        for _, keep, _, _ in stops.values():
            line.append(int(keep[i].argmax() + 1) if keep[i].any() else 0)
        rows.append(line)
    return result


def save(phase, result, rows, errors, reversals):
    REPORT.mkdir(exist_ok=True, parents=True)
    (REPORT / (phase + ".json")).write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    if phase != "guard":
        write_csv(
            phase + "_placements.csv",
            "mode id group pair sign pass1 pass2 pass3 frozen horizons rgb fusion",
            rows,
        )
    write_csv(
        phase + "_errors.csv",
        "mode rule id group pair sign round prefix local_failure",
        errors,
    )
    write_csv(
        phase + "_directions.csv",
        "mode id group pair sign round issued_ms lead_ms near axis_error_deg center_error_mm age_ms",
        reversals,
    )


def check(phase):
    rows, errors, reversals = [], [], []
    result = {
        "decision_sha256": checksum(COEFFICIENTS),
        "px_summary": ["median", "p90", "p99", "max"],
        "error_stats": ["mean", "p90"],
    }
    if phase == "guard":
        for mode in ("natural", "one_side", "no_image", "desk"):
            d = closed(mode) if mode != "desk" else desk()
            result[mode] = analyze(d, mode, rows, errors, reversals)
        save(phase, result, rows, errors, reversals)
        return
    result["protocol_sha256"] = checksum(BASE / phase / "protocol.json")
    reference = None
    for mode in ("reference", "half") if phase == "pilot" else MODES:
        d = data_for(phase, mode)
        entry = result[mode] = analyze(d, mode, rows, errors, reversals)
        groups = [(c["group"], c["pair"], c["sign"], c["z"]) for c in d.cases]
        within = np.logical_or.accumulate(d.scatter(d.qualified), axis=1)
        held = np.array([not any(a["slip"] for a in c["rows"]) for c in d.cases])
        success = within[:, -1]
        if reference is None:
            reference = success
            assignment = groups
            prior = within
            prior_no_loss = held & success
        entry["cumulative_delta_pp"] = [
            paired_delta(d, within[:, i], prior[:, i]) for i in range(3)
        ]
        entry["qualified_no_slip_delta_pp"] = paired_delta(
            d, held & success, prior_no_loss
        )
        assert groups == assignment
        delta = 100 * (success.astype(float) - reference)
        entry.update(
            {
                "delta_pp": [rounded(delta.mean()), *d.interval(delta)],
                "rescued": int((success & ~reference).sum()),
                "lost": int((reference & ~success).sum()),
            }
        )
        entry["by_group"] = {}
        for g in np.unique(d.groups):
            group = d.groups == g
            entry["by_group"][g] = {
                "n": int(group.sum()),
                "within": within[group].sum(0).tolist(),
            }
        print(
            mode, entry["within_full"], entry["delta_pp"], entry.get("cues"), flush=True
        )
    save(phase, result, rows, errors, reversals)


def calibration_cues():
    """Offline geometric check. Re-mask natural recordings without changing actions."""
    all_cases, records, arrays = [], [], defaultdict(list)
    for i in range(216):
        file = f"{i:04d}.npz"
        with np.load(DEV / file) as z, np.load(BANDS / file) as extra:
            r = json.loads(str(z["meta"]))
            all_cases.append(r)
            for j, s in enumerate(r["rows"]):
                records.append(
                    {"id": i, "index": j, "prefix": s["prefix_safe"], "z": r["z"]}
                )
            for k in ("q", "u", "px", "d", "repeat", "pose", "near", "success"):
                arrays[k].append(z[k])
            use = [hidden(t) for t in TIMES]
            arrays["features"].append(extra["v"][:, use])
    fields = {k: np.concatenate(data) for k, data in arrays.items()}
    fields["px"][:, EXPOSURES] = np.nan
    fields["cue"] = np.full(fields["px"].shape, np.nan)
    data = Trials(all_cases, records, fields)
    y, _ = signals(data)
    for i, j in np.argwhere((fields["features"][..., 2] >= 110).sum(-1) >= 2):
        k = ISSUED[j]
        cue = infer(
            fields["features"][i, j],
            y["pose"][i, k, 0],
            y["width"][i, k, 0],
            y["age"][i, k] + 20,
        )
        if cue is not None:
            fields["cue"][i, EXPOSURES[j]] = cue.ravel()
    out = {
        "protocol_sha256": checksum(BANDS / "protocol.json"),
        "placements": 216,
        "dev_scenes": 108,
        "cues": cue_stats(data, y),
    }
    (REPORT / "bands.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
    print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("bands", "pilot", "partial", "guard"))
    name = parser.parse_args().phase
    if name == "bands":
        calibration_cues()
    else:
        check(name)
