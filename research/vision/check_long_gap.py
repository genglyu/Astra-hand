"""Score a fixed visual display bound without retraining or changing controls."""

import argparse
import json

import numpy as np
from check_partial import analyze, save
from check_properties import at_tick, load_trial, predictions, sign_check
from confidence import current, signed_offset
from dataset import REPORT, closed, desk
from evaluate import motion_error, rounded, stats, write_csv
from long_gap import OUT, manifest
from observer import LEADS, STEP, STEPS, TIME
from property_filter import CLOCK, STAGE, combine, digest, evidence, load_weights
from short_view import MAX_SPAN_MS, short_view


def compare(d, y):
    """Every target up to the last valid physical label, grouped by placement."""
    rules = ("standard", "quarter_turn")
    any_error = np.zeros((2, d.n), bool)
    any_output = np.zeros_like(any_error)
    all_counts = np.zeros((2, d.n), int)
    summary = {key: {} for key in rules}
    usable_ticks = 0
    for j, h in enumerate(LEADS):
        use = CLOCK + h <= STEP * STEPS
        usable_ticks += int(use.sum())
        target = TIME[use] + h // STEP - 1
        mm, deg = motion_error(y["pose"][:, use, j], d.data["pose"][:, target])
        standard = current(y, h)[:, use]
        age = y["age"][:, use]
        restricted = standard & (age + h <= MAX_SPAN_MS)
        for a in np.unique(age[standard]):
            sample = {"age_ms": int(a), "forecasts": dict.fromkeys(LEADS)}
            assert (h in short_view(sample)) == (a + h <= MAX_SPAN_MS)
        for k, (key, active) in enumerate(
            zip(rules, (standard, restricted), strict=True)
        ):
            bad = active & (deg > 90)
            near = d.data["near"][:, target]
            ever = d.scatter(bad.any(1)).any(1)
            any_error[k] |= ever
            any_output[k] |= d.scatter(active.any(1)).any(1)
            all_counts[k] += d.scatter(active.sum(1), 0).sum(1)
            summary[key][str(h)] = {
                "possible": int(active.size),
                "reported": int(active.sum()),
                "silent": int(active.size - active.sum()),
                "reversals": int(bad.sum()),
                "ever_wrong": int(ever.sum()),
                "away_reported": int((active & ~near).sum()),
                "near_mm": stats(mm[active & near]),
                "near_deg": stats(deg[active & near]),
            }
    for k, rule in enumerate(rules):
        n = int(any_error[k].sum())
        summary[rule]["placements"] = int(d.n)
        summary[rule]["reporting"] = int(any_output[k].sum())
        summary[rule]["ever_wrong"] = n
        summary[rule]["pairs_with_error"] = int(any_error[k, d.pairs].any(1).sum())
        if not n:
            summary[rule]["zero_false_pair_upper95"] = rounded(
                1 - 0.05 ** (1 / len(d.pairs))
            )
    drop = 100 * (any_error[1].astype(float) - any_error[0])
    count = 100 * (all_counts[1] - all_counts[0])
    choices = d.scatter(np.full(len(d.ids), usable_ticks), 0).sum(1)
    summary["ever_wrong_delta_pp"] = [rounded(drop.mean()), *d.interval(drop)]
    summary["coverage_delta_pp"] = [
        rounded(count.sum() / choices.sum()),
        *d.interval(count, choices),
    ]
    return summary, any_error, all_counts


def diagnostics():
    """Retrospective inspection only. This is not a second validation group."""
    summary = {}
    for name in ("natural", "one_side", "shifted", "desk"):
        d = (
            load_trial()
            if name == "shifted"
            else desk()
            if name == "desk"
            else closed(name)
        )
        y = predictions(d)
        summary[name] = compare(d, y)[0]
        if name == "shifted":
            # Chosen because the third study found a reversal during slip.
            i = 254
            (r,) = np.flatnonzero((d.ids == i) & (d.index == 0))
            use = (CLOCK >= 640) & (CLOCK <= 1120)
            trace = {
                "id": i,
                "round": 1,
                "offset_mm": rounded(d.z[r, 1]),
                "issued_ms": CLOCK[use].tolist(),
                "age_ms": y["age"][r, use].tolist(),
                "observed": y["valid"][r, use].astype(int).tolist(),
            }
            for j, h in enumerate(LEADS):
                target = TIME[use] + h // STEP - 1
                _, angle = motion_error(y["pose"][r, use, j], d.data["pose"][r, target])
                trace[str(h)] = {
                    "error_deg": np.round(angle.astype(float), 3).tolist(),
                    "shown": current(y, h)[r, use].astype(int).tolist(),
                }
            summary["example"] = trace
    (REPORT / "deadline_diagnostics.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )


def score():
    d = load_trial(OUT, manifest)
    assert d.n == 240 and len(d.ids) == 720 and set(d.groups) == {"stress"}
    y = predictions(d)
    summary, wrong, counts = compare(d, y)
    rows, errors, reversals = [], [], []
    result = analyze(d, "long_gap", rows, errors, reversals)
    result["deadlines"] = summary
    result["masked_frames"] = sum(s["masked"] for c in d.cases for s in c["rows"])
    result["accepted_masked"] = sum(
        s["accepted_masked"] for c in d.cases for s in c["rows"]
    )
    x, valid = evidence(y, d.data["d"])
    estimate, choice = combine(x, load_weights()[STAGE])
    sign = np.where(valid, choice, 0)
    offsets = []
    result["continuous_sign"] = {
        "direct": sign_check(d, signed_offset(y), "long_gap", "direct", offsets),
        "agreement": sign_check(
            d, sign.reshape(-1, STEPS), "long_gap", "agreement", offsets
        ),
    }
    result["continuous_sign"]["change_pp"] = {}
    original = signed_offset(y).reshape(d.n, -1)
    revised = sign.reshape(d.n, -1)
    truth = np.sign(d.z[::3, 1, None])
    for key, a, b in (
        ("any_report", (revised != 0).any(1), (original != 0).any(1)),
        ("ever_wrong", (revised * truth < 0).any(1), (original * truth < 0).any(1)),
    ):
        delta = 100 * (a.astype(float) - b)
        result["continuous_sign"]["change_pp"][key] = [
            rounded(delta.mean()),
            *d.interval(delta),
        ]
    result["first_720"] = at_tick(
        d, y, d.z[::3], x, valid, estimate, sign, 0, 720 // STEP, np.ones(d.n, bool)
    )
    # Report every failure under the original rule, including start and brake.
    bad = []
    for j, h in enumerate(LEADS):
        use = CLOCK + h <= STEP * STEPS
        target = TIME[use] + h // STEP - 1
        mm, angle = motion_error(y["pose"][:, use, j], d.data["pose"][:, target])
        for r, t in np.argwhere(current(y, h)[:, use] & (angle > 90)):
            i = d.ids[r]
            age = int(y["age"][r, t])
            c = d.cases[i]
            bad.append(
                [
                    i,
                    c["pair"],
                    c["sign"],
                    d.index[r] + 1,
                    CLOCK[t],
                    h,
                    age,
                    int(age + h <= MAX_SPAN_MS),
                    rounded(angle[r, t]),
                    rounded(mm[r, t]),
                ]
            )
    write_csv(
        "long_gap_axes.csv",
        "id pair sign round issued_ms lead_ms age_ms short_allowed angle_deg center_mm",
        bad,
    )
    write_csv(
        "long_gap_offsets.csv",
        "mode rule id group pair sign round first_wrong_ms estimate true_offset_mm wrong_ticks",
        offsets,
    )
    write_csv(
        "long_gap_coverage.csv",
        "id pair sign phase_ms total_reports short_reports ever_wrong short_ever_wrong",
        [
            [
                i,
                c["pair"],
                c["sign"],
                c["mode"],
                counts[0, i],
                counts[1, i],
                int(wrong[0, i]),
                int(wrong[1, i]),
            ]
            for i, c in enumerate(d.cases)
        ],
    )
    output = {
        "protocol_sha256": digest(OUT / "protocol.json"),
        "deadline_ms": MAX_SPAN_MS,
        "long_gap": result,
    }
    save("long_gap", output, rows, errors, reversals)
    print(json.dumps(summary))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--diagnostics", action="store_true")
    REPORT.mkdir(parents=True, exist_ok=True)
    (diagnostics if p.parse_args().diagnostics else score)()
