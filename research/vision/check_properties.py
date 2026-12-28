"""All issued predictions, signs and property errors, scored after execution.

Continuous diagnostics remain distinct from the phase-balanced validation.
There is no fitting, controller update or outcome-dependent truncation here.
"""

import argparse
import json
from collections import defaultdict

import numpy as np
from calibrated import calibrated_model, gain
from check_partial import analyze, data_for, save
from confidence import current, signed_offset
from dataset import REPORT, Trials, closed, desk, read_rows
from evaluate import motion_error, rounded, write_csv
from observer import LEADS, STEP, STEPS, TIME, replay
from property_filter import (
    CLOCK,
    COEFFICIENTS,
    FIELDS,
    STAGE,
    combine,
    digest,
    evidence,
    load_weights,
)
from shifted import OUT, manifest, tasks


def load_trial(folder=OUT, protocol_fn=manifest):
    protocol = json.loads((folder / "protocol.json").read_text())
    assert protocol == protocol_fn()
    rows = read_rows(folder / "results.jsonl")
    records, arrays = [], defaultdict(list)
    for (i, case, sign, phase), row in zip(tasks(protocol), rows, strict=True):
        assert row["group"] == case["group"] and row["pair"] == case["pair"]
        assert row["mode"] == phase and row["sign"] == sign
        with np.load(folder / f"{i:04d}.npz") as z:
            assert row == json.loads(str(z["meta"]))
            np.testing.assert_array_equal(z["repeat"], [False, True, True])
            np.testing.assert_array_equal(z["d"][1:, 0], z["d"][:-1, 1])
            np.testing.assert_array_equal(z["d"][1:, 1], z["d"][1:, 0])
            for key in z.files:
                if key != "meta":
                    arrays[key].append(z[key])
        for j, part in enumerate(row["rows"]):
            records.append(
                {
                    "id": i,
                    "index": j,
                    "prefix": part["prefix_safe"],
                    "reasons": part["reasons"],
                    "z": row["z"],
                }
            )
    return Trials(rows, records, {k: np.concatenate(v) for k, v in arrays.items()})


def predictions(d):
    model, calibration = calibrated_model()
    y = replay(model, d.data["q"], d.data["u"], d.data["px"], d.data["repeat"])
    y["width"] *= gain(calibration, CLOCK, y["age"])
    return y


def direction(d, y, name, errors):
    summary = {}
    for j, h in enumerate(LEADS):
        use = CLOCK + h <= STEP * STEPS
        target = TIME[use] + h // STEP - 1
        mm, deg = motion_error(y["pose"][:, use, j], d.data["pose"][:, target])
        show = current(y, h)[:, use]
        bad = show & (deg > 90)
        summary[str(h)] = {
            "possible": int(show.size),
            "reported": int(show.sum()),
            "reported_placements": int(d.scatter(show.any(1)).any(1).sum()),
            "reversals": int(bad.sum()),
            "any_reversal": int(d.scatter(bad.any(1)).any(1).sum()),
            "in_start": int(bad[:, CLOCK[use] < 240].sum()),
            "in_brake": int(bad[:, CLOCK[use] >= 2640].sum()),
        }
        for r, t in np.argwhere(bad):
            i = d.ids[r]
            c = d.cases[i]
            errors.append(
                [
                    name,
                    i,
                    c["group"],
                    c["pair"],
                    c["sign"],
                    d.index[r] + 1,
                    CLOCK[t],
                    h,
                    rounded(deg[r, t]),
                    rounded(mm[r, t]),
                    int(y["age"][r, t]),
                ]
            )
    return summary


def sign_check(d, sign, name, rule, errors):
    active = sign != 0
    bad = active & (sign != np.sign(d.z[:, 1, None]))
    switched = (sign.min(1) < 0) & (sign.max(1) > 0)
    seen = d.scatter(active.any(1)).any(1)
    wrong = d.scatter(bad.any(1)).any(1)
    first_wrong = d.scatter(bad.any(1)).argmax(1)
    for i in np.flatnonzero(wrong):
        c = d.cases[i]
        (r,) = np.flatnonzero((d.ids == i) & (d.index == first_wrong[i]))
        t = bad[r].argmax()
        errors.append(
            [
                name,
                rule,
                i,
                c["group"],
                c["pair"],
                c["sign"],
                d.index[r] + 1,
                CLOCK[t],
                int(sign[r, t]),
                rounded(d.z[r, 1]),
                int(bad[d.ids == i].sum()),
            ]
        )
    result = {
        "reported": int(seen.sum()),
        "silent": int((~seen).sum()),
        "ever_wrong": int(wrong.sum()),
        "ever_wrong_abs_6_or_more": int(
            d.scatter(bad.any(1) & (abs(d.z[:, 1]) >= 6)).any(1).sum()
        ),
        "switched_in_round": int(d.scatter(switched).any(1).sum()),
        "both_always_correct": int((seen & ~wrong)[d.pairs].all(1).sum()),
        "pairs_with_error": int(wrong[d.pairs].any(1).sum()),
        "reported_ticks": int(active.sum()),
        "wrong_ticks": int(bad.sum()),
    }
    if not wrong.any() and seen.any():
        result["zero_false_pair_upper95"] = rounded(1 - 0.05 ** (1 / len(d.pairs)))
    return result


def save_errors(prefix, axes, offsets):
    write_csv(
        prefix + "_axes.csv",
        "mode id group pair sign round issued_ms lead_ms angle_deg center_mm age_ms",
        axes,
    )
    write_csv(
        prefix + "_offsets.csv",
        "mode rule id group pair sign round first_wrong_ms estimate true_offset_mm wrong_ticks",
        offsets,
    )


def continuous():
    data, axes, offsets = {}, [], []
    for name in (
        "natural",
        "one_side",
        "no_image",
        "strict",
        "half",
        "triplet",
        "desk",
    ):
        if name == "desk":
            d = desk()
        elif name in ("strict", "half", "triplet"):
            d = data_for("partial", name)
        else:
            d = closed(name)
        y = predictions(d)
        data[name] = {
            "pairs": len(d.pairs),
            "placements": d.n,
            "rounds": len(d.ids),
            "axes": direction(d, y, name, axes),
            "sign": sign_check(d, signed_offset(y), name, "direct", offsets),
        }
        print(name, data[name]["sign"], flush=True)
    (REPORT / "continuous.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )
    save_errors("continuous", axes, offsets)


def diff(d, a, b, valid):
    """Paired difference conditional on eligibility without changing trial count."""
    delta = np.where(valid, a - b, 0)
    return [rounded(delta.sum() / valid.sum()), *d.interval(delta, valid)]


def at_tick(d, y, truth, x, valid, values, signs, r, t, subset):
    use = valid[:, r, t] & subset
    correct = np.sign(truth[:, 1])
    result = {"placements": int(subset.sum()), "eligible": int(use.sum())}
    shown = (signs[:, r, t] != 0) & subset
    bad = shown & (signs[:, r, t] != correct)
    result.update(
        reported=int(shown.sum()),
        wrong=int(bad.sum()),
        pairs_both_correct=int((shown & ~bad)[d.pairs].all(1).sum()),
    )
    if not use.any():
        return result
    candidates = {
        k: x[:, r, t, :, j] for j, k in enumerate(("initial", "actor", "observer_mean"))
    }
    candidates["instant"] = y["properties"][r::3, t, :][:, [1, 0, 2]]
    candidates["combined"] = values[:, r, t]
    err = {k: np.abs(v - truth) for k, v in candidates.items()}
    result["mae"] = {k: [rounded(q) for q in v[use].mean(0)] for k, v in err.items()}
    result["compared_with_actor"] = [
        diff(d, err["combined"][:, j], err["actor"][:, j], use) for j in range(3)
    ]
    if shown.any():
        result["offset_mae_when_reported"] = rounded(err["combined"][shown, 1].mean())
    return result


def shifted():
    d = load_trial()
    assert d.n == 288 and len(d.ids) == 864
    y = predictions(d)
    x, valid = evidence(y, d.data["d"])
    values, choice = combine(x, load_weights()[STAGE])
    signs = np.where(valid, choice, 0)
    # Agreement with the fixed initial estimate prevents sign changes even
    # across rounds. It cannot rule out a consistently wrong initial estimate.
    seq = signs.reshape(d.n, -1)
    assert not ((seq.min(1) < 0) & (seq.max(1) > 0)).any()
    truth = d.z[::3]
    np.testing.assert_array_equal(d.z, np.repeat(truth, 3, axis=0))
    axes, offsets, rows, errors, reversals = [], [], [], [], []
    active = signed_offset(y)
    phase = np.array([r["mode"] for r in d.cases])
    result = analyze(d, "shifted", rows, errors, reversals)
    result["all_ticks"] = direction(d, y, "shifted", axes)
    # Match the first allowed tick separately and then isolate the extra
    # requirement for agreement. Reuse identical observations at each step.
    delayed = np.where(CLOCK >= 240, active, 0)
    mixed = np.where(valid & (abs(values[..., 1]) >= 6), np.sign(values[..., 1]), 0)
    result["continuous_sign"] = {
        "direct": sign_check(d, active, "shifted", "direct", offsets),
        "after_entry": sign_check(d, delayed, "shifted", "after_entry", offsets),
        "weighted_only": sign_check(
            d, mixed.reshape(-1, STEPS), "shifted", "weighted_only", offsets
        ),
        "agreement": sign_check(
            d, signs.reshape(-1, STEPS), "shifted", "agreement", offsets
        ),
    }
    # Include full paired uncertainty for the sign coverage and error tradeoff.
    issued = active.reshape(d.n, -1)
    send_agree = (seq != 0).any(1)
    err_agree = (seq * np.sign(truth[:, 1, None]) < 0).any(1)
    send_first = (issued != 0).any(1)
    err_first = (issued * np.sign(truth[:, 1, None]) < 0).any(1)
    result["continuous_sign"]["change_pp"] = {}
    for key, a, b in (
        ("any_report", send_agree, send_first),
        ("ever_wrong", err_agree, err_first),
    ):
        gap = 100 * (a.astype(float) - b)
        result["continuous_sign"]["change_pp"][key] = [
            rounded(gap.mean()),
            *d.interval(gap),
        ]
    for key, other in (("after_entry", delayed), ("weighted_only", mixed)):
        other = other.reshape(d.n, -1)
        show = (other != 0).any(1)
        wrong = (other * np.sign(truth[:, 1, None]) < 0).any(1)
        for field, a, b in (
            ("any_report", send_agree, show),
            ("ever_wrong", err_agree, wrong),
        ):
            gap = 100 * (a.astype(float) - b)
            result["continuous_sign"]["change_pp"][field + "_vs_" + key] = [
                rounded(gap.mean()),
                *d.interval(gap),
            ]
    result["phase_ms"] = {}
    for p in range(0, 480, 40):
        m = phase == p
        assert m.sum() == 24
        run = [r for c in np.array(d.cases, dtype=object)[m] for r in c["rows"]]
        result["phase_ms"][str(p)] = {
            "placements": int(m.sum()),
            "masked_frames": sum(r["masked"] for r in run),
            "accepted_masked": sum(r["accepted_masked"] for r in run),
            "reported": int(send_agree[m].sum()),
            "any_wrong": int(err_agree[m].sum()),
            "within_3": int(d.scatter(d.qualified)[m].any(1).sum()),
        }
    groups = {
        "all": np.ones(d.n, bool),
        "opposite": d.groups == "opposite",
        "mixed": d.groups == "mixed",
        "stress": d.groups == "stress",
        "abs_under_6": np.abs(truth[:, 1]) < 6,
        "abs_6_or_more": np.abs(truth[:, 1]) >= 6,
    }
    result["properties"] = {}
    for g, subset in groups.items():
        out = result["properties"][g] = {}
        ever = send_agree & subset
        out["ever"] = {
            "placements": int(subset.sum()),
            "reported": int(ever.sum()),
            "wrong": int((err_agree & subset).sum()),
        }
        for r, ms in ((0, 240), (0, 720), (0, 3340), (1, 3340), (2, 3340)):
            # Subgroups report first update and coverage to avoid multiplying
            # dependent comparisons with very sparse late samples.
            if g != "all" and ms != 720:
                continue
            out[f"round{r + 1}_ms{ms}"] = at_tick(
                d, y, truth, x, valid, values, signs, r, ms // STEP, subset
            )
    summary = {
        "protocol_sha256": digest(OUT / "protocol.json"),
        "property_weights_sha256": digest(COEFFICIENTS),
        "fields": FIELDS,
        "shifted": result,
    }
    save("shifted", summary, rows, errors, reversals)
    save_errors("shifted", axes, offsets)
    write_csv(
        "shifted_signs.csv",
        "id group pair sign phase_ms true_offset_mm direct ever_wrong agreement agreement_wrong sign_at_720",
        [
            [
                i,
                c["group"],
                c["pair"],
                c["sign"],
                phase[i],
                rounded(truth[i, 1]),
                int(send_first[i]),
                int(err_first[i]),
                int(send_agree[i]),
                int(err_agree[i]),
                signs[i, 0, 720 // STEP],
            ]
            for i, c in enumerate(d.cases)
        ],
    )
    print(result["continuous_sign"])
    print(result["properties"]["all"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("trial", choices=("continuous", "shifted"))
    args = p.parse_args()
    REPORT.mkdir(parents=True, exist_ok=True)
    (continuous if args.trial == "continuous" else shifted)()
