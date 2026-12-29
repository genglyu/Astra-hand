"""Which failures are within reach of the current repertoire?

The barriers and crossed commands are diagnostics of the counterfactual grid.
Only the policy's actual decision counts as completion. All diagnostic scores are
computed without retraining on, or selecting a policy from, the held-out starts.
"""

import argparse
from pathlib import Path

import numpy as np
from relook_policy import infer
from scipy.stats import rankdata
from thumb_pause_data import write_csv
from thumb_room_census import SUBSTEPS
from thumb_room_evidence import decisions, effect
from thumb_room_grid import dataset
from thumb_room_policy import METHODS, PROFILES, frozen, labels, table


def barriers(ok, program, finger):
    """Partition the first unmet requirement, from a late choice to a new skill."""
    n = len(program)
    ix = np.arange(n)
    actual = ok[ix, program, finger].all(-1)
    at_hand = ok[ix, program].all(-1).any(-1)
    anywhere = ok.all(-1).any((1, 2))
    split = ok.any(2).all(-1).any(-1)
    clairvoyant = ok.any((1, 2)).all(-1)
    result = {
        "three": actual,
        "change_strike": at_hand & ~actual,
        "change_preparation": anywhere & ~at_hand,
        "need_later_information": split & ~anywhere,
        "need_advance_information": clairvoyant & ~split,
        "missing_in_grid": ~clairvoyant,
    }
    assert (np.stack(list(result.values())).sum(0) == 1).all()
    return result


def auc(y, score, seed):
    """Tie-corrected rank probability with a paired, per-step bootstrap."""
    y, score = np.asarray(y), np.asarray(score)
    if (
        y.ndim != 1
        or score.shape != y.shape
        or not np.isfinite(score).all()
        or not np.isin(y, (0, 1)).all()
    ):
        raise ValueError("expected finite scores and binary targets")
    y = y.astype(bool)
    n = len(y)
    row = {"n": n, "positive": int(y.sum()), "auc": "", "lower": "", "upper": ""}
    if not y.any() or y.all():
        return row

    def evaluate(target, prediction):
        p = target.sum(-1)
        use = (p > 0) & (p < n)
        ranks = (target * rankdata(prediction, axis=-1)).sum(-1)
        return (ranks - p * (p + 1) / 2)[use] / (p * (n - p))[use]

    estimate = evaluate(y[None, :], score[None, :])[0]
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(20):
        pick = rng.integers(n, size=(250, n))
        samples.append(evaluate(y[pick], score[pick]))
    lo, hi = np.quantile(np.concatenate(samples), [0.025, 0.975])
    return row | {
        k: round(float(v), 5)
        for k, v in (("auc", estimate), ("lower", lo), ("upper", hi))
    }


def diagnostic_scores(d, m, a):
    """Availability as predicted before moving, performance just before striking."""
    k = np.arange(len(d["x"]))
    p, j = a["program"], a["finger"]
    predicted = infer(m["future"], d["x"])[k, p]
    late = np.zeros(len(k))
    for i, model in enumerate(m["late"]):
        sl = p == i
        if sl.any():
            x = np.c_[d["x"][sl], d["late"][sl, i]]
            late[sl] = infer(model, x)[np.arange(sl.sum()), j[sl]]
    return predicted, late


def without_feedback(practice, d, program):
    """A matched learning baseline. The early policy shares a multi-output tree
    across programs. This diagnostic trains the same per-program architecture as
    the late selector, with the late features replaced by constants.
    """
    targets = labels(practice["hand"], practice["grid"])
    before = np.c_[practice["x"], np.zeros_like(practice["late"][:, 0])]
    now = np.c_[d["x"], np.zeros_like(d["late"][:, 0])]
    blind, constant = np.empty_like(program), np.empty_like(program)
    for i in range(len(PROFILES)):
        use = program == i
        if not use.any():
            continue
        response = targets[:, i]
        small = table(before, response)
        blind[use] = infer(small, now[use]).argmax(1)
        constant[use] = int(response.mean(0).argmax())
    return blind, constant


def analyze(folder, out):
    m = frozen(folder)
    d = dataset(folder, "assessment")
    ok = d["grid"][..., 0] == 1
    info, tests, ranks, cross = [], [], [], []
    policy = {k: decisions(d, m, k) for k in METHODS}
    chosen = policy["options"]
    k = np.arange(len(d["seed"]))
    p, j = chosen["program"], chosen["finger"]
    predicted, score = diagnostic_scores(d, m, chosen)
    blind, constant = without_feedback(dataset(folder, "practice"), d, p)
    for sub in SUBSTEPS:
        use = d["sub"] == sub
        for name, a in policy.items():
            parts = barriers(ok[use], a["program"][use], a["finger"][use])
            np.testing.assert_array_equal(parts["three"], a["three"][use])
            np.testing.assert_array_equal(parts["change_strike"], a["miss"][use])
            info.append(
                {
                    "sub": sub,
                    "method": name,
                    "n": int(use.sum()),
                    **{k: int(v.sum()) for k, v in parts.items()},
                }
            )
        for idx, (label, y, x, select) in enumerate(
            (
                ("early_common", chosen["common"], predicted, use),
                ("early_three", chosen["three"], predicted, use),
                ("late_three", chosen["three"], score, use),
                ("late_if_common", chosen["three"], score, use & chosen["common"]),
                ("late_if_nominal", chosen["three"], score, use & chosen["nominal"]),
            )
        ):
            ranks.append(
                {
                    "sub": sub,
                    "test": label,
                    **auc(y[select], x[select], [7389, sub, idx]),
                }
            )
        # Same preparation, three independently trained ways to ignore the last
        # 60 ms. These are retrospective estimates, not additional live trials.
        for name, other in [
            ("constant", constant),
            ("no_late", blind),
            ("early", policy["early"]["finger"]),
        ]:
            missing = ok[k, p, other].all(1)
            tests.append(
                {
                    "sub": sub,
                    "alternative": name,
                    "same_strike": int((j[use] == other[use]).sum()),
                    **effect(
                        chosen["three"][use], missing[use], [302, sub, len(tests)]
                    ),
                }
            )
        for name in ("old", "plain", "pose", "wide", "aim", "compact"):
            other = policy[name]
            # Hold the index adjustment constant as the thumb trajectory changes,
            # and vice versa. The cross terms may require unavailable information.
            cross.append(
                {
                    "sub": sub,
                    "alternative": name,
                    "n": int(use.sum()),
                    "neither": int(other["three"][use].sum()),
                    "thumb_only": int(ok[k, p, other["finger"]].all(1)[use].sum()),
                    "index_only": int(ok[k, other["program"], j].all(1)[use].sum()),
                    "both": int(chosen["three"][use].sum()),
                }
            )
    for name, data in [
        ("barriers", info),
        ("rank_ability", ranks),
        ("feedback", tests),
        ("crossed", cross),
    ]:
        write_csv(out / (name + ".csv"), data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    a = parser.parse_args()
    analyze(a.folder, a.folder)
