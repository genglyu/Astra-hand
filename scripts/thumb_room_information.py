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
from thumb_room_policy import METHODS, PROFILES, compact, frozen, labels, table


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


def resolution(d):
    """Same starting seed, same fixed reference, different physics substeps.

    Exclude the dynamic 'original' thumb adjustment. Equal profile names alone
    do not guarantee the same command there. Keep only unique fixed profiles.
    """
    groups = {
        sub: {int(d["seed"][i]): i for i in np.flatnonzero(d["sub"] == sub)}
        for sub in SUBSTEPS
    }
    unique = np.unique(d["params"], axis=0, return_index=True)[1] + 1
    for steps in ((1, 2), (2, 4), (1, 4), SUBSTEPS):
        seeds = [set(groups[sub]) for sub in steps]
        matched = sorted(set.intersection(*seeds))
        ids = np.array([[groups[sub][seed] for seed in matched] for sub in steps], int)
        ok = d["grid"][..., 0][ids][:, :, unique] == 1
        ready = d["hand"][..., 0][ids][:, :, unique] == 1
        for label, tests in (("nominal", ok[..., 0]), ("three", ok.all(-1))):
            # Each index into the last two axes denotes exactly the same
            # desired joint targets for every substep on this seed.
            each = tests.any((2, 3)).all(0)
            common = tests.all(0).any((1, 2))
            assert (common <= each).all()
            comparable = np.broadcast_to(ready.all(0)[..., None], tests.shape[1:])
            change = comparable & tests.any(0) & ~tests.all(0)
            yield {
                "steps": "+".join(map(str, steps)),
                "field": label,
                "any_reached": len(set.union(*seeds)),
                "matched": len(matched),
                "menu": tests.shape[2] * tests.shape[3],
                "solvable_each": int(each.sum()),
                "same_solution": int(common.sum()),
                "different_only": int((each & ~common).sum()),
                "commands_all_launched": int(comparable.sum()),
                "commands_changed_outcome": int(change.sum()),
                "starts_with_change": int(change.any((1, 2)).sum()),
            }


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


def alternatives(practice, d, program):
    """A matched learning baseline. The early policy shares a multi-output tree
    across programs. This diagnostic trains the same per-program architecture as
    the late selector, with the late features replaced by constants.
    """
    targets = labels(practice["hand"], practice["grid"])
    before = np.c_[practice["x"], np.zeros_like(practice["late"][:, 0])]
    now = np.c_[d["x"], np.zeros_like(d["late"][:, 0])]
    answers = {
        k: np.empty_like(program)
        for k in ("no_late", "constant", "state", "plus_state")
    }
    for i in range(len(PROFILES)):
        use = program == i
        if not use.any():
            continue
        response = targets[:, i]
        answers["constant"][use] = int(response.mean(0).argmax())
        # Privileged diagnostics only, 10 ms later than the last true choice,
        # before applying the unknown velocity impulse. Never called by control.
        truth, test = practice["hand"][:, i, 2:16], d["hand"][use, i, 2:16]
        hist = np.c_[practice["x"], practice["late"][:, i]]
        seen = np.c_[d["x"][use], d["late"][use, i]]
        for name, x, z in [
            ("no_late", before, now[use]),
            ("state", truth, test),
            ("plus_state", np.c_[hist, truth], np.c_[seen, test]),
        ]:
            answers[name][use] = infer(table(x, response), z).argmax(1)
    return answers


def sensors(practice, d, baseline):
    """Train smaller alternatives on fixed earlier starts only. Initial imaging
    and the decision to regrip are still in force, even with a pad-only selector.
    """
    x, z = compact(practice["x"]), compact(d["x"])
    y = labels(practice["hand"], practice["grid"])[:, 1:].reshape(len(x), 35)
    menu = {
        "constant": [],
        "first_load": [1, 2, 3],
        "last_load": [4, 5, 6],
        "first_image": [7, 8, 9],
        "first_load_image": [1, 2, 3, 7, 8, 9],
        "all_pads": [1, 2, 3, 4, 5, 6],
        "compact": list(range(12)),
    }
    for name, columns in menu.items():
        if columns:
            model = table(x[:, columns], y, small=True)
            code = infer(model, z[:, columns]).argmax(1)
        else:
            code = np.full(len(z), y.mean(0).argmax())
        p, j = code // 7 + 1, code % 7
        if name == "compact":
            np.testing.assert_array_equal(p, baseline["program"])
            np.testing.assert_array_equal(j, baseline["finger"])
        ix = np.arange(len(z))
        grid = d["grid"][ix, p, j]
        h = d["hand"][ix, p]
        for sub in SUBSTEPS:
            sl = d["sub"] == sub
            a = grid[sl]
            b = baseline["three"][sl]
            passed = a[..., 0].min(-1) == 1
            yield {
                "sub": sub,
                "method": name,
                "n": int(sl.sum()),
                "inputs": len(columns),
                "three": int(passed.sum()),
                "nominal": int(a[:, 0, 0].sum()),
                "wins": int((passed & ~b).sum()),
                "losses": int((~passed & b).sum()),
                "unknown": int((h[sl, 0] == 0).sum()),
                "invalid": int((h[sl, 0] * (1 - h[sl, 1])).sum()),
                "any_limit": int((a[..., 1] == 0).any(-1).sum()),
                "actions": len(set(code[sl])),
            }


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
    practice = dataset(folder, "practice")
    others = alternatives(practice, d, p)
    others["early"] = policy["early"]["finger"]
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
        # Retrospective estimates only, never additional live trials.
        for name, other in others.items():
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
        ("sensors", list(sensors(practice, d, policy["compact"]))),
        ("resolution", list(resolution(d))),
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
