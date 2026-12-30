"""Retrospective low-score warnings, with no effect on actions or clearance."""

import argparse
from pathlib import Path

import numpy as np
from relook_policy import infer
from thumb_pause_data import write_csv
from thumb_room_census import SUBSTEPS
from thumb_room_evidence import classify, decisions
from thumb_room_grid import dataset, load
from thumb_room_information import auc, diagnostic_scores
from thumb_room_policy import METHODS, PROFILES, frozen, parameters
from thumb_room_sim import DENSE
from thumb_room_stress import manifest, verify


def threshold(calibration):
    """At most a fifth strictly below this value in the pooled calibration set."""
    a = np.asarray(calibration, float)
    if a.ndim != 1 or not len(a) or not np.isfinite(a).all():
        raise ValueError("missing calibration scores")
    return float(np.sort(a)[len(a) // 5])


def counts(scores, boundary, selected, unknown, ok):
    # A low score forecasts failure. No veto is graded as an observed failure.
    mask = selected & ~unknown
    low = scores < boundary
    return {
        "selected": int(selected.sum()),
        "unknown": int((selected & unknown).sum()),
        "alerts": int((selected & low).sum()),
        "alerts_unknown": int((selected & low & unknown).sum()),
        "warned_fail": int((mask & low & ~ok).sum()),
        "warned_pass": int((mask & low & ok).sum()),
        "missed_fail": int((mask & ~low & ~ok).sum()),
        "unwarned_pass": int((mask & ~low & ok).sum()),
    }


def scores(d, m):
    a = decisions(d, m, "options")
    # The early score reads only the chosen preparation and the history at +40.
    # The late score includes feedback from this preparation, ending at +110.
    return a, diagnostic_scores(d, m, a)


def routes(p, j, prior_j, early, late):
    """A prior thumb decision is usable only before the first preparation pulse."""
    everyone = np.ones_like(early)
    for name, tick, trigger in (
        ("continue", 40, ~everyone),
        ("prior", 40, everyone),
        ("finger", 110, everyone),
        ("early", 40, early),
        ("wait", 110, early),
        ("late", 110, late),
        ("confirm", 110, early & late),
    ):
        prep = np.where(trigger, 0, p) if tick == 40 else p
        yield name, tick, trigger, prep, np.where(trigger, prior_j, j)


def reversion(d, m, a, low):
    prior = decisions(d, m, "old")
    p, j = a["program"], a["finger"]
    assert not prior["program"].any()
    ix = np.arange(len(p))
    same = np.array(
        [
            parameters(m, i, x) == parameters(m, 0, x)
            for i, x in zip(p, d["x"], strict=True)
        ]
    )
    common = (d["grid"][..., 0] == 1).all(-1)
    before = d["grid"][ix, p, j]
    # Opportunity bounds are computed only after the route has been chosen.
    for name, tick, trigger, prep, finger in routes(p, j, prior["finger"], *low):
        if tick == 110:
            np.testing.assert_array_equal(p, prep)
        changed = ((prep != p) & ~same) | (finger != j)
        assert (changed <= trigger).all()
        b = classify(d["hand"][ix, prep], d["grid"][ix, prep], finger, d["history"])
        after = d["grid"][ix, prep, finger]
        lost = ((before[..., 0] == 1) & (after[..., 0] != 1)).any(-1)
        added = ((before[..., 1] != 0) & (after[..., 1] == 0)).any(-1)
        available = common.any((1, 2)) if tick == 40 else common[ix, p].any(1)
        for sub in SUBSTEPS:
            sl = d["sub"] == sub
            wins = b["three"] & ~a["three"]
            can_fix = trigger & ~a["three"] & available
            assert (wins <= can_fix).all()
            yield {
                "sub": sub,
                "rule": name,
                "tick_ms": tick,
                "n": int(sl.sum()),
                "trigger": int(trigger[sl].sum()),
                "changed": int(changed[sl].sum()),
                "trigger_failed_three": int((trigger & ~a["three"])[sl].sum()),
                "possible_repair": int(can_fix[sl].sum()),
                "nominal": int(b["nominal"][sl].sum()),
                "nominal_gains": int((b["nominal"] & ~a["nominal"])[sl].sum()),
                "nominal_losses": int((a["nominal"] & ~b["nominal"])[sl].sum()),
                "three": int(b["three"][sl].sum()),
                "gains": int(wins[sl].sum()),
                "losses": int((a["three"] & ~b["three"])[sl].sum()),
                "unknown": int(b["unknown"][sl].sum()),
                "invalid": int(b["invalid"][sl].sum()),
                "any_limit": int(b["any_limit"][sl].sum()),
                "any_lost_point": int(lost[sl].sum()),
                "added_limit": int(added[sl].sum()),
            }


def signals(x, m):
    """Read only the early inputs. No arm of this comparison sees later samples."""
    future = infer(m["future"], x)
    early = infer(m["early"], x).reshape(len(x), len(PROFILES), 7)
    selected = future.argmax(1)
    here = early[np.arange(len(x)), selected].max(1)
    return future.max(1), here - early.max((1, 2))


def compare_signals(cal, d, m, results):
    reference = signals(cal["x"], m)
    seen = signals(d["x"], m)
    before, other = [results[:, METHODS.index(name)] for name in ("options", "aim")]
    changed = (before[..., 0] != other[..., 0]).any(1)
    for rule in ("options", "risk", "gain", "aim"):
        if rule in ("risk", "gain"):
            idx = int(rule == "gain")
            cutoff = threshold(reference[idx])
            use = seen[idx] < cutoff
            assert not idx or (seen[idx][use] < 0).all()
            ncal = (reference[idx] < cutoff).sum()
        else:
            cutoff = ""
            use = np.full(len(before), rule == "aim")
            ncal = len(cal["x"]) if rule == "aim" else 0
        # Select the entire physical branch, including its own feedback and
        # chosen strike. No splicing of evidence after a change of preparation.
        chosen = np.where(use[:, None, None], other, before)
        y = chosen[..., 0] == 1
        current = y[:, :3].all(1)
        baseline = (before[:, :3, 0] == 1).all(1)
        for sub in SUBSTEPS:
            sl = d["sub"] == sub
            yield {
                "sub": sub,
                "rule": rule,
                "threshold": cutoff,
                "cal_use": int(ncal),
                "n": int(sl.sum()),
                "use_aim": int(use[sl].sum()),
                "changed_any_outcome": int((use & changed)[sl].sum()),
                "nominal": int(y[sl, 0].sum()),
                "three": int(current[sl].sum()),
                "gains": int((current & ~baseline)[sl].sum()),
                "losses": int((baseline & ~current)[sl].sum()),
                "nine": int(y[sl, : len(DENSE)].all(1).sum()),
                "all": int(y[sl].all(1).sum()),
                "any_limit": int((chosen[sl, :3, 1] == 0).any(1).sum()),
                "any_limit_extended": int((chosen[sl, :, 1] == 0).any(1).sum()),
                "unknown": int(np.isnan(chosen[sl, 0, 1]).sum()),
            }


def summarize(folder, out):
    m = frozen(folder)
    cal = dataset(folder, "calibration")
    _, prior = scores(cal, m)
    d = dataset(folder, "assessment")
    a, current = scores(d, m)
    all_checks = verify(load(folder / "stress.npz"), d, manifest(d, m))
    g = all_checks[:, METHODS.index("options")]
    nominal, three, all_ok = a["nominal"], a["three"], (g[..., 0] == 1).all(1)
    np.testing.assert_array_equal(g[:, 0, 0], nominal)
    np.testing.assert_array_equal(g[:, :3, 0].min(1), three)
    full = np.ones_like(nominal)
    tests = (
        ("nominal", full, nominal),
        ("three", full, three),
        ("all", full, all_ok),
        ("three_after_nominal", nominal, three),
        ("all_after_three", three, all_ok),
    )
    result = []
    for tick, reference, score in zip((40, 110), prior, current, strict=True):
        limit = threshold(reference)
        for sub in SUBSTEPS:
            for idx, (label, group, ok) in enumerate(tests):
                selected = group & (d["sub"] == sub)
                known = selected & ~a["unknown"]
                row = counts(score, limit, selected, a["unknown"], ok)
                rank = auc(ok[known], score[known], [68270, sub, idx])
                assert rank["positive"] == row["warned_pass"] + row["unwarned_pass"]
                assert rank["n"] == row["selected"] - row["unknown"]
                assert (
                    row["alerts"]
                    == row["alerts_unknown"] + row["warned_fail"] + row["warned_pass"]
                )
                result.append(
                    {
                        "tick_ms": tick,
                        "sub": sub,
                        "target": label,
                        "threshold": limit,
                        "calibration": len(reference),
                        "cal_alerts": int((reference < limit).sum()),
                        **row,
                        **rank,
                    }
                )
    write_csv(out / "warnings.csv", result)
    low = [x < threshold(y) for x, y in zip(current, prior, strict=True)]
    write_csv(out / "reversion.csv", list(reversion(d, m, a, low)))
    write_csv(out / "routing.csv", list(compare_signals(cal, d, m, all_checks)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    summarize(args.folder, args.folder)
