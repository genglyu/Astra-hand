"""Keep the opportunity to succeed separate from selecting a profitable strike."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from thumb_pause_data import write_csv
from thumb_room_census import SUBSTEPS, census, check
from thumb_room_grid import dataset
from thumb_room_motion import old
from thumb_room_policy import METHODS, PROFILES, choices, frozen


def classify(h, g, j, history):
    """Partition every start, including vetoes, without giving the oracle to the hand."""
    ok = g[..., 0] == 1
    selected = g[np.arange(len(g)), j]
    robust = ok.all(-1)
    common = robust.any(-1)
    separate = ok.any(1).all(1)
    go = h[:, 0] == 1
    admissible = go & (h[:, 1] == 1) & history
    used = (selected[:, :, 0] == 1).all(1)
    fields = {
        "unknown": ~go,
        "bad_start": go & ~admissible,
        "absent": admissible & ~separate,
        "split": admissible & separate & ~common,
        "miss": common & ~used,
        "three": used,
    }
    assert (np.stack(list(fields.values())).sum(0) == 1).all()
    assert (common <= admissible).all() and (used <= common).all()
    return fields | {
        "nominal": selected[:, 0, 0] == 1,
        "common": common,
        "count": robust.sum(-1),
        "limits": selected[:, 0, 1] == 0,
        "any_limit": (selected[:, :, 1] == 0).any(-1),
        "invalid": go & (h[:, 1] == 0),
    }


def decisions(data, m, method):
    p, j = choices(m, method, data).T
    ix = np.arange(len(p))
    h, g = data["hand"][ix, p], data["grid"][ix, p]
    fields = classify(h, g, j, data["history"])
    return fields | {
        "program": p,
        "finger": j,
        "distance_mm": h[:, 2],
        "tilt_deg": h[:, 3],
        "error_mrad": h[:, 4],
        "vy_mm_s": h[:, 11],
        "prep_rad": h[:, 16],
        "target_rad": h[:, 17],
        "travel_rad": g[ix, j, 0, 9],
    }


def initial(folder, sub):
    group = list(census(folder, [sub]))
    untouched = [r for c, r in group if not check(c, r)]
    settings = Counter((c[1], c[2], (c[0] - 6300000) % 3) for c, r in group)
    assert (
        len(group) == 4800 and len(settings) == 24 and set(settings.values()) == {200}
    )
    assert all(r["stamp"] == "0" and r["used"] == "0" for c, r in group)
    return {
        "starts": len(group),
        "hold": sum(int(r["hold"]) for c, r in group),
        "first": sum(int(r["first"]) for c, r in group),
        "extra": 0,
        "extra_requests": 0,
        "regrip": sum(int(r["regrip"]) for c, r in group),
        "prior_regrip_stop": sum(int(r["regrip"]) for r in untouched),
        "n": len(group) - len(untouched),
        "untouched_ok": sum(int(r["ok"]) for r in untouched),
        "untouched_unknown": sum(r["outcome"] == "unknown" for r in untouched),
        "untouched_invalid": sum(r["restored"] == "0" for r in untouched),
        "untouched_limits": sum(r["safe"] == "0" for r in untouched),
        "original_ok": sum(int(r["ok"]) for c, r in group),
    }


def summary(a, mask, base):
    assert base["n"] == int(mask.sum())
    out = {}
    for k, v in a.items():
        if k in ("program", "finger"):
            continue
        values = v[mask]
        if values.dtype.kind == "f":
            out[k] = (
                round(float(np.nanmean(values)), 6) if np.isfinite(values).any() else ""
            )
        else:
            out[k] = int(values.sum())
    for i, key in enumerate(PROFILES):
        out["prep_" + key] = int((a["program"][mask] == i).sum())
    out["whole_ok"] = base["untouched_ok"] + out["nominal"]
    for k in ("unknown", "invalid", "limits"):
        out["whole_" + k] = base["untouched_" + k] + out[k]
    return out


def effect(a, b, seed):
    a, b = np.asarray(a), np.asarray(b)
    if (
        a.ndim != 1
        or a.shape != b.shape
        or not a.size
        or not np.isin([a, b], (0, 1)).all()
    ):
        raise ValueError("paired binary observations required")
    d = a.astype(int) - b.astype(int)
    n = len(d)
    w, l = int((d > 0).sum()), int((d < 0).sum())
    p = float(binomtest(w, w + l).pvalue) if w + l else 1.0
    # Resample starts, with the two methods on each start kept together.
    draws = np.random.default_rng(seed).multinomial(
        n, [w / n, l / n, (n - w - l) / n], size=20000
    )
    lo, hi = np.quantile((draws[:, 0] - draws[:, 1]) * 100 / n, [0.025, 0.975])
    return {
        "n": n,
        "before": int(b.sum()),
        "after": int(a.sum()),
        "wins": w,
        "losses": l,
        "pp": round(100 * (w - l) / n, 4),
        "lower": round(float(lo), 4),
        "upper": round(float(hi), 4),
        "p": p,
        "holm": "",
    }


def breakdown(a, b, mask):
    """Credit new successes and losses to changed availability vs choice."""
    w = mask & a["three"] & ~b["three"]
    l = mask & b["three"] & ~a["three"]
    return {
        "new_option": int((w & ~b["common"]).sum()),
        "new_choice": int((w & b["common"]).sum()),
        "lost_option": int((l & ~a["common"]).sum()),
        "lost_choice": int((l & a["common"]).sum()),
    }


def comparisons(settings, sub, mask):
    result = []
    for u, v in [
        ("options", "plain"),
        ("options", "old"),
        ("options", "aim"),
        ("options", "early"),
        ("options", "wide"),
        ("options", "compact"),
        ("options", "retune"),
        ("options", "pose"),
        ("wide", "plain"),
        ("pose", "plain"),
        ("retune", "old"),
        ("compact", "old"),
        ("aim", "old"),
        ("fixed", "old"),
        ("calibrated", "old"),
    ]:
        a, b = settings[u], settings[v]
        for field in ("three", "nominal", "common"):
            r = effect(a[field][mask], b[field][mask], [67249, sub, len(result)])
            split = breakdown(a, b, mask)
            if field == "three":
                assert split["new_option"] + split["new_choice"] == r["wins"]
                assert split["lost_option"] + split["lost_choice"] == r["losses"]
            else:
                split = dict.fromkeys(split, "")
            result.append(
                {
                    "sub": sub,
                    "after_method": u,
                    "before_method": v,
                    "field": field,
                    **r,
                    **split,
                }
            )
    if sub == 2:
        primary = [
            r
            for r in result
            if r["field"] == "three"
            and r["after_method"] == "options"
            and r["before_method"] in ("old", "plain")
        ]
        i, j = sorted(primary, key=lambda r: r["p"])
        i["holm"] = min(1.0, 2 * i["p"])
        j["holm"] = max(i["holm"], j["p"])
    return result


def cross(d, settings):
    seed, sub = d["seed"], d["sub"]
    matched = sorted(set.intersection(*(set(seed[sub == s]) for s in SUBSTEPS)))
    index = {(s, c): i for i, (s, c) in enumerate(zip(sub, seed, strict=True))}
    assert len(index) == len(seed)
    ids = np.array([[index[s, c] for c in matched] for s in SUBSTEPS])
    assert len(matched) > 0
    # Physical repeatability across numerical settings. A method can select
    # different thumb and index actions at different steps from new observations.
    rows = []
    for name, a in settings.items():
        mask = a["three"][ids].sum(0)
        p = a["program"][ids]
        # Two programs can choose the exact same physical command.
        # Count identical coefficients and index corrections, irrespective of name.
        prev = np.array([old(int(x[-16:].argmax()))[0] for x in d["x"]])
        coeff = np.where((p == 0)[..., None], prev[ids], d["params"][p - 1])
        rows.append(
            {
                "method": name,
                "n": len(matched),
                "all_nominal": int(a["nominal"][ids].all(0).sum()),
                "all_common": int(a["common"][ids].all(0).sum()),
                **{f"passed_{i}": int((mask == i).sum()) for i in range(4)},
                "same_selection": int(
                    (
                        (np.ptp(coeff, axis=0) == 0).all(-1)
                        & (np.ptp(a["finger"][ids], axis=0) == 0)
                    ).sum()
                ),
            }
        )
    return rows


def stages(d, a, use):
    """Count individual and joint requirements, without ordering the failures."""
    p, j = a["program"][use], a["finger"][use]
    selected = d["grid"][np.flatnonzero(use), p, j]
    known = np.isfinite(selected[:, 0, 1])
    assert np.array_equal(~known, a["unknown"][use])
    values = {
        "n": len(selected),
        "launched": int(known.sum()),
        "eligible": int((known & ~a["bad_start"][use]).sum()),
    }
    for mode, limit in (("nominal", 1), ("three", 3)):
        data = selected[:, :limit]
        for key in ("safe", "turn", "solo", "stable", "ok"):
            values[f"{mode}_{key}"] = int(
                (data[..., list(d["effects"]).index(key)] == 1).all(1).sum()
            )
        assert values[f"{mode}_ok"] == a[mode][use].sum()
    for key in ("degrees", "coast_deg"):
        series = selected[known, 0, list(d["effects"]).index(key)]
        values["median_" + key] = (
            round(float(np.median(series)), 5) if len(series) else ""
        )
    return values


def summarize(folder, out):
    d = dataset(folder, "assessment")
    model = frozen(folder)
    settings = {k: decisions(d, model, k) for k in METHODS}
    summary_rows, tests, assignments, criteria = [], [], [], []
    for sub in SUBSTEPS:
        use = d["sub"] == sub
        base = initial(folder, sub)
        for method, a in settings.items():
            stats = summary(a, use, base)
            if method == "old":
                assert stats["whole_ok"] == base["original_ok"]
            summary_rows.append({"sub": sub, "method": method, **base, **stats})
            criteria.append({"sub": sub, "method": method, **stages(d, a, use)})
        tests.extend(comparisons(settings, sub, use))
    for i, (seed, sub) in enumerate(zip(d["seed"], d["sub"], strict=True)):
        for name, a in settings.items():
            assignments.append(
                {
                    "seed": seed,
                    "sub": sub,
                    "method": name,
                    **{k: int(v[i]) for k, v in a.items() if v.dtype.kind != "f"},
                }
            )
    for k, table in [
        ("results", summary_rows),
        ("paired", tests),
        ("choices", assignments),
        ("matched", cross(d, settings)),
        ("criteria", criteria),
    ]:
        write_csv(out / (k + ".csv"), table)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    summarize(a.folder, a.folder)
