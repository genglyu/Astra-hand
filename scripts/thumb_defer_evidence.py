"""Paired evidence for the duration/permission study, including losses and vetoes."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from thumb_defer_audit import verify
from thumb_defer_check import validate
from thumb_defer_compare import NONE, alternatives
from thumb_defer_fit import outcomes, sha
from thumb_defer_folds import VARIANTS
from thumb_defer_live import edition
from thumb_defer_memory import save as small_memory
from thumb_defer_sim import data
from thumb_defer_source import CLOCKS, COUNT, ROOM, new_rows
from thumb_defer_transfer import DELAY, PHASES, choices, load
from thumb_defer_window import window
from thumb_relook_data import REPORT
from thumb_room_evidence import effect

SUBS = (1, 2, 4)
FOCUS = (
    "fixed_0",
    "fixed_aim",
    "instant",
    "fixed_5",
    "fixed_10",
    "local",
    "gain",
    "risk",
    "ready",
    "photo",
    "included",
    "excluded_local",
    "excluded",
    "excluded_risk",
    "excluded_ready",
    "excluded_photo",
    "fresh",
)


def plain(x):
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    raise TypeError(type(x))


def table(path, records):
    with path.open("w") as out:
        writer = csv.DictWriter(out, list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def pairs(a, b, mask):
    return {"wins": int((a & ~b & mask).sum()), "losses": int((b & ~a & mask).sum())}


def different(a, b):
    """Different local rule names can select identical motor targets."""
    return np.logical_or.reduce(
        [a[k] != b[k] for k in ("wait", "program", "finger", "veto")]
    )


def average(x):
    z = x[np.isfinite(x)]
    return round(float(z.mean()), 6) if len(z) else None


def source(folder, sub, d, mask):
    records = list(new_rows(folder, (sub,)))
    cells = Counter((c[1], c[2], c[0] % 3) for c, _, _ in records)
    assert len(records) == COUNT and len(cells) == 24 and set(cells.values()) == {400}
    selected = [(c, r) for c, r, yes in records if yes]
    left = [r for _, r, yes in records if not yes]
    np.testing.assert_array_equal(d["seed"][mask], [c[0] for c, _ in selected])
    assert all(int(r["first"]) for _, r in selected)
    return {
        "n": len(records),
        "first": sum(int(r["first"]) for _, r, _ in records),
        "hold": sum(int(r["hold"]) for _, r, _ in records),
        "regrip": sum(int(r["regrip"]) for _, r, _ in records),
        "n_paired": len(selected),
        "old_nominal": sum(int(r["ok"]) for _, r, _ in records),
        "unchanged_nominal": sum(int(r["ok"]) for r in left),
        "unchanged_unknown": sum(r["outcome"] == "unknown" for r in left),
        "unchanged_limits": sum(r["safe"] == "0" for r in left),
        "unchanged_invalid": sum(
            r["restored"] == "0" and r["status"] == "launched" for r in left
        ),
        "status": dict(Counter(r["status"] for _, r, _ in records)),
    }


def summary(z, base, mask, census):
    n = mask.sum()
    scored = mask & ~z["unknown"]
    changed = (z["action"] != base["action"]) & mask
    early = z["asked"] & (z["due"] <= 5)
    result = {
        "n": n,
        "three": z["three"][mask].sum(),
        "nominal": z["nominal"][mask].sum(),
        "all_nominal": census["unchanged_nominal"] + z["nominal"][mask].sum(),
        "all_unknown": census["unchanged_unknown"] + z["unknown"][mask].sum(),
        **pairs(z["three"], base["three"], mask),
        "lost_any": (base["ok"] & ~z["ok"])[mask].any(-1).sum(),
        "added_limit": (z["limits"] & ~base["limits"])[mask].any(-1).sum(),
        "added_invalid": (z["invalid"] & ~base["invalid"] & mask).sum(),
        "changed_choice": changed.sum(),
        "changed_motion": (different(z, base) & mask).sum(),
        "within_5": early[mask].sum(),
        "responded": (z["arrived"][mask] != NONE).sum(),
        "unanswered_or_late": (z["asked"] & (z["arrived"] == NONE) & mask).sum(),
        "over5": (z["wait"][mask] > 5).sum(),
        "wait_ms": z["wait"][mask].sum(),
        "revised": (z["revisions"][mask] > 0).sum(),
        "aim": z["lens"][mask].sum(),
        "travel_mean_rad": average(z["travel"][mask]),
        "travel_n": scored.sum(),
        "precheck_motion_rad": average(z["prep"][mask]),
    }
    for key in (
        "asked",
        "permit",
        "extra",
        "capture",
        "seen",
        "veto",
        "retained",
        "unknown",
        "bad",
        "invalid",
        "limit",
    ):
        result[key] = z[key][mask].sum()
    for t in CLOCKS:
        result[f"release_{t}"] = ((z["wait"] == t) & ~z["veto"] & mask).sum()
    for j, key in enumerate(("safe", "turn", "solo", "stable"), 1):
        result[f"miss_{key}"] = (z["score"][mask, :, j] == 0).any(-1).sum()
    assert sum(result[f"release_{t}"] for t in CLOCKS) + result["veto"] == n
    return result


def primary(a, mask):
    main = a["gain"]["three"][mask]
    records = {
        k: effect(main, a[k]["three"][mask], 6481 + i)
        for i, k in enumerate(("fixed_0", "local"))
    }
    lower, upper = sorted(records.values(), key=lambda r: r["p"])
    lower["holm"] = min(1.0, 2 * lower["p"])
    upper["holm"] = max(lower["holm"], upper["p"])
    return records


def catalogue(d, mask):
    g = outcomes(d)["three"][mask]
    possible = g.any(-1)
    hold = d["hold"][mask]
    result = []
    for k, t in enumerate(CLOCKS):
        z = possible[:, k]
        before = possible[:, :k].any(-1)
        after = possible[:, k + 1 :].any(-1)
        result.append(
            {
                "ms": t,
                "sensed": (hold[:, k, 0] > 0.02).sum(),
                "retained": (hold[:, k, 3] == 1).sum(),
                "opened": (hold[:, k, 4] == 1).sum(),
                "min_force_n": round(float(hold[:, k, 1].min()), 6),
                "max_span_mm": round(float(hold[:, k, 2].max()), 6),
                "common_now": z.sum(),
                "could_have": (before | z).sum(),
                "still_possible": (z | after).sum(),
                "first_here": (z & ~before).sum(),
                "only_here": (z & ~before & ~after).sum(),
                "last_here": (z & ~after).sum(),
                "previous_only": (before & ~z & ~after).sum(),
            }
        )
    any_ok = possible.any(-1)
    gap = (
        ~possible
        & np.maximum.accumulate(possible, axis=1)
        & np.maximum.accumulate(possible[:, ::-1], axis=1)[:, ::-1]
    )
    assert sum(row["last_here"] for row in result) == any_ok.sum()
    assert (g <= hold[:, :, None, 3]).all()
    return {
        "by_clock": result,
        "any": any_ok.sum(),
        "never": (~any_ok).sum(),
        "all_times": possible.all(-1).sum(),
        "noncontiguous": gap.any(-1).sum(),
        "need_over5": (any_ok & ~possible[:, :2].any(-1)).sum(),
        "stop_by5": (any_ok & ~possible[:, 2:].any(-1)).sum(),
        "options_only": g[:, :, 0].any(-1).sum(),
    }


def permission(d, mask, z, local, ready):
    g = outcomes(d)["three"]
    possible = g[:, 2:].any((1, 2))
    opportunity = possible & ~g[:, :2].any((1, 2))
    missed = possible & ~local["three"]
    would_win = ready["three"] & ~local["three"]
    would_lose = ~ready["three"] & local["three"]
    seen = mask & z["asked"]
    used = mask & z["permit"]
    distinct = z["action"] != local["action"]
    moved = different(z, local)
    assert not (distinct & ~used & mask).any()
    assert not (moved & ~distinct & mask).any()
    assert not ((z["three"] ^ local["three"]) & ~moved & mask).any()
    return {
        "requested": seen.sum(),
        "authorized": used.sum(),
        "actually_longer": (mask & (z["wait"] > 5)).sum(),
        "changed": (mask & distinct).sum(),
        "changed_motion": (mask & moved).sum(),
        "changed_within_local_cap": (mask & moved & (z["wait"] <= 5)).sum(),
        "requested_local_failures": (seen & ~local["three"]).sum(),
        "requested_with_later_option": (seen & missed).sum(),
        "requested_without_later_option": (seen & ~local["three"] & ~possible).sum(),
        "requested_old_success": (seen & local["three"]).sum(),
        "same_result_after_change": (
            mask & moved & (z["three"] == local["three"])
        ).sum(),
        "could_win_late": (missed & mask).sum(),
        "late_only": (opportunity & mask).sum(),
        "asked_late_only": (opportunity & seen).sum(),
        "would_win_if_all": (would_win & mask).sum(),
        "would_lose_if_all": (would_lose & mask).sum(),
        "asked_winners": (would_win & seen).sum(),
        "asked_losers": (would_lose & seen).sum(),
        "grant_unused": (used & ~distinct).sum(),
        **pairs(z["three"], local["three"], mask),
    }


def replies(a, mask):
    """Condition only on asking at -20, before any response or later outcome."""
    current = a["excluded"]
    denied = a["excluded_denied"]
    on_edge = a["excluded_last"]
    expired = a["excluded_expired"]
    use = mask & current["asked"]
    result = {}
    for key in (
        "excluded_denied",
        "excluded_silent",
        "excluded",
        "excluded_last",
        "excluded_expired",
        "excluded_reply_-20_free_25",
        "excluded_later",
        "excluded_watch",
    ):
        z = a[key]
        assert np.array_equal(z["asked"], current["asked"])
        assert not (different(denied, z) & ~current["asked"]).any()
        result[key] = {
            "n": use.sum(),
            "received": (use & (z["arrived"] != NONE)).sum(),
            "approved": (use & z["permit"]).sum(),
            "initial_beyond_5": (use & (z["initial"] >= 4)).sum(),
            "changed_plan": (use & (z["revisions"] > 0)).sum(),
            "over_5": (use & (z["wait"] > 5)).sum(),
            "different_action": (use & different(z, denied)).sum(),
            "sum_ms": z["wait"][use].sum(),
            "three": (use & z["three"]).sum(),
            **pairs(z["three"], denied["three"], use),
        }
    assert np.array_equal(on_edge["permit"], current["asked"])
    assert not expired["permit"].any()
    result["last_vs_expired"] = {
        "n": use.sum(),
        "different_action": (use & different(on_edge, expired)).sum(),
        **pairs(on_edge["three"], expired["three"], use),
    }
    return result


def cross(d, a):
    by_sub = [
        {int(d["seed"][i]): i for i in np.flatnonzero(d["sub"] == sub)} for sub in SUBS
    ]
    keys = sorted(set.intersection(*(set(x) for x in by_sub)))
    ix = np.array([[x[s] for x in by_sub] for s in keys])
    out = {"n": len(keys), "methods": {}}
    for name in FOCUS:
        r = a[name]
        x = r["three"][ix]
        out["methods"][name] = {
            "each": x.sum(0),
            "all": x.all(-1).sum(),
            "any": x.any(-1).sum(),
            "wait_disagree": (np.ptp(r["wait"][ix], axis=1) > 0).sum(),
            "same_choice": (np.ptp(r["action"][ix], axis=1) == 0).sum(),
        }
    g = outcomes(d)["three"][ix]
    out["any_in_each"] = g.any((2, 3)).all(1).sum()
    out["same_time"] = g.any(3).all(1).any(1).sum()
    out["same_time_and_method"] = g.all(1).any((1, 2)).sum()
    return out


def matched(d, mask, z):
    """Expected common successes if the same frequency of plans was shuffled."""
    reward = outcomes(d)["three"][mask].reshape(mask.sum(), -1)
    freq = np.bincount(z["action"][mask], minlength=reward.shape[1])
    mixed = np.dot(reward.mean(0), freq)
    return {
        "actual": z["three"][mask].sum(),
        "expected_shuffled": round(float(mixed), 3),
        "distinct_plans": (freq != 0).sum(),
    }


def evidence(folder, d, a):
    result = {"cross": cross(d, a), "main": primary(a, d["sub"] == 2), "sub": {}}
    records = []
    for sub in SUBS:
        mask = d["sub"] == sub
        census = source(folder, sub, d, mask)
        detail = {
            "census": census,
            "opportunity": catalogue(d, mask),
            "replies": replies(a, mask),
            "requests": {},
            "shuffled": {},
            "contrasts": {},
        }
        result["sub"][str(sub)] = detail
        for name, z in a.items():
            records.append(
                {"sub": sub, "method": name, **summary(z, a["fixed_0"], mask, census)}
            )
        contrasts = [
            ("gain", "fixed_0"),
            ("gain", "local"),
            ("excluded", "gain"),
            ("excluded", "fixed_0"),
            ("excluded", "included"),
            ("excluded", "excluded_local"),
            ("fresh", "gain"),
            ("fixed_5", "fixed_0"),
            ("fixed_10", "fixed_0"),
            ("fixed_20", "fixed_0"),
        ]
        for variant in ("", *VARIANTS):
            p = variant + "_" if variant else ""
            tag = variant or "gain"
            local = a[p + "local"]
            ready = a[p + "ready"]
            for key in (tag, p + "risk"):
                detail["requests"][key] = permission(d, mask, a[key], local, ready)
            for key in (tag, p + "local", p + "ready", p + "time"):
                detail["shuffled"][key] = matched(d, mask, a[key])
            contrasts.extend(
                [
                    (p + "ready", p + "once"),
                    (p + "photo", p + "ready"),
                    (p + "ready", p + "instant"),
                    (p + "ready", p + "time"),
                    (p + "time", "fixed_0"),
                    (p + "risk", p + "local"),
                    (p + "all_last", p + "all_expired"),
                    (tag, p + "local"),
                ]
            )
        contrasts.extend(
            [
                ("fixed_aim", "fixed_0"),
                ("gain", "fixed_aim"),
                ("excluded", "fixed_aim"),
            ]
        )
        for i, (key, base) in enumerate(dict.fromkeys(contrasts)):
            detail["contrasts"][key + "-vs-" + base] = effect(
                a[key]["three"][mask], a[base]["three"][mask], 76370 + sub * 101 + i
            )
    return result, records


def transfer(folder, b, d, v):
    m = edition(folder, "practiced")[0]
    selected = choices(m, b, v)
    i = np.arange(len(b["seed"]))
    n = len(i)
    seq = b["reference"]
    g = b["grid"]
    avail = b["available"] == 1
    h = d["hand"][:, DELAY, 0]
    common = (g[..., 0] == 1).all(-1)
    can = common.any(-1)
    varying = (g[..., 0] == 1).any(1).all(-1)
    used = {key: g[i, j] for key, j in selected.items()}
    all_cases = {f"state{w}_noise{t}": seq[:, k] for k, (w, t) in enumerate(PHASES)}
    all_cases.update(used)
    record = {"sub": {}}
    for sub in SUBS:
        mask = d["sub"] == sub
        pair = mask & avail
        old = (used["original"][..., 0] == 1).all(-1)
        origin = (seq[:, 0, :, 0] == 1).all(-1)
        focus = {
            "n": mask.sum(),
            "same_references": pair.sum(),
            "possible": can[mask].sum(),
            "only_if_speed_known": (varying & ~can & mask).sum(),
            "all_fingers": common[mask].all(-1).sum(),
            "no_common": (~can & mask).sum(),
            "rejected": (h[mask, 0] != 1).sum(),
            "invalid": ((h[:, 0] == 1) & (h[:, 1] == 0) & mask).sum(),
            "capture": mask.sum(),
            "available_frames": np.isfinite(v["extra"][mask]).all(1).sum(),
            "used": (mask & np.isfinite(v["extra"]).all(1) & (b["program"] >= 0)).sum(),
            "score": {},
            "compare": {},
        }
        record["sub"][str(sub)] = focus
        for key, x in all_cases.items():
            active = mask if key in used else pair
            three = (x[..., 0] == 1).all(-1)
            if key in used:
                assert not (three & ~can).any()
            focus["score"][key] = {
                "n": active.sum(),
                "three": three[active].sum(),
                "nominal": (x[active, 0, 0] == 1).sum(),
                "unissued": np.isnan(x[active, 0, 1]).sum(),
                "limit": (x[active, :, 1] == 0).any(-1).sum(),
                "vs_immediate": pairs(three, origin, active),
                "vs_held": pairs(three, old, active),
                "mean_rad": average(x[active, 0, 9]),
            }
            if key in used:
                focus["score"][key].update(
                    changed=(selected[key][mask] != selected["original"][mask]).sum(),
                    miss=(can & ~three & mask).sum(),
                    lost_any=((used["original"][..., 0] == 1) & (x[..., 0] == 0))[mask]
                    .any(-1)
                    .sum(),
                    added_limit=((x[..., 1] == 0) & (used["original"][..., 1] != 0))[
                        mask
                    ]
                    .any(-1)
                    .sum(),
                )
        for k, (z, y) in enumerate(
            (
                ("practiced", "original"),
                ("camera", "practiced"),
                ("original", "state10_noise10"),
                ("state10_noise0", "state0_noise0"),
                ("state10_noise10", "state0_noise10"),
                ("state0_noise10", "state0_noise0"),
                ("state10_noise10", "state10_noise0"),
                ("practiced", "state0_noise0"),
            )
        ):
            active = mask if z in used and y in used else pair
            focus["compare"][z + "-vs-" + y] = effect(
                (all_cases[z][active, ..., 0] == 1).all(-1),
                (all_cases[y][active, ..., 0] == 1).all(-1),
                11313 + sub * 24 + k,
            )
    assert all(x.shape == (n, 3, 10) for x in all_cases.values())
    return record


def series(study, mask):
    a = outcomes(study)
    return {
        "n": mask.sum(),
        "three": a["three"][mask].sum(0),
        "nominal": a["nominal"][mask].sum(0),
        "unknown": a["unknown"][mask].sum(0),
        "limits": a["limit"][mask].sum(0),
    }


def development(folder):
    d = data(folder / "practice.npz")
    c = data(folder / "cal.npz")
    v = data(folder / "cal_view.npz")
    u = data(folder / "folds.npz")
    settings = alternatives(folder, c, v)
    out = {
        "development": {},
        "cohorts": {},
        "matched": {},
        "n_train": u["masks"].sum(1),
    }
    for name in ("gain", *VARIANTS):
        model, _ = edition(folder, name)
        out["development"][name] = {
            "ask": {
                t: {k: [a["above"], a["triggers"]] for k, a in x.items()}
                for t, x in model["ask"].items()
            }
        }
        for sub in (1, 2):
            ix = c["sub"] == sub
            a = settings[name]
            out["development"][name][str(sub)] = {
                "n": ix.sum(),
                "three": a["three"][ix].sum(),
                "asks": a["asked"][ix].sum(),
                "waited": (a["wait"][ix] > 0).sum(),
                "over5": (a["wait"][ix] > 5).sum(),
            }
    for prefix, cohort in ((624, d), (626, d), (628, d), (630, c)):
        out["cohorts"][str(prefix)] = {
            str(sub): series(
                cohort, (cohort["sub"] == sub) & (cohort["seed"] // 10000 == prefix)
            )
            for sub in (1, 2)
        }
    for sub in (1, 2):
        use = u["sub"] == sub
        z = (u["grid"][use, ..., 0] == 1).all(-1)
        out["matched"][str(sub)] = {
            "n": use.sum(),
            "three": z.sum(0),
            "only_included": (z[:, 0] & ~z[:, 1]).sum(0),
            "only_excluded": (~z[:, 0] & z[:, 1]).sum(0),
        }
    return out


def main(folder, out):
    d, v = validate(folder, "test")
    assert not set(d["seed"]).intersection(data(folder / "practice.npz")["seed"])
    assert not set(d["seed"]).intersection(data(folder / "cal.npz")["seed"])
    assert edition(folder, "gain")[0]["previous"] == {
        p.name: sha(p / "policy.json") for p in (ROOM, REPORT)
    }
    a = alternatives(folder, d, v)
    results, records = evidence(folder, d, a)
    b, _, _ = load(folder, "test")
    results.update(transfer=transfer(folder, b, d, v), history=development(folder))
    results["audit"] = {
        "live": verify(folder, d, v, a),
        "transfer": verify(folder, d, v, a, True),
    }
    results["hashes"] = {
        p.name: sha(p)
        for p in sorted(folder.iterdir())
        if p.suffix == ".npz"
        or p.name
        in ("live.csv", "live_transfer.csv", *(f"starts_{s}.csv" for s in SUBS))
        or p.name
        in (
            "camera.json",
            "policy.json",
            "transfer.json",
            *(k + ".json" for k in VARIANTS),
        )
    }
    out.mkdir(exist_ok=True, parents=True)
    table(out / "methods.csv", records)
    table(out / "window.csv", list(window(folder)))
    results["memory"] = small_memory(folder, out)
    (out / "summary.json").write_text(
        json.dumps(results, default=plain, indent=2, allow_nan=False) + "\n"
    )
    print("primary", results["main"], flush=True)
    from thumb_defer_learning import record

    checks = record(folder, out)
    print("Learning 1", Counter(r["rust"] for r in checks["checks"]), flush=True)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    main(a.folder, a.out or a.folder)
