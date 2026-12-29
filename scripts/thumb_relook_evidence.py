"""Matched comparisons and process checks on frozen confirmation runs."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from thumb_pause_data import write_csv
from thumb_relook_audit import difference, rows
from thumb_relook_rust import REVISIONS

TABLES = ("effect", "process", "overlap", "pathways")


def interval(data, delta):
    # Sample the paired difference within each balanced delay/noise/environment
    # stratum. No repeated integrator resolutions in the same bootstrap.
    rng = np.random.default_rng(7448)
    bins = defaultdict(list)
    for r, d in zip(data, delta, strict=True):
        key = r["group"], r["noise"], (int(r["seed"]) - 6240000) % 3
        bins[key].append(int(d))
    assert len(bins) == 24 and all(len(v) * 24 == len(data) for v in bins.values())
    totals = np.zeros(20000)
    for k in sorted(bins):
        v = bins[k]
        p = np.bincount(np.asarray(v) + 1, minlength=3) / len(v)
        n = rng.multinomial(len(v), p, size=len(totals))
        totals += n[:, 2] - n[:, 0]
    return np.percentile(totals * 100 / len(data), [2.5, 97.5])


def compare(treatment, base, groups):
    left = groups[treatment]
    right = groups[base]
    assert all(
        (a["seed"], a["sub"]) == (b["seed"], b["sub"])
        for a, b in zip(left, right, strict=True)
    )
    x, y = [np.array([int(r["ok"]) for r in group]) for group in (left, right)]
    w, l, p = difference(x, y)
    low, high = interval(left, x - y)
    return {
        "sub": left[0]["sub"],
        "treatment": treatment,
        "base": base,
        "n": len(left),
        "gained": w,
        "lost": l,
        "both": int(sum(x * y)),
        "neither": int(sum((1 - x) * (1 - y))),
        "difference_pp": round(float(np.mean(x - y) * 100), 3),
        "ci_low": round(float(low), 3),
        "ci_high": round(float(high), 3),
        "p": p,
    }


def stages(method, group):
    active = [r for r in group if r["status"] == "launched"]
    grip = [r for r in group if r["regrip"] == "1"]
    accepted = Counter()
    for r in group:
        if r["status"] != "launched":
            accepted["veto"] += 1
            continue
        conditions = [
            ("hold", r["hold"] == "0" or r["clamped"] == "1"),
            ("regrip", r["regrip"] == "0" or r["again"] == "1"),
        ]
        conditions.extend(
            (k, r[k] == "1") for k in ("restored", "safe", "turn", "solo", "stable")
        )
        reason = next((k for k, test in conditions if not test), "completed")
        assert (reason == "completed") == bool(int(r["ok"]))
        accepted[reason] += 1
    assert sum(accepted.values()) == len(group)
    return {
        "sub": group[0]["sub"],
        "policy": method,
        "n": len(group),
        "regrips": len(grip),
        "verified": sum(r["again"] == "1" for r in grip),
        "restored": sum(r["again"] == r["restored"] == "1" for r in grip),
        "regrip_ok": sum(r["ok"] == "1" for r in grip),
        "invalid_after_hold": sum(
            r["hold"] == "1" and r["restored"] == "0" for r in active
        ),
        "invalid_direct": sum(
            r["hold"] == "0" and r["restored"] == "0" for r in active
        ),
        "mean_launch_ms": round(float(np.mean([int(r["launch"]) for r in active])), 2),
        **{
            "first_" + k: accepted[k]
            for k in (
                "veto",
                "hold",
                "regrip",
                "restored",
                "safe",
                "turn",
                "solo",
                "stable",
                "completed",
            )
        },
    }


def pathways(groups):
    """Describe paired transitions by actual local branch, not a randomized subgroup."""
    buckets = {"direct": [], "return": [], "regrip": []}
    for a, b in zip(groups["previous"], groups["local"], strict=True):
        assert all(
            a[k] == b[k] for k in ("seed", "sub", "eta", "delay", "hold", "first")
        )
        path = (
            "direct"
            if b["hold"] == "0"
            else ("regrip" if b["regrip"] == "1" else "return")
        )
        if path == "direct":
            assert all(
                a[k] == b[k]
                for k in (
                    "regrip",
                    "status",
                    "launch",
                    "ok",
                    "outcome",
                    "degrees",
                    "safe",
                )
            )
        buckets[path].append((a, b))
    for key, pairs in buckets.items():
        x, y = zip(*pairs, strict=True)
        c = Counter((a["ok"], b["ok"]) for a, b in pairs)
        yield {
            "sub": x[0]["sub"],
            "local_path": key,
            "n": len(pairs),
            "both": c["1", "1"],
            "gained": c["0", "1"],
            "lost": c["1", "0"],
            "neither": c["0", "0"],
            "net": c["0", "1"] - c["1", "0"],
            "before_invalid": sum(r["restored"] == "0" for r in x),
            "after_invalid": sum(r["restored"] == "0" for r in y),
            "before_unknown": sum(r["outcome"] == "unknown" for r in x),
            "after_unknown": sum(r["outcome"] == "unknown" for r in y),
        }


def audit(folder):
    comparisons = []
    process = []
    paths = []
    passes = {}
    for sub in ("1", "2", "4"):
        file = "confirm_fine" if sub == "4" else "confirm"
        data = [r for r in rows(folder, file + "_rust.csv") if r["sub"] == sub]
        groups = {m: [r for r in data if r["policy"] == m] for m in REVISIONS}
        paths.extend(pathways(groups))
        fallback = {
            (r["seed"], r["sub"]): r for r in rows(folder, file + "_lagged.csv")
        }
        groups["matched"] = [
            fallback[r["seed"], sub] if r["stamp"] != "0" else r for r in groups["full"]
        ]
        for method, group in groups.items():
            n = 480 if sub == "4" else 2400
            assert [int(r["seed"]) for r in group] == list(range(6240000, 6240000 + n))
            process.append(stages(method, group))
            passes[method, sub] = {
                int(r["seed"]) for r in group[:480] if r["ok"] == "1"
            }
        for treatment, base in (
            ("local", "previous"),
            ("full", "previous"),
            ("full", "local"),
            ("full", "matched"),
            ("matched", "local"),
            ("full", "always_late"),
        ):
            comparisons.append(compare(treatment, base, groups))
    overlaps = []
    for m in (*REVISIONS, "matched"):
        counts = Counter(i for sub in ("1", "2", "4") for i in passes[m, sub])
        n = Counter(counts.values())
        overlaps.append(
            {
                "policy": m,
                "n": 480,
                "none": 480 - len(counts),
                "one": n[1],
                "two": n[2],
                "all": n[3],
            }
        )
    return comparisons, process, overlaps, paths


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    for k, table in zip(TABLES, audit(a.folder), strict=True):
        write_csv(a.folder / (k + ".csv"), table)
