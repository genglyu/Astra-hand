"""Score the external cue without treating five times or three probes as subjects."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from thumb_defer_evidence import average, pairs, plain, table
from thumb_defer_fit import sha
from thumb_defer_sim import data
from thumb_defer_source import CLOCKS
from thumb_room_census import SUBSTEPS
from thumb_room_evidence import effect
from thumb_room_sim import STEPS
from thumb_signal_live import verify
from thumb_signal_motion import ARMS
from thumb_signal_trials import COUNT, INNER, check, eligible, frozen, starts, worklist

FILES = (
    "search.npz",
    "choose.npz",
    "pulse.json",
    "cues.npz",
    "inner.npz",
    "live.csv",
    "camera.json",
    *(f"starts_{s}.csv" for s in SUBSTEPS),
)


def dense(d, inner):
    """A failed scheduled cue is sufficient to refute all-21 completion."""
    base = eligible(d)
    keys = np.flatnonzero(base.any(1))
    keep = np.zeros_like(base)
    keep[keys] = base[keys] & eligible(inner)
    assert not (keep & ~base).any()
    earliest = np.full(base.shape, -1, dtype=int)
    delta = np.full(base.shape, 99, dtype=int)
    all_ok = inner["grid"][..., 0] == 1
    for j, k in enumerate(keys):
        for m in np.flatnonzero(base[k] & ~keep[k]):
            t, h = np.argwhere(~all_ok[j, :, m])[0]
            earliest[k, m] = INNER[t]
            delta[k, m] = STEPS[h]
    return keep, earliest, delta


def comparison(after, before, seed):
    """Difference in the percentage of scheduled cues completed per held start."""
    k = len(CLOCKS)
    diff = after.sum(1) - before.sum(1)
    probs = np.bincount(diff + k, minlength=2 * k + 1) / len(diff)
    samples = np.random.default_rng(seed).multinomial(len(diff), probs, size=20000)
    resample = samples @ np.arange(-k, k + 1) * (100 / (len(diff) * k))
    lo, hi = np.quantile(resample, [0.025, 0.975])
    return {
        "n": len(diff),
        "mean_pp": round(float(diff.mean() * 100 / k), 4),
        "lower": round(float(lo), 4),
        "upper": round(float(hi), 4),
        "better": (diff > 0).sum(),
        "worse": (diff < 0).sum(),
        "cue_wins": (after & ~before).sum(),
        "cue_losses": (~after & before).sum(),
    }


def normal(t):
    """Contact timing and integrated normal loads over 70 ms after launch."""
    issued = np.isfinite(t[..., 0])
    x = t[issued]
    i, m = x[:, 3], x[:, 4]
    both = np.isfinite(i) & np.isfinite(m)
    assert (x[:, :3] >= 0).all()
    out = {
        "issued": len(x),
        "middle_before": (both & (m < i)).sum(),
        "index_before": (both & (i < m)).sum(),
        "same_tick": (both & (i == m)).sum(),
        "middle_only": (np.isfinite(m) & ~np.isfinite(i)).sum(),
        "index_only": (np.isfinite(i) & ~np.isfinite(m)).sum(),
        "neither": (~np.isfinite(m) & ~np.isfinite(i)).sum(),
    }
    assert len(x) == sum(x for k, x in out.items() if k != "issued")
    for k, label in enumerate(
        ("thumb_n_ms", "index_n_ms", "middle_n_ms", "index_first_ms", "middle_first_ms")
    ):
        valid = x[np.isfinite(x[:, k]), k]
        out[label] = np.quantile(valid, [0.05, 0.50, 0.95]) if len(valid) else None
    return out


def per_step(d, have, ix, keep, first, delta, sub):
    g = d["grid"][ix]
    ok = g[..., 0] == 1
    three = ok.all(-1)
    passed = three.all(1)
    np.testing.assert_array_equal(eligible(d)[ix], passed)
    history = d["history"][ix] == 1
    hand = d["hand"][ix]
    hold = d["hold"][ix]
    go = hand[..., 0] == 1
    valid = go & (hand[..., 1] == 1) & history[:, None] & (hold[..., 3] == 1)
    n = ix.sum()
    assert (hold[..., 6] <= np.array(CLOCKS)).all()
    counts = Counter((c[1], c[2], c[0] % 3) for c, _, _ in have)
    assert (
        len(have) == COUNT
        and len(counts) == 24
        and set(counts.values()) == {COUNT // 24}
    )
    np.testing.assert_array_equal([c[0] for c, _, use in have if use], d["seed"][ix])
    left = [row for _, row, use in have if not use]
    info = {
        "n": n,
        "total": len(have),
        "regrip": sum(int(r["regrip"]) for _, r, _ in have),
        "unaffected_nominal": sum(int(r["ok"]) for r in left),
        "prelaunch_unknown": int((~go).sum()),
        "invalid": int((go & ~valid).sum()),
        "pad_passes": int((hold[..., 0] > 0.02).sum()),
        "physical_passes": int((hold[..., 3] == 1).sum()),
        "min_load_n": hold[..., 1].min(),
        "max_span_mm": hold[..., 2].max(),
        "methods": {},
        "contrasts": {},
    }
    records, subject = [], []
    for m, name in enumerate(ARMS):
        t = three[:, :, m]
        all5 = passed[:, m]
        all21 = keep[ix, m]
        first_loss = first[ix, m]
        gap = (
            ~t
            & np.maximum.accumulate(t, axis=1)
            & np.maximum.accumulate(t[:, ::-1], axis=1)[:, ::-1]
        )
        lost = ok[:, :, 0] & ~ok[:, :, m]
        added = (g[:, :, m, :, 1] == 0) & (g[:, :, 0, :, 1] != 0)
        covered = all5 & ~all21
        info["methods"][name] = {
            "all_5": all5.sum(),
            "all_21": all21.sum(),
            "lost_inside": covered.sum(),
            "first_inner_failure_ms": dict(
                sorted(Counter(map(str, first_loss[covered])).items())
            ),
            "any": t.any(1).sum(),
            "never": (~t.any(1)).sum(),
            "completed_cues": t.sum(),
            "all_nominal": ok[:, :, m, 0].all(1).sum(),
            "noncontiguous": gap.any(1).sum(),
            "histogram": np.bincount(t.sum(1), minlength=6),
            "point_losses_vs_original": lost.sum(),
            "starts_with_lost_point": lost.any((1, 2)).sum(),
            "limits": (g[:, :, m, :, 1] == 0).sum(),
            "new_limits": added.sum(),
            "starts_with_new_limit": added.any((1, 2)).sum(),
            "mean_travel_rad": average(g[:, :, m, 0, -1]),
            "travel_n": go.sum(),
            "contact": normal(d["contacts"][ix, :, m]),
        }
        for i, k in enumerate(np.flatnonzero(ix)):
            key = {
                "sub": sub,
                "seed": d["seed"][k],
                "method": name,
                "five": int(all5[i]),
                "twenty_one": int(all21[i]),
                "inner_required": int(all5[i]),
                "failed_inner_ms": first_loss[i] if covered[i] else "",
                "failed_delta": delta[k, m] if covered[i] else "",
                "lost_points": lost[i].sum(),
                "added_limits": added[i].sum(),
            }
            for j, w in enumerate(CLOCKS):
                key[f"cue_{w}"] = "".join(
                    "?" if not go[i, j] else str(int(x)) for x in ok[i, j, m]
                )
            subject.append(key)
        for j, w in enumerate(CLOCKS):
            records.append(
                {
                    "sub": sub,
                    "method": name,
                    "ms": w,
                    "n": n,
                    "three": t[:, j].sum(),
                    "nominal": ok[:, j, m, 0].sum(),
                    "unknown": (~go[:, j]).sum(),
                    "invalid": (go[:, j] & ~valid[:, j]).sum(),
                    "violations": (g[:, j, m, :, 1] == 0).any(-1).sum(),
                    "lost_any": lost[:, j].any(1).sum(),
                    "new_limit": added[:, j].any(1).sum(),
                    **pairs(t[:, j], three[:, j, 0], np.ones(n, dtype=bool)),
                    "travel_mean_rad": average(g[:, j, m, 0, -1]),
                }
            )
    for k, (a, b) in enumerate(((2, 0), (2, 1), (1, 0))):
        name = ARMS[a] + "-vs-" + ARMS[b]
        seed = 84200 + sub * 10 + k
        info["contrasts"][name] = {
            "five": effect(passed[:, a], passed[:, b], seed),
            "twenty_one": effect(keep[ix, a], keep[ix, b], seed + 100),
            "average": comparison(three[:, :, a], three[:, :, b], seed + 200),
            "each": [
                effect(three[:, j, a], three[:, j, b], seed + 300 + j * 100)
                for j in range(5)
            ],
        }
    if sub == 2:
        tests = [
            info["contrasts"]["varied-vs-" + b]["five"]
            for b in ("original", "punctual")
        ]
        low, high = sorted(tests, key=lambda o: o["p"])
        low["holm"] = min(1.0, 2 * low["p"])
        high["holm"] = max(low["holm"], high["p"])
    return info, records, subject


def common(d, keep):
    idx = [
        {int(d["seed"][i]): i for i in np.flatnonzero(d["sub"] == sub)}
        for sub in SUBSTEPS
    ]
    keys = sorted(set.intersection(*(set(s) for s in idx)))
    z = np.array([[s[k] for s in idx] for k in keys], dtype=int).reshape(-1, 3)
    g = eligible(d)[z]
    return {
        "n": len(keys),
        "all_five_across_steps": g.all(1).sum(0),
        "at_least_one_step": g.any(1).sum(0),
        "all_twenty_one_across_steps": keep[z].all(1).sum(0),
    }


def main(folder, out):
    from thumb_signal_capability import audit

    params = frozen(folder)
    work, times = worklist(folder, False)
    d = data(folder / "cues.npz")
    check(d, work, times, params)
    more, times = worklist(folder, True)
    inner = data(folder / "inner.npz")
    check(inner, more, times, params)
    keep, first, delta = dense(d, inner)
    report = {
        "arms": ARMS,
        "hashes": {name: sha(folder / name) for name in FILES},
        "cross": common(d, keep),
        "sub": {},
        "rust": verify(folder, d, params, work),
        "inner_starts": len(more),
    }
    unfiltered = list(starts(folder))
    cues, subjects = [], []
    for sub in SUBSTEPS:
        info, stats, detail = per_step(
            d,
            [t for t in unfiltered if t[0][3] == sub],
            d["sub"] == sub,
            keep,
            first,
            delta,
            sub,
        )
        cues += stats
        subjects += detail
        report["sub"][str(sub)] = info
        print(
            sub,
            info["n"],
            [(x["all_5"], x["all_21"]) for x in info["methods"].values()],
            flush=True,
        )
    out.mkdir(exist_ok=True, parents=True)
    table(out / "by_cue.csv", cues)
    table(out / "per_start.csv", subjects)
    (out / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False, default=plain) + "\n"
    )
    audit(folder, out, d, keep)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    main(a.folder, a.out or a.folder)
