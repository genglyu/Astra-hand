"""Descriptive 634 comparison fixed after both 630 searches selected zero.

Reuse the complete unmodified arm of cues.npz. Independently replay both
runners-up, rejecting even a one-field discrepancy in the shared history.
No interpolation or Rust live replay for these additional arms.
"""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
from thumb_defer_evidence import plain, table
from thumb_defer_fit import sha
from thumb_defer_sim import bundle, data, save
from thumb_defer_source import CLOCKS
from thumb_relook_data import pool
from thumb_room_census import SUBSTEPS
from thumb_room_evidence import effect
from thumb_room_sim import STEPS
from thumb_signal_motion import ZERO, pulse
from thumb_signal_practice import utility
from thumb_signal_trials import BATCH, DEST, branch, check, frozen, pairs

PULSE = "942799a39c74e03a620e10be3fe338e332a57f1b6a4da0aec53d872f723beadb"
LABELS = ("original", "punctual_nonzero", "varied_nonzero")
SHARED = (
    "seed",
    "sub",
    "history",
    "preview",
    "hold",
    "x",
    "late",
    "pad",
    "hand",
    "picks",
)
OUTCOMES = ("grid", "contacts")
FILES = ("pulse.json", "choose.npz", "cues.npz", "nonzero.npz")


def runner_up(params, scores):
    if not np.isfinite(scores).all() or not np.isfinite(params).all():
        raise ValueError("nonfinite calibration")
    ix = np.flatnonzero((params != 0).any(1))
    if not ix.size:
        raise ValueError("no nonzero action")
    return int(ix[scores[ix].argmax()])


def selected(folder):
    if sha(folder / "pulse.json") != PULSE or frozen(folder) != [ZERO] * 3:
        raise ValueError("expected the two frozen zero corrections")
    cal = data(folder / "choose.npz")
    scores = utility(cal["grid"]).mean(1)
    np.testing.assert_array_equal(scores, cal["scores"])
    np.testing.assert_array_equal(scores.argmax(1), [0, 0])
    ix = [runner_up(p, s) for p, s in zip(cal["params"], scores, strict=True)]
    if ix != [6, 4]:
        raise ValueError(("unexpected choices", ix))
    params = [tuple(cal["params"][i, j]) for i, j in enumerate(ix)]
    for p in params:
        pulse(p)
    return params


def prefix(d, reference, section):
    for key in SHARED:
        np.testing.assert_array_equal(d[key], reference[key][section], err_msg=key)


def joined(d, reference, params, work):
    prefix(d, reference, slice(None))
    np.testing.assert_array_equal(d["corrections"], params)
    np.testing.assert_array_equal(d["labels"], LABELS[1:])
    # Reuse the physical invariants of the primary arm. Its original arm
    # ordering is used only inside this check, never in the diagnostic files.
    full = dict(reference, params=[ZERO, *params])
    for k in OUTCOMES:
        full[k] = np.concatenate((reference[k][:, :, :1], d[k]), axis=2)
    check(full, work, CLOCKS, full["params"])
    return full["grid"]


def run(folder, work, reference, params, jobs):
    parts = folder / "parts"
    parts.mkdir(exist_ok=True, parents=True)
    meta = {"corrections": params, "labels": LABELS[1:]}
    chunks = []
    with pool(jobs) as w:
        for i in range(0, len(work), BATCH):
            path = parts / f"nonzero_{i:05}.npz"
            section = slice(i, i + BATCH)
            if path.exists():
                d = data(path)
            else:
                items = [(x, CLOCKS, params) for x in work[section]]
                d = bundle(list(w.map(branch, items))) | meta
            prefix(d, reference, section)
            for key, expected in meta.items():
                np.testing.assert_array_equal(d[key], expected)
            if not path.exists():
                save(path, **d)
            chunks.append(d)
            print("nonzero", i + len(work[section]), len(work), flush=True)
    z = {k: np.concatenate([g[k] for g in chunks]) for k in SHARED + OUTCOMES}
    save(folder / "nonzero.npz", **z, **meta)


def diff(a, b, seed):
    # These are diagnostic intervals only. No additional hypothesis tests.
    return {k: v for k, v in effect(a, b, seed).items() if k not in ("p", "holm")}


def totals(x):
    ok = x[..., 0] == 1
    return {
        "starts": len(x),
        "signals": ok.shape[0] * ok.shape[1],
        "five": ok.all((1, 2)).sum(),
        "any_three": ok.all(2).any(1).sum(),
        "three": ok.all(2).sum(),
        "completed": ok.sum(),
        "limits_signals": (x[..., 1] == 0).any(-1).sum(),
        "limits_starts": (x[..., 1] == 0).any((1, 2)).sum(),
        "veto_signals": np.isnan(x[..., 1]).any(-1).sum(),
        "utility": float(utility(x).mean()),
    }


def comparisons(grid, sub):
    ok = grid[..., 0] == 1
    five = ok.all((1, 3))
    summary = {
        "arms": {label: totals(grid[:, :, i]) for i, label in enumerate(LABELS)},
        "paired": {},
    }
    rows = []
    for j, i in enumerate([(1, 0), (2, 0), (2, 1)]):
        a, b = i
        rng = 6349000 + sub * 1000 + j * 100
        summary["paired"][LABELS[a] + "_vs_" + LABELS[b]] = diff(
            five[:, a], five[:, b], rng
        )
        for k, tick in enumerate(CLOCKS):
            for m, speed in enumerate(("all", *STEPS)):
                z = ok[:, k].all(-1) if m == 0 else ok[:, k, :, m - 1]
                rows.append(
                    {
                        "sub": sub,
                        "cue_ms": tick,
                        "speed_mm_s": speed,
                        "arm": LABELS[a],
                        "against": LABELS[b],
                        **diff(z[:, a], z[:, b], rng + 1 + k * 4 + m),
                    }
                )
    return summary, rows


def audit(folder, out, work, reference, params, physics):
    d = data(folder / "nonzero.npz")
    grid = joined(d, reference, params, work)
    result = {
        "source": {name: sha(folder / name) for name in FILES},
        "scope": "secondary diagnostic only, five cues, CPU branches",
        "calibration_indices": [6, 4],
        "sub": {},
    }
    rows = []
    for sub in SUBSTEPS:
        ix = np.flatnonzero(d["sub"] == sub)
        result["sub"][sub], more = comparisons(grid[ix], sub)
        rows.extend(more)
        if physics:
            k = ix[len(ix) // 2]
            sample = branch((work[k], CLOCKS, params))
            for key, value in sample.items():
                np.testing.assert_array_equal(value, d[key][k])
            print("reproduced", sub, work[k][0][0])
    table(out / "nonzero.csv", rows)
    (out / "nonzero.json").write_text(
        json.dumps(result, default=plain, allow_nan=False, indent=2) + "\n"
    )


def main():
    if not __debug__:
        raise RuntimeError("enable Python assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=DEST)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--run", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--physics", action="store_true")
    a = p.parse_args()
    if a.jobs < 1 or a.run and a.verify:
        p.error("use positive workers and choose --run or --verify")
    folder = a.folder
    params = selected(folder)
    work = pairs(folder)
    ref = data(folder / "cues.npz")
    check(ref, work, CLOCKS, [ZERO] * 3)
    if a.run:
        run(folder, work, ref, params, a.jobs)
    with tempfile.TemporaryDirectory(prefix="nonzero-") as tmp:
        out = Path(tmp) if a.verify else folder
        audit(folder, out, work, ref, params, a.physics)
        if a.verify:
            for name in ("nonzero.json", "nonzero.csv"):
                if (out / name).read_bytes() != (folder / name).read_bytes():
                    raise ValueError(("not identical", name))
                print("identical", name)


if __name__ == "__main__":
    main()
