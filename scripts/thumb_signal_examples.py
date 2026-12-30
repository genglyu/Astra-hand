"""Recheck two observed interior gaps in the original 634 motion.

These are illustrations selected after looking at the grades. No new starts,
policies or labels. Report the withheld physical details of the inertia test.
"""

import argparse
import tempfile
from pathlib import Path

import numpy as np
from thumb_defer_evidence import table
from thumb_defer_sim import data
from thumb_defer_source import CLOCKS
from thumb_room_census import SUBSTEPS
from thumb_room_sim import EFFECTS, STEPS, trajectory_length
from thumb_signal_motion import ZERO, Signal
from thumb_signal_trials import DEST, check, frozen, pairs


def gaps(g, picks):
    complete = (g[..., 0] == 1).all(2)
    ends = complete[:, 0] & complete[:, -1]
    gap = ends & ~complete.all(1)
    stable = (g[..., 4] == 0).any((1, 2))
    same = (picks == picks[:, :1]).all((1, 2))
    counts = {
        "eligible": len(g),
        "both_ends": int(ends.sum()),
        "all_five": int(complete.all(1).sum()),
        "gap": int(gap.sum()),
        "unchanged_choices": int((same & gap).sum()),
        "unknown": int((np.isnan(g[..., 1]).any((1, 2)) & gap).sum()),
    }
    for j in range(1, 5):
        counts["miss_" + EFFECTS[j]] = int((gap & (g[..., j] == 0).any((1, 2))).sum())
    return counts, {"same_choices": gap & same, "catch_failed": gap & stable}


def replay(work, d, i, example):
    s = Signal(*work[i])
    for k, t in enumerate(CLOCKS):
        assert s.reset_at(t)
        np.testing.assert_array_equal((s.program, s.finger), d["picks"][i, k])
        np.testing.assert_array_equal(s.x, d["x"][i, k])
        np.testing.assert_array_equal(s.late, d["late"][i, k])
        for j, v in enumerate(STEPS):
            r, tr = s.run(s.finger, v, keep=True)
            r["ok"] *= s.extended
            r["travel"] = trajectory_length(tr["q"][s.r * s.sub :])
            np.testing.assert_array_equal(
                [r[f] for f in EFFECTS], d["grid"][i, k, 0, j]
            )
            sl = slice((s.launch + 70) * s.sub, (s.launch + 290) * s.sub)
            off = tr["q"][sl, 22:24] - tr["pivot"][sl, :2]
            offset = np.linalg.norm(off, axis=1).max() * 1e3
            load = tr["load"][sl]
            share = (load[:, 0] > 0.005).mean()
            other = load[:, 1:].sum(1).max()
            assert (
                r["coast_deg"] > 210 and share > 0.25 and other < 0.005 and offset < 20
            ) == bool(r["solo"])
            yield {
                "example": example,
                "seed": int(d["seed"][i]),
                "sub": s.sub,
                "cue_ms": t,
                "speed_mm_s": v,
                "program": s.program,
                "finger": s.finger,
                "offset_mm": offset,
                "thumb_share": share,
                "other_max_n": other,
                **{key: r[key] for key in EFFECTS},
            }


def build(folder, out):
    d = data(folder / "cues.npz")
    work = pairs(folder)
    assert frozen(folder) == [ZERO] * 3
    check(d, work, CLOCKS, [ZERO] * 3)
    summary, records = [], []
    for sub in SUBSTEPS:
        rows = np.flatnonzero(d["sub"] == sub)
        totals, examples = gaps(d["grid"][rows, :, 0], d["picks"][rows])
        summary.append({"sub": sub, **totals})
        if sub == 2:
            for name, mask in examples.items():
                i = int(rows[mask][0])
                records.extend(replay(work, d, i, name))
                print(name, d["seed"][i], flush=True)
    table(out / "gaps.csv", summary)
    table(out / "gap_examples.csv", records)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=DEST)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        with tempfile.TemporaryDirectory(prefix="gap-evidence-") as tmp:
            out = Path(tmp)
            build(args.folder, out)
            for name in ("gaps.csv", "gap_examples.csv"):
                if (out / name).read_bytes() != (args.folder / name).read_bytes():
                    raise ValueError(("different physical evidence", name))
    else:
        build(args.folder, args.folder)
