"""Separate accepting a timing change, carrying it out and completing the spin."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
from thumb_defer_evidence import average, plain, table
from thumb_defer_fit import sha
from thumb_defer_sim import HOLD, data
from thumb_defer_source import DEST, ROOM
from thumb_interrupt import (
    ARRIVAL,
    DUE,
    LAGS,
    RESULTS,
    branch,
    check,
    cohort,
)
from thumb_interrupt_live import NAME, verify
from thumb_room_census import SUBSTEPS
from thumb_room_evidence import effect
from thumb_room_sim import EFFECTS, HANDOFF, STEPS

FILES = ("interrupt.json", "interrupt.csv", "interrupt_examples.csv")


def kept(d):
    """A successful change needs the complete history, through the agreed time."""
    return (
        (d["stage"] >= 2)
        & (d["end_support"][..., 2] == 1)
        & (d["history"][:, None] == 1)
    )


def once_lost(a):
    return (a & ~np.logical_and.accumulate(a, axis=1)).any(1)


def last(a):
    return np.logical_and.accumulate(a, axis=1).sum(1) - 1


def sample_quantile(x):
    if not len(x):
        return None
    return np.round(np.quantile(x, [0.1, 0.5, 0.9]), 6)


def stats(b, sub):
    ix = b["sub"] == sub
    stage, arrivals, end, grid, q, after = (
        b[k][ix]
        for k in ("stage", "arrival", "end_support", "grid", "end_state", "after")
    )
    passed = kept(b)[ix]
    launched = stage == 4
    ok = grid[..., 0] == 1
    success = ok.all(-1)
    unsafe = grid[..., 1] == 0
    at_start = arrivals[..., 3] == 1
    actual = end[..., 2] == 1
    confirmed = at_start & (stage >= 1)
    invalid = launched & (b["hand"][ix, :, 1] != 1)
    same = passed & passed[:, :1] & launched & launched[:, :1] & (after == after[:, :1])
    assert not (passed & ~confirmed).any()
    assert not (success & ~passed).any()
    assert not (same & (after == "")).any()
    span_um = np.linalg.norm(q[..., :3] - q[:, :1, :3], axis=2) * 1e6
    diff_mm_s = np.linalg.norm(q[..., 7:10] - q[:, :1, 7:10], axis=2) * 1e3
    missed = confirmed & ~passed
    records = []
    for k in LAGS:
        change = success[:, k] != success[:, 0]
        common = same[:, k]
        stats = {
            "sub": sub,
            "k": k,
            "n": len(stage),
            "pad_at_request": (stage[:, k] > 0).sum(),
            "support_at_request": at_start[:, k].sum(),
            "both_at_request": confirmed[:, k].sum(),
            "accepted_but_already_lost": (~at_start[:, k] & (stage[:, k] > 0)).sum(),
            "pad_to_end": (stage[:, k] >= 2).sum(),
            "retained": passed[:, k].sum(),
            "lost_after_request": missed[:, k].sum(),
            "failed_physical_after_request": (missed[:, k] & ~actual[:, k]).sum(),
            "unknown_end_after_veto": (
                missed[:, k] & actual[:, k] & (b["through"][ix, k] < DUE)
            ).sum(),
            "pad_only_at_end": ((stage[:, k] >= 2) & ~actual[:, k]).sum(),
            "unissued": (~launched[:, k]).sum(),
            **{s: (stage[:, k] == i).sum() for i, s in enumerate(RESULTS)},
            "invalid": invalid[:, k].sum(),
            "new_invalid": (invalid[:, k] & ~invalid[:, 0]).sum(),
            "any_limit": unsafe[:, k].any(-1).sum(),
            "new_limit": (unsafe[:, k] & ~unsafe[:, 0]).any(-1).sum(),
            "travel_rad": average(grid[launched[:, k], k, 0, -1]),
            "restored_at_launch": (launched[:, k] & ~invalid[:, k]).sum(),
            **{
                "nominal_" + name: (grid[:, k, 0, column] == 1).sum()
                for column, name in enumerate(EFFECTS[1:5], start=1)
            },
            "nominal": ok[:, k, 0].sum(),
            "three": success[:, k].sum(),
            "wins": (success[:, k] & ~success[:, 0]).sum(),
            "losses": (~success[:, k] & success[:, 0]).sum(),
            "lost_any": (ok[:, 0] & ~ok[:, k]).any(-1).sum(),
            "same_commands": common.sum(),
            "same_but_changed": (common & change).sum(),
            "same_wins": (common & change & success[:, k]).sum(),
            "same_losses": (common & change & success[:, 0]).sum(),
        }
        assert (
            stats["both_at_request"] == stats["retained"] + stats["lost_after_request"]
        )
        assert stats["same_wins"] + stats["same_losses"] == stats["same_but_changed"]
        assert stats["three"] == stats["wins"] - stats["losses"] + success[:, 0].sum()
        assert stats["restored_at_launch"] + stats["invalid"] == stats["launched"]
        assert all(
            stats["nominal"] <= stats["nominal_" + field] <= stats["launched"]
            for field in EFFECTS[1:5]
        )
        records.append(stats)
    horizon = last(passed)
    first = {
        "n": len(horizon),
        "last_consecutive_k": np.bincount(horizon + 1, minlength=len(LAGS) + 1),
        "support_returns_after_miss": once_lost(passed).sum(),
        "spin_returns_after_miss": once_lost(success).sum(),
        "spin_through_five": success[:, :6].all(1).sum(),
        "same_motion": {},
    }
    for k in LAGS:
        common = same[:, k]
        first["same_motion"][str(k)] = {
            "center_um_p10_50_90": sample_quantile(span_um[common, k]),
            "speed_difference_mm_s_p10_50_90": sample_quantile(diff_mm_s[common, k]),
            "changed": (common & (success[:, k] != success[:, 0])).sum(),
        }
    first["one_tick_vs_none"] = effect(success[:, 1], success[:, 0], 38401 + sub)
    return first, records, same, success


def witnesses(b, sub, same, success):
    source = np.flatnonzero(b["sub"] == sub)
    cases = [("first", 0)]
    for tag, valid in (
        ("same_lost", same[:, 1] & success[:, 0] & ~success[:, 1]),
        ("same_won", same[:, 1] & ~success[:, 0] & success[:, 1]),
    ):
        if valid.any():
            cases.append((tag, np.flatnonzero(valid)[0]))
    for tag, rel in cases:
        i = source[rel]
        for k in LAGS:
            pad, force, _, _, current = b["arrival"][i, k]
            truth = b["end_support"][i, k]
            broken = b["loss_step"][i, k]
            active = b["stage"][i, k] >= 2
            passed = b["grid"][i, k, :, 0] == 1
            q = b["end_state"][i]
            yield {
                "sub": sub,
                "seed": b["seed"][i],
                "example": tag,
                "k": k,
                "pad_min_mn": round(1000 * pad, 3),
                "pad_now_mn": round(current * 1000, 3),
                "min_load_at_arrival_mn": force * 1000,
                "physical_until_ms": b["through"][i, k],
                "min_load_mn": truth[0] * 1000,
                "span_mm": truth[1],
                "first_load_loss_end_ms": (broken + 1) / sub if broken >= 0 else "",
                "first_bad_pad_ms": b["first_pad"][i, k]
                if b["first_pad"][i, k] >= 0
                else "",
                "result": RESULTS[b["stage"][i, k]],
                "retained": int(active and truth[2] and b["history"][i]),
                "same_after": int(same[rel, k]),
                "center_diff_um": np.linalg.norm(q[k, :3] - q[0, :3]) * 1e6
                if active
                else "",
                "velocity_diff_mm_s": np.linalg.norm(q[k, 7:10] - q[0, 7:10]) * 1e3
                if active
                else "",
                "picks": "/".join(map(str, b["picks"][i, k]))
                if b["picks"][i, k, 0] >= 0
                else "",
                "ok_0_minus_plus": "".join(map(str, passed.astype(int)))
                if b["stage"][i, k] == 4
                else "",
                "three": int(passed.all()),
            }


def audit(parent, folder, out, physics=False):
    b, d = data(folder / "interrupt.npz"), data(parent / "test.npz")
    for name, val in {
        "lags": LAGS,
        "stages": RESULTS,
        "arrival_fields": ARRIVAL,
        "handoff": HANDOFF,
        "hold_fields": HOLD,
        "steps": STEPS,
        "effects": EFFECTS,
        "due": DUE,
        "source": sha(parent / "test.npz"),
        "policy": sha(ROOM / "policy.json"),
    }.items():
        np.testing.assert_array_equal(b[name], val)
    work = cohort(parent)
    check(b, work, d)
    assert (b["history"] == 1).all()
    trials = verify(folder, parent, work, b, d)
    result = {
        "source": sha(parent / "test.npz"),
        "hashes": {k: sha(folder / k) for k in ("interrupt.npz", NAME)},
        "writer": trials,
        "bins_last_consecutive_k": list(range(-1, len(LAGS))),
        "sub": {},
    }
    report, examples = [], []
    horizons = []
    for sub in SUBSTEPS:
        s, r, same, success = stats(b, sub)
        result["sub"][str(sub)] = s
        report.extend(r)
        examples.extend(witnesses(b, sub, same, success))
        group = np.flatnonzero(b["sub"] == sub)
        horizons.append(last(kept(b)[group]))
        if physics:
            i = group[len(group) // 2]
            for key, value in branch(work[i]).items():
                np.testing.assert_array_equal(value, b[key][i])
        print(sub, [(x["retained"], x["three"]) for x in r], flush=True)
    lim = np.stack(horizons)
    result["same_last_k"] = (np.ptp(lim, axis=0) == 0).sum()
    result["all_retained_by_k"] = (
        np.stack([kept(b)[b["sub"] == s] for s in SUBSTEPS]).all(0).sum(0)
    )
    paired = np.stack(
        [(b["grid"][b["sub"] == s, ..., 0] == 1).all(-1) for s in SUBSTEPS]
    )
    result["all_three_by_k"] = paired.all(0).sum(0)
    assert (result["all_three_by_k"] <= result["all_retained_by_k"]).all()
    table(out / "interrupt.csv", report)
    table(out / "interrupt_examples.csv", examples)
    (out / "interrupt.json").write_text(
        json.dumps(result, default=plain, allow_nan=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path, nargs="?", default=DEST)
    p.add_argument("--parent", type=Path, default=DEST)
    p.add_argument("--physics", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if a.verify:
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            audit(a.parent, a.folder, out, a.physics)
            for name in FILES:
                if (out / name).read_bytes() != (a.folder / name).read_bytes():
                    raise ValueError("different interrupt evidence")
    else:
        audit(a.parent, a.folder, a.folder, a.physics)
