"""A paired table of downstream opportunities. Selection reads x and late only."""

import argparse
import json
from pathlib import Path

import numpy as np
from thumb_relook_data import pool
from thumb_room_census import SUBSTEPS, reached
from thumb_room_motion import SHIFTS, old
from thumb_room_rank import library
from thumb_room_sim import EFFECTS, HANDOFF, STEPS, Start, earlier

STAGES = ("practice", "calibration", "assessment")


def items(folder, stage):
    if stage == "practice":
        return earlier("practice") + earlier("calibration")
    if stage == "calibration":
        return earlier("assessment")
    if stage == "assessment":
        return reached(folder)
    raise ValueError(stage)


def group(job):
    (c, record), bank = job
    s = Start(c, record)
    cache = {}
    entries = []
    for params in bank.values():
        p = s.old_params if params is None else params
        if p not in cache:
            cache[p] = s.grid(p)
        entries.append(cache[p])
    hand, late, grid = map(np.stack, zip(*entries, strict=True))
    return {
        "x": s.x,
        "hand": hand,
        "late": late,
        "grid": grid,
        "seed": c[0],
        "sub": c[3],
        "history": s.history,
    }


def key(bank):
    return {
        "profiles": np.array(list(bank)),
        "params": np.array(list(bank.values())[1:]),
        "shifts": np.array(SHIFTS),
        "deltas": np.array(STEPS),
        "effects": np.array(EFFECTS),
        "handoff": np.array(HANDOFF),
    }


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def verify(data, pairs, bank):
    for k, expected in key(bank).items():
        np.testing.assert_array_equal(data[k], expected)
    n, m = len(pairs), len(bank)
    g, h = data["grid"], data["hand"]
    assert g.shape == (n, m, 7, 3, len(EFFECTS))
    assert h.shape == (n, m, len(HANDOFF))
    assert data["x"].shape == (n, 90) and data["late"].shape == (n, m, 179)
    assert all(np.isfinite(data[k]).all() for k in ("x", "late", "hand"))
    assert np.isin(h[..., :2], (0, 1)).all()
    ready = h[..., 0] == 1
    assert np.isfinite(g[ready]).all() and np.isin(g[ready][..., :5], (0, 1)).all()
    assert np.isnan(g[~ready][..., 1:]).all()
    passed = (h[..., :2].min(-1) == 1) & data["history"][:, None]
    np.testing.assert_array_equal(
        g[..., 0], passed[:, :, None, None] & (g[..., 1:5] == 1).all(-1)
    )
    assert next(iter(bank)) == "original"
    for i, (c, r) in enumerate(pairs):
        assert (c[0], c[3]) == (data["seed"][i], data["sub"][i])
        x = data["x"][i]
        np.testing.assert_array_equal(x, json.loads(r["x"]))
        action = int(r["action"])
        assert action == x[-16:].argmax()
        assert ready[i, 0] == (r["outcome"] != "unknown")
        if ready[i, 0]:
            assert (
                int(r["restored"]) == h[i, 0, 1] and float(r["dist_mm"]) == h[i, 0, 2]
            )
            assert bool(int(r["again"]) and int(r["clamped"])) == data["history"][i]
            finger = old(action)[1]
            for j, k in enumerate(EFFECTS[:8]):
                assert g[i, 0, finger, 0, j] == float(r[k]), (c, k)
    return data


def dataset(folder, stage):
    return verify(load(folder / f"{stage}.npz"), items(folder, stage), library(folder))


def collect(folder, stage, n, scratch, through=SUBSTEPS[-1]):
    """Flush small verified chunks so a long run can resume without dropping a start."""
    partial = through != SUBSTEPS[-1]
    if partial:
        if stage != "assessment":
            raise ValueError("only the assessment census may be in progress")
        pairs = reached(folder, SUBSTEPS[: SUBSTEPS.index(through) + 1])
        # The next step's first starts must be allowed to complete the last chunk.
        pairs = pairs[: len(pairs) // 48 * 48]
    else:
        pairs = items(folder, stage)
    bank = library(folder)
    dest = folder / f"{stage}.npz"
    if dest.exists():
        dataset(folder, stage)
        return
    scratch.mkdir(parents=True, exist_ok=True)
    parts = []
    with pool(n) as w:
        for i in range(0, len(pairs), 48):
            batch = pairs[i : i + 48]
            path = scratch / f"room_{stage}_{i:04}.npz"
            if not path.exists():
                raw = list(w.map(group, [(item, bank) for item in batch]))
                part = {k: np.stack([s[k] for s in raw]) for k in raw[0]}
                part.update(key(bank))
                verify(part, batch, bank)
                tmp = path.with_suffix(".writing.npz")
                np.savez_compressed(tmp, **part)
                tmp.replace(path)
            parts.append(verify(load(path), batch, bank))
            print(stage, i + len(batch), len(pairs), flush=True)
    if partial:
        return
    data = key(bank)
    for k in parts[0]:
        if k not in data:
            data[k] = np.concatenate([p[k] for p in parts])
    verify(data, pairs, bank)
    np.savez_compressed(dest, **data)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("stages", nargs="+", choices=STAGES)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--scratch", type=Path)
    p.add_argument("--through", type=int, choices=SUBSTEPS, default=SUBSTEPS[-1])
    a = p.parse_args()
    for stage in a.stages:
        collect(a.folder, stage, a.jobs, a.scratch or a.folder / "chunks", a.through)
