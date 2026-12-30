"""Additional 1 ms probes only for intervals not already disproved at 0/5/10."""

import argparse
from pathlib import Path

import numpy as np
from thumb_defer_fit import sha
from thumb_defer_sim import bundle, data, save
from thumb_defer_source import CLOCKS
from thumb_relook_data import pool
from thumb_room_sim import STEPS
from thumb_signal_motion import ZERO, Signal
from thumb_signal_trials import DEST, INNER, pairs
from thumb_slots_fit import SLOTS, load, propose


def missing(cues, nominated, fixed):
    ok = (cues[..., 0] == 1).all(-1)
    covered = ok[:, :-2] & ok[:, 1:-1] & ok[:, 2:]
    if ok.shape[1] != len(CLOCKS) or len(nominated) != len(ok):
        raise ValueError("mismatched starts")
    test = np.zeros((len(ok), len(INNER)), bool)
    for k, (lo, hi) in enumerate(SLOTS):
        use = covered[:, k] & ((nominated == k) | (fixed == k))
        test[use] |= (lo < np.array(INNER)) & (np.array(INNER) < hi)
    return test


def tasks(folder, d):
    work = pairs(folder)
    m = load(folder)
    selected, _ = propose(m, d["preview"][:, 0])
    test = missing(d["grid"][:, :, 0], selected, m["fixed"])
    result = []
    for i, (item, use) in enumerate(zip(work, test, strict=True)):
        c, _ = item
        assert c[0] == d["seed"][i] and c[3] == d["sub"][i]
        if use.any():
            result.append((item, tuple(np.array(INNER)[use])))
    return result


def more(job):
    item, times = job
    c, _ = item
    state = Signal(*item)
    rows = []
    for tick in times:
        z = state.compare(int(tick), (ZERO,), details=True)
        rows.append(
            {
                "seed": c[0],
                "sub": c[3],
                "ms": int(tick),
                "preview": state.observations[:2].copy(),
                "grid": z["grid"][0],
                "hold": z["hold"],
                "hand": z["hand"],
                "picks": z["picks"],
            }
        )
    return rows


def index(d):
    return {(s, a): i for i, (s, a) in enumerate(zip(d["seed"], d["sub"], strict=True))}


def ids(batch):
    return [(c[0], c[3], t) for ((c, _), times) in batch for t in times]


def check(batch, part, d, inner):
    keys = ids(batch)
    np.testing.assert_array_equal(
        np.c_[part["seed"], part["sub"], part["ms"]], np.asarray(keys).reshape(-1, 3)
    )
    assert len(keys) == len(set(keys))
    where, full = index(d), index(inner)
    overlaps = []
    for i, (s, a, t) in enumerate(keys):
        if (s, a) in full:
            overlaps.append((i, full[s, a], INNER.index(t)))
    if keys:
        ix = [where[s, a] for s, a, _ in keys]
        np.testing.assert_array_equal(d["preview"][ix], part["preview"])
        y = part["grid"]
        go = part["hand"][:, 0] == 1
        ok = (
            go
            & (part["hand"][:, 1] == 1)
            & (part["hold"][:, 3] == 1)
            & (d["history"][ix] == 1)
        )
        assert y.shape == (len(ix), len(STEPS), d["grid"].shape[-1])
        np.testing.assert_array_equal(
            y[..., 0] == 1, ok[:, None] & (y[..., 1:5] == 1).all(-1)
        )
        np.testing.assert_array_equal(
            np.isfinite(y[..., 1]), np.broadcast_to(go[:, None], y.shape[:-1])
        )
    if overlaps:
        i, j, k = np.array(overlaps).T
        for name in ("grid", "hold", "hand", "picks"):
            expected = inner[name][j, k]
            if name == "grid":
                expected = expected[:, 0]
            np.testing.assert_array_equal(part[name][i], expected)
    return len(overlaps)


def build(folder, n):
    d = data(folder / "cues.npz")
    inner = data(folder / "inner.npz")
    target = tasks(folder, d)
    chunks = []
    (folder / "parts").mkdir(exist_ok=True)
    with pool(n) as workers:
        for i in range(0, len(target), 12):
            batch = target[i : i + 12]
            file = folder / "parts" / f"slot_{i:05}.npz"
            if file.exists():
                part = data(file)
            else:
                part = bundle([r for work in workers.map(more, batch) for r in work])
                check(batch, part, d, inner)
                save(file, **part)
            check(batch, part, d, inner)
            chunks.append(part)
            print("slots", i + len(batch), len(target), flush=True)
    if chunks:
        z = {k: np.concatenate([part[k] for part in chunks]) for k in chunks[0]}
    else:
        z = {k: np.empty(0, dtype=int) for k in ("seed", "sub", "ms")}
    overlap = check(target, z, d, inner)
    path = folder / "intermediate.npz"
    save(path, **z, offer=sha(folder / "offer.json"), source=sha(folder / "cues.npz"))
    print("additional ticks", len(z["seed"]), "already checked", overlap)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path, nargs="?", default=DEST)
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    build(a.folder, a.jobs)
