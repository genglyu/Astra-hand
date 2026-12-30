"""Separate familiarity of a downstream selector from the value of waiting.

Only practice labels are changed. All upper selectors are tested with the same
original lower policy. Motion bank and earlier choices keep their common history.
"""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from thumb_defer_fit import FOLDS, fit, fold_ids, sha
from thumb_defer_sim import BATCH, Held, bundle, data, save
from thumb_defer_source import CLOCKS, LENSES, ROOM, inputs
from thumb_relook_data import pool
from thumb_room_policy import decide, finish, frozen, parameters, train
from thumb_room_rank import library

VARIANTS = ("included", "excluded", "fresh")
OLD = ("x", "hand", "grid", "late")


def partitions(seeds):
    fold = fold_ids(seeds)
    ids, counts = np.unique(seeds, return_counts=True)
    alone = np.isin(seeds, ids[counts == 1])
    size = len(seeds) - np.bincount(fold).max()
    masks = []
    for k in range(FOLDS):
        train_mask = fold != k
        # For group k, model k is held out, model k+1 includes all of k.
        # Trim other singletons to keep model sizes identical.
        other = alone & train_mask & (fold != (k - 1) % FOLDS)
        excess = train_mask.sum() - size
        trim = np.random.default_rng(7193 + k).permutation(np.flatnonzero(other))[
            :excess
        ]
        train_mask[trim] = False
        assert train_mask.sum() == size
        assert not set(seeds[train_mask]).intersection(seeds[~train_mask])
        masks.append(train_mask)
    masks = np.stack(masks)
    for k in range(FOLDS):
        assert not masks[k, fold == k].any()
        assert masks[(k + 1) % FOLDS, fold == k].all()
    return fold, masks


def refit(previous, mask):
    return train(
        {key: previous[key][mask] for key in OLD},
        library(ROOM),
        frozen(ROOM)["fixed_finger"],
    )


def issue(parts, previous, masks):
    for k, mask in enumerate(masks):
        path = parts / f"head{k}.json"
        raw = (
            json.dumps(refit(previous, mask), separators=(",", ":"), allow_nan=False)
            + "\n"
        ).encode()
        if path.exists():
            assert path.read_bytes() == raw
        else:
            path.write_bytes(raw)


@lru_cache
def head(parts, k):
    return json.loads((parts / f"head{k}.json").read_text())


def positions(d, old):
    keys = {key: i for i, key in enumerate(zip(d["seed"], d["sub"], strict=True))}
    ix = np.array([keys[key] for key in zip(old["seed"], old["sub"], strict=True)])
    assert len(ix) == len(set(ix)) == 718
    np.testing.assert_array_equal(d["x"][ix, 0], old["x"])
    assert (d["seed"][ix] < 6280000).all()
    return ix


def trial(item):
    parts, pair, fold, x, picks, measurements, hand, grid = item
    models = (head(parts, (fold + 1) % FOLDS), head(parts, fold))
    out_picks = np.full((2, *picks.shape), -1, dtype=np.int8)
    out_hand = np.full((2, *hand.shape), np.nan)
    out_grid = np.full((2, *grid.shape), np.nan)
    out_grid[..., 0] = 0
    a = None
    for k, t in enumerate(CLOCKS):
        ready = False
        if not np.isfinite(x[k]).all():
            continue
        prior = {
            int(p): (hand[k, i], measurements[k, i])
            for i, (p, _) in enumerate(picks[k])
        }
        results = {tuple(z): grid[k, i] for i, z in enumerate(picks[k])}
        active = None
        for n, m in enumerate(models):
            for i, method in enumerate(LENSES):
                p, _ = decide(m, method, x[k])
                if p in prior:
                    h, sig = prior[p]
                    j = finish(m, p, x[k], sig)
                else:
                    j = None
                if j is None or ((p, j) not in results and active != p):
                    if a is None:
                        a = Held(*pair)
                    if not ready:
                        if not a.release(t):
                            raise ValueError("different handoff")
                        np.testing.assert_array_equal(a.x, x[k])
                        ready = True
                    h = a.handoff(parameters(m, p, x[k]))
                    if j is not None:
                        np.testing.assert_array_equal(h, prior[p][0])
                        np.testing.assert_array_equal(a.late, prior[p][1])
                    else:
                        j = finish(m, p, x[k], a.late)
                        prior[p] = h, a.late
                    active = p
                if (p, j) not in results:
                    assert active == p
                    if h[0]:
                        results[p, j] = a.results(j)
                    else:
                        results[p, j] = out_grid[n, k, i].copy()
                out_picks[n, k, i] = p, j
                out_hand[n, k, i] = h
                out_grid[n, k, i] = results[p, j]
    return {
        "seed": pair[0][0],
        "sub": pair[0][3],
        "picks": out_picks,
        "hand": out_hand,
        "grid": out_grid,
    }


def match(b, old, first=0):
    ix = slice(first, first + len(b["seed"]))
    for key in ("seed", "sub"):
        np.testing.assert_array_equal(b[key], old[key][ix])
    i = np.arange(first, first + len(b["seed"]))[:, None, None]
    p, j = b["picks"][:, :, 0].transpose(3, 0, 1, 2)
    np.testing.assert_array_equal(b["hand"][:, :, 0], old["hand"][i, p])
    np.testing.assert_array_equal(
        b["grid"][:, :, 0, :, :, :-1], old["grid"][i, p, j, :, :-1]
    )


def collect(folder, n):
    parts = folder / "parts"
    parts.mkdir(exist_ok=True, parents=True)
    d = data(folder / "practice.npz")
    old = data(ROOM / "practice.npz")
    ix = positions(d, old)
    fold, masks = partitions(old["seed"])
    print("fit heads", np.bincount(fold), masks.sum(1), flush=True)
    issue(parts, old, masks)
    work = inputs(folder, "practice")
    jobs = [
        (
            parts,
            work[i],
            int(fold[j]),
            d["x"][i],
            d["picks"][i],
            d["late"][i],
            d["hand"][i],
            d["grid"][i],
        )
        for j, i in enumerate(ix)
    ]
    chunks = []
    with pool(n) as w:
        for i in range(0, len(jobs), BATCH):
            path = parts / f"folds_{i:04d}.npz"
            if path.exists():
                part = data(path)
                match(part, old, i)
            else:
                part = bundle(list(w.map(trial, jobs[i : i + BATCH])))
                match(part, old, i)
                save(path, **part)
            chunks.append(part)
            print("heads", i + len(part["seed"]), len(jobs), flush=True)
    b = {key: np.concatenate([a[key] for a in chunks]) for key in chunks[0]}
    save(
        folder / "folds.npz",
        **b,
        ix=ix,
        fold=fold,
        masks=masks,
        names=VARIANTS[:2],
        heads=[sha(parts / f"head{k}.json") for k in range(FOLDS)],
    )


def recover(folder, *, verify=False):
    d = data(folder / "practice.npz")
    v = data(folder / "practice_view.npz")
    b = data(folder / "folds.npz")
    old = data(ROOM / "practice.npz")
    match(b, old)
    ix = positions(d, old)
    np.testing.assert_array_equal(b["ix"], ix)
    np.testing.assert_array_equal(b["names"], VARIANTS[:2])
    fold, masks = partitions(old["seed"])
    np.testing.assert_array_equal(b["fold"], fold)
    np.testing.assert_array_equal(b["masks"], masks)
    if verify:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            where = Path(tmp)
            issue(where, old, masks)
            for k, expected in enumerate(b["heads"]):
                assert sha(where / f"head{k}.json") == expected
                for n, g in enumerate(((k - 1) % FOLDS, k)):
                    model = head(where, k)
                    for i in np.flatnonzero(fold == g):
                        for ll, lens in enumerate(LENSES):
                            p, _ = decide(model, lens, old["x"][i])
                            j = finish(model, p, old["x"][i], old["late"][i, p])
                            assert (b["picks"][i, n, 0, ll] == [p, j]).all()
    for n, variant in enumerate(VARIANTS[:2]):
        # All other observations and the new test controller stay identical.
        study = d.copy()
        for key in ("grid", "hand", "picks"):
            study[key] = d[key].copy()
            study[key][ix] = b[key][:, n]
        yield variant, study, v["extra"]
    use = d["seed"] >= 6280000
    assert use.sum() == 348
    yield (
        "fresh",
        {
            key: d[key][use]
            for key in ("seed", "signal", "grid", "hold", "hand", "history", "sub")
        },
        v["extra"][use],
    )


def learn(folder, verify=False):
    cal = data(folder / "cal.npz")
    for name, d, extra in recover(folder, verify=verify):
        spec = fit(d, extra, cal)
        spec["variant"] = name
        path = folder / f"{name}.json"
        raw = (json.dumps(spec, separators=(",", ":"), allow_nan=False) + "\n").encode()
        if verify or path.exists():
            if path.read_bytes() != raw:
                raise ValueError("regenerated different weights")
        else:
            path.write_bytes(raw)
        print(name, sha(path), spec["ask"]["-20"]["gain"]["triggers"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("action", choices=("collect", "fit", "check"))
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    if a.action == "collect":
        collect(a.folder, a.jobs)
    else:
        learn(a.folder, a.action == "check")
