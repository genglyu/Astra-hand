"""Choose a pair of start times before either cue, from pre-release readings only."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from relook_policy import forest, infer
from thumb_defer_fit import LOCAL, fold_ids, sha
from thumb_defer_sim import data
from thumb_defer_source import CLOCKS, DEST, LENSES, ROOM

SLOTS = tuple(zip(CLOCKS[:-2], CLOCKS[2:], strict=True))
TINY = {"trees": 4, "depth": 3, "leaf": 18}
SEED = 27619
MODEL = {
    "version": "report-two.v1",
    "scope": "634 preapproved simulation only, no controller adoption",
    "training": "632, original options, 1 and 0.5 ms, equal weight per held start",
    "slots": [list(pair) for pair in SLOTS],
    "criterion": "all three offsets at both endpoints, issued and physically verified",
    "previews_ms": [-20, 0],
    "seed": SEED,
    "forest": LOCAL,
    "small": TINY,
    "bands": "strictly outside seed-held-out maximum score quantiles 0.2 and 0.8",
}
METHODS = ("full", "image", "tiny", "at_release")


def labels(grid):
    """grid indexed by start, trigger, residual speed, checked outcomes."""
    if grid.shape[1:3] != (5, 3):
        raise ValueError("expected five cues and three residual speeds")
    ok = (grid[..., 0] == 1).all(-1)
    return ok[:, :-2] & ok[:, 2:]


def train(preview, y, seeds):
    """All 95 measurements at -20 except for two explicit ablations."""
    early = preview[:, 0]
    n = len(y)
    fold = fold_ids(seeds)
    oof = np.empty((n, 3))
    for i in range(5):
        keep = fold != i
        assert not set(seeds[keep]).intersection(seeds[~keep])
        m = forest(early[keep], y[keep], seed=SEED + i + 1, **LOCAL)
        oof[~keep] = infer(m, early[~keep])
    selected = oof.argmax(-1)
    top = oof.max(-1)
    assert np.isfinite(top).all()
    return {
        "description": MODEL,
        "n": n,
        "total": y.sum(0).tolist(),
        "fixed": int(y.sum(0).argmax()),
        "probability": y.mean(0).tolist(),
        "cuts": np.quantile(top, [0.2, 0.8]).tolist(),
        "out_of_fold": int(y[np.arange(n), selected].sum()),
        "full": forest(early, y, seed=SEED, **LOCAL),
        "image": forest(early[:, :6], y, seed=SEED, **LOCAL),
        "tiny": forest(early, y, seed=SEED, **TINY),
        "at_release": forest(preview[:, 1], y, seed=SEED, **LOCAL),
    }


def fit(parent):
    path = parent / "test.npz"
    d = data(path)
    assert LENSES[0] == "options" and tuple(SLOTS) == ((0, 10), (5, 15), (10, 20))
    assert np.array_equal(d["clocks"], CLOCKS)
    use = np.isin(d["sub"], (1, 2))
    ids = d["seed"][use]
    assert use.sum() == 1433 and np.all(ids // 10000 == 632)
    assert len(set(zip(ids, d["sub"][use], strict=True))) == len(ids)
    m = train(d["signal"][use, :2], labels(d["grid"][use, :, 0]), ids)
    m["training_table"] = sha(path)
    m["downstream"] = sha(ROOM / "policy.json")
    return (
        json.dumps(m, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    ).encode()


def propose(model, readings):
    """Only the early 95 observations. Ties go to the earlier pair."""
    scores = infer(model["full"], readings)
    return scores.argmax(axis=-1), scores


@lru_cache
def load(folder):
    m = json.loads((folder / "offer.json").read_bytes())
    if m["description"] != MODEL or m["downstream"] != sha(ROOM / "policy.json"):
        raise ValueError("changed skill or training method")
    return m


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--parent", type=Path, default=DEST)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    raw = fit(a.parent)
    path = a.folder / "offer.json"
    if a.verify or path.exists():
        if path.read_bytes() != raw:
            raise ValueError("different offer model")
    else:
        with path.open("xb") as file:
            file.write(raw)
    model = load(a.folder)
    print({k: v for k, v in model.items() if k not in METHODS})
