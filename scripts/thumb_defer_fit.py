"""Fit the hand and, using held-out practice decisions, the request thresholds."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from relook_policy import forest, infer
from thumb_defer_check import validate
from thumb_defer_policy import (
    CAMERA,
    CAP,
    EARLY,
    FULL,
    GATES,
    RULES,
    TOLL,
    choose,
    score,
)
from thumb_defer_source import CLOCKS, LENSES, ROOM
from thumb_relook_data import REPORT

FOLDS = 5
SEED = 23779
LOCAL = {"trees": 32, "depth": 6, "leaf": 8}
ALERT = {"trees": 32, "depth": 4, "leaf": 18}


def outcomes(d):
    grid = d["grid"]
    go = d["hand"][..., 0] == 1
    valid = (
        (d["hand"][..., 1] == 1)
        & (d["history"][:, None, None] == 1)
        & (d["hold"][:, :, None, 3] == 1)
    )
    return {
        "three": (grid[..., 0] == 1).all(-1),
        "nominal": grid[..., 0, 0] == 1,
        "bad": go & ~valid,
        "unknown": ~go,
        "limit": (grid[..., 1] == 0).any(-1),
    }


def values(d):
    a = outcomes(d)
    return (
        0.75 * a["three"]
        + 0.25 * a["nominal"]
        - a["limit"]
        - 2.0 * a["bad"]
        - a["unknown"]
        - TOLL * np.array(CLOCKS)[None, :, None]
    )


def fold_ids(seeds):
    ids, ix = np.unique(seeds, return_inverse=True)
    fold = np.random.default_rng(SEED).permutation(len(ids)) % FOLDS
    return fold[ix]


def body(d, mask, y, extra=None):
    local, view = [], []
    for k, t in enumerate(CLOCKS):
        # This tick can only be reached if all pad checks have passed.
        include = mask & (d["hold"][:, k, 0] > 0.02)
        x = d["signal"][:, k + 1]
        target = y[:, k:].reshape(len(y), -1)
        local.append(forest(x[include], target[include], **LOCAL, seed=SEED + k))
        if extra is not None and t >= CAMERA:
            ok = include & np.isfinite(extra).all(1)
            augmented = np.c_[x, extra, extra - x[:, :4]]
            view.append(forest(augmented[ok], target[ok], **LOCAL, seed=SEED + 100 + k))
        else:
            view.append(None)
    return {"local": local, "view": view}


def roll(model, d, mask, cap):
    """Counterfactual practice under a grant known by 0, without a camera."""
    active = np.flatnonzero(mask)
    result = np.full(len(mask), -1, dtype=int)
    for k, t in enumerate(CLOCKS):
        if t > cap or not len(active):
            break
        bad = d["hold"][active, k, 0] <= 0.02
        result[active[bad]] = k * len(LENSES)
        active = active[~bad]
        if not len(active):
            break
        best = choose(score(model, t, d["signal"][active, k + 1]), t, cap)
        done = best // len(LENSES) == k
        result[active[done]] = best[done]
        active = active[~done]
    assert not len(active) and (result[mask] >= 0).all()
    return result[mask]


def labels(d, y):
    groups = fold_ids(d["seed"])
    chosen = np.empty((len(y), 2), dtype=int)
    for fold in range(FOLDS):
        mask = groups == fold
        assert not set(d["seed"][mask]).intersection(d["seed"][~mask])
        m = body(d, ~mask, y)
        for k, cap in enumerate((CAP, FULL)):
            chosen[mask, k] = roll(m, d, mask, cap)
    i = np.arange(len(y))
    loc, full = chosen.T
    a = y.reshape(len(i), -1)
    three = outcomes(d)["three"].reshape(len(i), -1)
    return {"gain": a[i, full] - a[i, loc], "risk": 1.0 - three[i, loc]}


def threshold(v):
    """No more than floor(n/5) positive triggers in development. Do not split ties."""
    if not len(v) or not np.isfinite(v).all():
        raise ValueError("missing calibration predictions")
    allowed = len(v) // 5
    return max(0.0, float(np.sort(v)[-allowed - 1]))


def fit(d, extra, cal):
    y = values(d)
    m = body(d, np.ones(len(y), dtype=bool), y, extra)
    target = labels(d, y)
    m.update(
        rules=RULES,
        local_config=LOCAL,
        gate_config=ALERT,
        seed=SEED,
        folds=FOLDS,
        ask={},
    )
    for k, t in enumerate((EARLY, 0)):
        spec = m["ask"][str(t)] = {}
        for j, gate in enumerate(GATES):
            model = forest(
                d["signal"][:, k],
                target[gate],
                **ALERT,
                seed=SEED + 200 + 10 * k + j,
            )
            v = infer(model, cal["signal"][:, k])[:, 0]
            cut = threshold(v)
            used = int((v > cut).sum())
            assert used <= len(v) // 5
            spec[gate] = {"model": model, "above": cut, "triggers": used}
    return m


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def train(folder):
    d, v = validate(folder, "practice")
    cal, _ = validate(folder, "cal")
    assert not set(d["seed"]).intersection(cal["seed"])
    assert set(d["sub"]) == set(cal["sub"]) == {1, 2}
    assert len(d["seed"]) == 1066 and len(cal["seed"]) == 696
    m = fit(d, v["extra"], cal)
    m["previous"] = {p.name: sha(p / "policy.json") for p in (ROOM, REPORT)}
    return (json.dumps(m, separators=(",", ":"), allow_nan=False) + "\n").encode()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    raw = train(a.folder)
    file = a.folder / "policy.json"
    if a.check or file.exists():
        if file.read_bytes() != raw:
            raise ValueError("does not match the frozen version")
    else:
        file.write_bytes(raw)
    print(file, len(raw), sha(file))
