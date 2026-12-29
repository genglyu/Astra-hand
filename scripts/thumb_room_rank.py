"""Re-test short-listed thumb trajectories on the same starts before learning a policy."""

import argparse
import json
from pathlib import Path

import numpy as np
from thumb_relook_data import pool
from thumb_room_motion import SHIFTS, ZERO, valid
from thumb_room_search import (
    GENERATIONS,
    POPULATION,
    balanced,
    evaluate,
    probes,
    sample,
    utility,
)
from thumb_room_sim import EFFECTS, HANDOFF, STEPS, earlier


def save_text(path, obj):
    text = json.dumps(obj, indent=2, allow_nan=False) + "\n"
    if path.exists():
        if text != path.read_text():
            raise ValueError(f"changed selection in {path}")
    else:
        path.write_text(text)


def bundle(folder):
    out = {}
    for kind in ("pose", "room"):
        for i in range(GENERATIONS):
            with np.load(folder / f"{kind}_{i:02}.npz") as data:
                out.update({f"{kind}_{i}_{k}": data[k] for k in data.files})
    np.savez_compressed(folder / "search.npz", **out)


def candidates(folder, kind):
    options = [ZERO]
    if kind == "room":
        with np.load(folder / "pilot.npz") as data:
            np.testing.assert_array_equal(data["params"], probes())
            scores = utility(data["hand"], data["grid"]).mean(0)
            options.extend(
                probes()[i] for i in np.argsort(-scores, kind="stable")[:3] if i
            )
    with np.load(folder / "search.npz") as data:
        for i in range(GENERATIONS):
            key = f"{kind}_{i}_"
            ps = data[key + "params"]
            ind = data[key + "valid"]
            assert ps.shape == (POPULATION, len(ZERO))
            np.testing.assert_array_equal(
                ind, [j for j, p in enumerate(ps) if valid(tuple(p))]
            )
            g = data[key + "grid"] if kind == "room" else None
            score = utility(data[key + "hand"], g).mean(0)
            options.append(tuple(ps[ind[score.argmax()]]))
    return options


def group():
    items = earlier("calibration")
    return [items[k] for k in balanced(items, 24, 9103)]


def compare(folder, n, kind):
    params = candidates(folder, kind)
    items = group()
    path = folder / f"rank_{kind}.npz"
    if kind == "pose":
        with pool(n) as w:
            h = np.stack(
                [
                    a
                    for a, _ in w.map(
                        evaluate, [(json.dumps(r), params, None) for r in items]
                    )
                ]
            )
        np.savez_compressed(
            path,
            seeds=[(c[0], c[3]) for c, _ in items],
            params=params,
            keys=HANDOFF,
            hand=h,
        )
    else:
        sample(folder, path.stem, n, items, params, list(range(len(SHIFTS))))


def rank(folder, kind):
    with np.load(folder / f"rank_{kind}.npz") as d:
        np.testing.assert_array_equal(d["params"], candidates(folder, kind))
        np.testing.assert_array_equal(d["seeds"], [(c[0], c[3]) for c, _ in group()])
        np.testing.assert_array_equal(d["keys"], HANDOFF)
        if kind == "room":
            np.testing.assert_array_equal(d["effects"], EFFECTS)
            np.testing.assert_array_equal(d["fingers"], np.arange(7))
            np.testing.assert_array_equal(d["offsets"], STEPS)
        h, ps = d["hand"], d["params"]
        g = d["grid"] if kind == "room" else None
    # A trajectory which was vetoed or had an invalid start in the ranking
    # trials is not eligible for either objective. Test failures remain visible.
    usable = h[..., :2].min((0, 2)) == 1
    if not usable.any():
        raise ValueError("no preparation restored all ranking starts")
    score = utility(h, g).mean(0)
    winner = int(np.where(usable, score, -np.inf).argmax())
    selection = {
        "index": winner,
        "params": ps[winner].tolist(),
        "ranking": score.tolist(),
        "eligible": usable.tolist(),
    }
    if g is not None:
        robust = g[..., 0].min(-1)
        available = robust.max(-1)
        extra = (available * (1 - available[:, [winner]])).sum(0)
        complement = max(np.flatnonzero(usable), key=lambda i: (extra[i], score[i], -i))
        fixed = robust.mean(0) - (g[..., 1] == 0).any(-1).mean(0)
        row, col = np.unravel_index(
            np.where(usable[:, None], fixed, -np.inf).argmax(), fixed.shape
        )
        selection.update(
            coverage=available.sum(0).astype(int).tolist(),
            count=robust.sum((0, 2)).astype(int).tolist(),
            extra=extra.astype(int).tolist(),
            complement=int(complement),
            reserve=ps[complement].tolist(),
            fixed_index=int(row),
            fixed_finger=int(col),
            fixed=ps[row].tolist(),
        )
    return selection


def select(folder):
    out = {k: rank(folder, k) for k in ("pose", "room")}
    save_text(folder / "preparations.json", out)
    print({k: v["index"] for k, v in out.items()})
    return out


def library(folder):
    record = json.loads((folder / "preparations.json").read_text())
    b = record["room"]
    # The previous policy may already have changed the thumb trajectory.
    # It is recomputed from the current observation, never looked up by seed.
    return {
        "original": None,
        "plain": ZERO,
        "pose": tuple(record["pose"]["params"]),
        "wide": tuple(b["params"]),
        "reserve": tuple(b["reserve"]),
        "fixed": tuple(b["fixed"]),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--run", action="store_true")
    a = p.parse_args()
    if a.run:
        bundle(a.folder)
        for method in ("pose", "room"):
            compare(a.folder, a.jobs, method)
    select(a.folder)
