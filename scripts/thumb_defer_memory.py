"""Exploratory readout of existing 10 ms branches. No extra physical degrees of freedom.

We have already seen the first two step cohorts. The inexpensive alternatives
are descriptions of where the learned decisions matter, not candidate selection.
"""

import json

import numpy as np
from relook_policy import forest, infer
from thumb_defer_fit import LOCAL
from thumb_defer_live import edition
from thumb_defer_sim import data
from thumb_defer_source import ROOM
from thumb_defer_transfer import DELAY, SEED, choices, load
from thumb_room_evidence import effect
from thumb_room_policy import compact, frozen, parameters

SMALL = {"trees": 4, "depth": 3, "leaf": 18}


def vectors(b, rows, tiny):
    x = b["x"][rows]
    if tiny:
        x = compact(x)
    return np.c_[x, np.eye(6)[b["program"][rows]]]


def fit(b):
    keep = b["program"] >= 0
    x = b["grid"][keep]
    ok = x[..., 0] == 1
    y = 0.75 * ok.all(-1) + 0.25 * ok[..., 0] - (x[..., 1] == 0).any(-1)
    p = b["program"][keep]
    common = int(y.sum(0).argmax())
    return {
        "common": common,
        "count": np.bincount(p, minlength=6).tolist(),
        "per_return": [
            int(y[p == k].sum(0).argmax()) if (p == k).any() else common
            for k in range(6)
        ],
        "tiny": forest(vectors(b, keep, True), y, seed=SEED, **SMALL),
        "early": forest(vectors(b, keep, False), y, seed=SEED, **LOCAL),
    }


def select(m, b):
    active = b["program"] >= 0
    out = {key: np.full(len(active), -1, dtype=int) for key in m if key != "count"}
    out["common"][active] = m["common"]
    out["per_return"][active] = np.array(m["per_return"])[b["program"][active]]
    for key in ("early", "tiny"):
        out[key][active] = infer(m[key], vectors(b, active, key == "tiny")).argmax(1)
    return out


def describe(model):
    if isinstance(model, dict):
        trees = model["forest"]
        return {
            "width": model["width"],
            "trees": len(trees),
            "nodes": sum(map(len, trees)),
            "json_bytes": len(json.dumps(model, separators=(",", ":")).encode()),
        }
    return {"entries": len(model) if isinstance(model, list) else 1}


def trajectory(d):
    """A number zero can denote several corrections. Compare actual coefficients."""
    m = frozen(ROOM)
    same = np.zeros(len(d["seed"]), bool)
    for i, (p, q) in enumerate(d["picks"][:, [0, DELAY], 0, 0]):
        if p >= 0 and q >= 0:
            same[i] = np.array_equal(
                parameters(m, p, d["x"][i, 0]), parameters(m, q, d["x"][i, DELAY])
            )
    return same


def evidence(folder, b, d, v):
    practice = data(folder / "transfer_practice.npz")
    m = fit(practice)
    prior = edition(folder, "practiced")[0]
    actual = choices(prior, b, v)
    rows = select(m, b) | actual
    i = np.arange(len(b["seed"]))
    g = b["grid"]
    old = d["picks"][:, 0, 0, 1]
    can = (b["available"] == 1) & (b["program"] >= 0)
    # Diagnostic only. Preserve the old index choice on the new return.
    other = g[i, old]
    same = trajectory(d)
    original = g[i, actual["original"]]
    shifted = b["reference"][:, 3]
    np.testing.assert_array_equal(shifted[can & same], other[can & same])
    masks = {
        "same": same & (old == b["finger"]),
        "return": ~same & (old == b["finger"]),
        "finger": same & (old != b["finger"]),
        "both": ~same & (old != b["finger"]),
    }
    model_summary = {
        k: describe(a)
        for k, a in (m | prior).items()
        if k in (*rows, "proprio", "visual") and k != "camera"
    }
    out = {
        "model": model_summary,
        "training_count": m["count"],
        "per_return": m["per_return"],
        "common": m["common"],
        "sub": {},
    }
    for sub in (1, 2, 4):
        use = d["sub"] == sub
        active = can & use
        grade = {}
        for k, j in rows.items():
            q = g[i, j]
            assert not ((j < 0) & (q[..., 0] == 1).any(1)).any()
            grade[k] = {
                "three": (q[use, ..., 0] == 1).all(-1).sum(),
                "nominal": (q[use, 0, 0] == 1).sum(),
                "changed_finger": (use & (j != b["finger"])).sum(),
                "lost_points": (
                    (original[use, ..., 0] == 1) & (q[use, ..., 0] != 1)
                ).sum(),
                "new_limits": (
                    (original[use, ..., 1] != 0) & (q[use, ..., 1] == 0)
                ).sum(),
                "limits": (q[use, ..., 1] == 0).any(-1).sum(),
            }
        moved = {}
        steps = [(r[..., 0] == 1).all(-1) for r in (shifted, other, original)]
        for k, component in masks.items():
            test = component & active
            moved[k] = {"n": test.sum(), "three": [int(u[test].sum()) for u in steps]}
        assert sum(z["n"] for z in moved.values()) == active.sum()
        compare = {}
        for order, (new, old_name) in enumerate(
            (
                ("per_return", "common"),
                ("tiny", "per_return"),
                ("early", "tiny"),
                ("practiced", "early"),
                ("practiced", "per_return"),
                ("camera", "practiced"),
            )
        ):
            after = (g[i, rows[new], :, 0] == 1).all(-1)[use]
            before = (g[i, rows[old_name], :, 0] == 1).all(-1)[use]
            compare[new + "-vs-" + old_name] = effect(
                after, before, 75133 + sub * 10 + order
            )
        out["sub"][str(sub)] = {
            "n": use.sum(),
            "comparable": active.sum(),
            "steps": moved,
            "score": grade,
            "compare": compare,
        }
    return out, m


def save(folder, out):
    b, d, v = load(folder, "test")
    summary, m = evidence(folder, b, d, v)
    (out / "small.json").write_text(
        json.dumps(m, separators=(",", ":"), allow_nan=False) + "\n"
    )
    return summary
