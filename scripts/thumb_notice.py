"""Practice predicting how long a timing change is still feasible.

Only the two pressure columns and the pre-release vector may reach a
decision. The label includes the entire required support interval. Neither a
later recovery nor a good spin repairs an intervening loss.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from relook_policy import forest, infer
from thumb_defer_fit import sha
from thumb_defer_sim import data
from thumb_defer_source import DEST
from thumb_interrupt import ARRIVAL, DUE, LAGS, check, cohort
from thumb_interrupt_evidence import kept, last

SMALL = {"trees": 4, "depth": 3, "leaf": 18}
SEED = 84129
NAMES = ("monitor", "fixed", "early", "pressure", "local")
VERSION = {
    "method": "632 interrupt.v1",
    "fitting_seeds": 400,
    "threshold_seeds": 211,
    "permutation": SEED,
    "forest": SMALL,
    "tested_ms": list(LAGS),
    "due": DUE,
    "criterion": "uninterrupted pad, load and excursion through the agreed release",
    "rule": "strictly above the highest failed calibration score at this lag, stop at the first refusal",
    "install": False,
}
FILE = "notice.json"


def split(keys, subs):
    """Two step sizes per case, never separated across development subsets."""
    keys, subs = np.asarray(keys), np.asarray(subs)
    ids = np.unique(keys)
    assert len(ids) == 611 and np.all(ids // 10000 == 632)
    order = np.random.default_rng(SEED).permutation(ids)
    use = np.isin(subs, (1, 2))
    train = use & np.isin(keys, order[:400])
    cal = use & ~train
    assert train.sum() == 800 and cal.sum() == 422
    for s in (1, 2):
        assert np.array_equal(np.sort(keys[subs == s]), ids)
    assert not set(keys[train]) & set(keys[cal])
    return train, cal


def touch(initial, current, previous, minimum):
    """All five readings depend only on the history when a request arrives."""
    v = np.stack(
        (initial, current, current - initial, current - previous, minimum), axis=-1
    )
    if not np.isfinite(v).all() or np.any(minimum > current) or np.any(minimum < 0):
        raise ValueError("noncausal or missing pressure")
    return v


def sensory(now, floor):
    now, floor = np.asarray(now), np.asarray(floor)
    if now.ndim != 2 or floor.shape != now.shape or now.shape[1] != len(LAGS):
        raise ValueError("one pressure pair per tick expected")
    if np.any(np.diff(floor, axis=1) > 0):
        raise ValueError("running minimum increased")
    # The history through R also counts towards every subsequent check.
    expected = np.minimum.accumulate(np.minimum(now, floor[:, :1]), axis=1)
    if not np.array_equal(expected, floor):
        raise ValueError("pressure prefix changed")
    previous = np.c_[now[:, 0], now[:, :-1]]
    return touch(np.broadcast_to(now[:, :1], now.shape), now, previous, floor)


def scores(m, initial, now, floor):
    features = sensory(now, floor)
    return {
        "early": infer(m["early"], initial),
        "pressure": now,
        "local": np.column_stack(
            [infer(m["local"][k], features[:, k])[:, 0] for k in LAGS]
        ),
    }


def limit(scores, available):
    failed = np.where(available, -1.0, scores)
    if (
        scores.shape != available.shape
        or not np.isfinite(scores).all()
        or np.any(scores < 0)
    ):
        raise ValueError("bad scores")
    return failed.max(0).tolist()


def predict(m, initial, now, floor):
    available = floor > 0.020
    raw = scores(m, initial, now, floor)
    answers = {
        "monitor": available,
        "fixed": np.broadcast_to(np.array(LAGS) <= m["until"], available.shape),
    }
    for key, matrix in raw.items():
        answer = matrix > np.asarray(m["limits"][key])
        if key != "early":
            answer &= available
        answers[key] = np.logical_and.accumulate(answer, axis=1)
    return answers


def online(m, initial, now, floor):
    """Replay a single clock, keeping only the first, last and smallest readings.

    The result is the willingness to respond, never an actuator permission.
    A prior offer cannot override the current physical monitor.
    """
    pre = infer(m["early"], initial)
    willing = {name: True for name in NAMES}
    records = {name: [] for name in NAMES}
    prev = begin = running = None
    for k, (pressure, minimum) in enumerate(zip(now, floor, strict=True)):
        if k not in LAGS:
            raise ValueError("outside the offer")
        if not k:
            prev = begin = pressure
            running = minimum
        running = min(running, pressure)
        if minimum != running:
            raise ValueError("wrong prefix")
        x = touch(begin, pressure, prev, minimum)
        guard = minimum > 0.020
        current = {
            "monitor": guard,
            "fixed": k <= m["until"],
            "early": pre[k] > m["limits"]["early"][k],
            "pressure": guard and pressure > m["limits"]["pressure"][k],
            "local": guard and infer(m["local"][k], x)[0] > m["limits"]["local"][k],
        }
        for name, decision in current.items():
            willing[name] = bool(willing[name] and decision)
            records[name].append(willing[name])
        prev = pressure
    return {key: np.array(row, dtype=bool) for key, row in records.items()}


def train(initial, now, floor, y, fit, cal):
    if (fit & cal).any() or not fit.any() or not cal.any():
        raise ValueError("distinct development groups required")
    x = sensory(now, floor)
    m = {
        "method": VERSION,
        "until": int(last(y[cal]).min()),
        "early": forest(initial[fit], y[fit], **SMALL, seed=SEED + 1),
        "local": [
            forest(x[fit, k], y[fit, k], **SMALL, seed=SEED + 2 + k) for k in LAGS
        ],
    }
    raw = scores(m, initial[cal], now[cal], floor[cal])
    m["limits"] = {name: limit(value, y[cal]) for name, value in raw.items()}
    estimated = predict(m, initial[cal], now[cal], floor[cal])
    m["calibration"] = {}
    for name, z in estimated.items():
        bad = (z & ~y[cal]).any(axis=1)
        if name != "monitor" and bad.any():
            raise ValueError("unresolved training error")
        m["calibration"][name] = {
            "overclaimed": int(bad.sum()),
            "valid": int((z & y[cal]).sum()),
            "accepted": z.sum(0).tolist(),
        }
    return m


def fit(folder):
    b, d = data(folder / "interrupt.npz"), data(folder / "test.npz")
    check(b, cohort(folder), d)
    np.testing.assert_array_equal(b["arrival_fields"], ARRIVAL)
    assert b["source"] == sha(folder / "test.npz")
    use, cal = split(b["seed"], b["sub"])
    where = {
        (s, u): i for i, (s, u) in enumerate(zip(d["seed"], d["sub"], strict=True))
    }
    ix = [where[s, u] for s, u in zip(b["seed"], b["sub"], strict=True)]
    assert d["times"][1] == 0
    initial = d["signal"][ix, 1]
    now = b["arrival"][..., 4]
    floor = b["arrival"][..., 0]
    m = train(initial, now, floor, kept(b), use, cal)
    m["evidence"] = {name: sha(folder / name) for name in ("interrupt.npz", "test.npz")}
    return (
        json.dumps(m, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def frozen(folder):
    m = json.loads((folder / FILE).read_text())
    if m["method"] != VERSION or any(
        m["evidence"][name] != sha(folder / name)
        for name in ("interrupt.npz", "test.npz")
    ):
        raise ValueError("changed practice population")
    return m


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path, nargs="?", default=DEST)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    raw = fit(a.folder)
    file = a.folder / FILE
    if a.verify or file.exists():
        if file.read_bytes() != raw:
            raise ValueError("different timing estimates")
    else:
        file.write_bytes(raw)
    print(file, len(raw), sha(file), flush=True)
    print(frozen(a.folder)["calibration"])
