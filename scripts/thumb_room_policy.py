"""Learn where to leave the pen and how to use the remaining strikes.

No simulator, outcome or trial identifier is passed to the two decision functions.
Both can be called without the training library. Selected program numbers index the
stored, unmodified motion bank.
"""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from relook_policy import forest, infer
from thumb_room_grid import dataset
from thumb_room_motion import N, old, valid
from thumb_room_rank import library
from thumb_room_search import utility

PROFILES = ("original", "plain", "pose", "wide", "reserve", "fixed")
METHODS = (
    "old",
    "raw_pose",
    "fixed",
    "plain",
    "pose",
    "wide",
    "retune",
    "aim",
    "options",
    "early",
    "compact",
    "calibrated",
)
RULES = {
    "scope": "second release +40 ms, all starts which reached this decision point",
    "training": "624 and 626, 1 and 0.5 ms, including search and shortlist selection",
    "calibration": "628, 1 and 0.5 ms only",
    "test": "6300000 through 6304799, same seeds at 1, 0.5 and unseen 0.25 ms",
    "features": "90 prior measurements and predictions at release+40 ms, optional 179 encoders/pads up to launch-10 ms",
    "handoff": "thumb correction from release+50 ms to +119 ms, index strike at +120 ms",
    "deltas_mm_s": [0, -1, 1],
    "primary": "0.5 ms, all-three completion with options versus plain, and versus old. Two paired exact tests with Holm correction",
    "mechanism": "ability to leave any common strike, mean number of common strikes, actually selected, misses, invalid, veto and limit counts",
    "stress": "1 and 0.25 ms, nine velocities with the same selected command, never interpreted as certifying a continuous interval",
    "promotion": "no installation, a loss on a matched start remains a counterexample",
}


def labels(h, grid):
    """Shape (starts, preparations, strikes) for the decision to be made last."""
    success = grid[..., 0]
    complete = success.min(-1)
    limit = (grid[..., 1] == 0).any(-1)
    return (
        0.50 * complete
        + 0.25 * success[..., 0]
        + 0.25 * success.mean(-1)
        - limit
        - 2 * (1 - h[..., :2].min(-1))[..., None]
    )


def compact(x):
    """Cheap subset available before the beginning of the thumb pulse."""
    # Wait, 3 mean loads before release, 3 final means within the 40 ms
    # release, first image, then original advice. No fitted old action scores.
    return np.concatenate((x[..., :4], x[..., 19:22], x[..., 69:74]), axis=-1)


def table(x, y, small=False):
    if small:
        return forest(x, y, trees=4, depth=3, leaf=18, seed=6492)
    return forest(x, y, trees=32, depth=6, leaf=8, seed=6492)


def train(data, bank, fixed):
    if tuple(bank) != PROFILES:
        raise ValueError("unexpected profiles")
    x, h, g = data["x"], data["hand"], data["grid"]
    late = data["late"]
    reward = labels(h, g)
    breadth = utility(h, g)
    # Separate heads use the same inputs, architecture, seed and labels.
    # The predictor on the handoff uses no observation taken after it starts.
    full = []
    for i in range(len(bank)):
        full.append(table(np.c_[x, late[:, i]], reward[:, i]))
    return {
        "rules": RULES,
        "train_count": len(x),
        "profiles": list(bank),
        "coefficients": list(bank.values()),
        "fixed_finger": fixed,
        "future": table(x, breadth),
        "early": table(x, reward.reshape(len(x), -1)),
        "late": full,
        "compact": table(compact(x), reward[:, 1:].reshape(len(x), -1), small=True),
    }


def original(x):
    if x.shape != (90,) or not np.isfinite(x).all():
        raise ValueError("incomplete early observation")
    return old(int(x[-16:].argmax()))


def scores(m, x, tiny=False):
    model, features = (m["compact"], compact(x)) if tiny else (m["early"], x)
    return infer(model, features).reshape(len(PROFILES) - int(tiny), 7)


def decide(m, method, x):
    """Return the chosen program and, if already known, the intended strike."""
    if method == "calibrated":
        method = m["selected"]
    if method == "compact":
        i, j = divmod(int(scores(m, x, True).argmax()), 7)
        return i + 1, j
    _, previous = original(x)
    if method == "old":
        return 0, previous
    if method == "raw_pose":
        return PROFILES.index("pose"), N
    if method == "fixed":
        return PROFILES.index("fixed"), m["fixed_finger"]
    if method in ("plain", "pose", "wide", "retune"):
        return PROFILES.index("original" if method == "retune" else method), None
    if method in ("options", "early"):
        i = int(infer(m["future"], x).argmax())
        return i, None if method == "options" else int(scores(m, x)[i].argmax())
    if method == "aim":
        prediction = scores(m, x)
        i, j = divmod(int(prediction.argmax()), 7)
        return i, None
    raise ValueError(method)


def parameters(m, index, x):
    p = original(x)[0] if index == 0 else tuple(m["coefficients"][index])
    if not valid(p):
        raise ValueError("unsafe command envelope")
    return p


def finish(m, index, x, measured):
    if measured.shape != (179,) or not np.isfinite(measured).all():
        raise ValueError("incomplete feedback")
    return int(infer(m["late"][index], np.r_[x, measured]).argmax())


def choices(m, method, data):
    decisions = []
    for k, x in enumerate(data["x"]):
        i, j = decide(m, method, x)
        # Inactive branches cannot feed a decision.
        if j is None:
            j = finish(m, i, x, data["late"][k, i])
        decisions.append((i, j))
    return np.array(decisions, dtype=int)


def calibrate(m, data):
    """Assess simpler and more flexible alternatives without deploying any."""
    candidates = [
        "old",
        "fixed",
        "compact",
        "plain",
        "pose",
        "wide",
        "retune",
        "early",
        "aim",
        "options",
    ]
    stats = {}
    for name in candidates:
        i, j = choices(m, name, data).T
        ix = np.arange(len(i))
        g = data["grid"][ix, i, j]
        h = data["hand"][ix, i]
        values = np.c_[
            g[:, :, 0].min(1),
            g[:, 0, 0],
            h[:, 0] * (1 - h[:, 1]),
            1 - h[:, 0],
            g[:, 0, 1] == 0,
            (g[:, :, 1] == 0).any(-1),
        ].astype(int)
        stats[name] = np.stack([values[data["sub"] == s].sum(0) for s in (1, 2)])
    base = stats["old"]
    approved = [
        k
        for k, v in stats.items()
        if (v[:, :2] >= base[:, :2]).all() and (v[:, 2:] <= base[:, 2:]).all()
    ]
    return {
        "n_cal": len(data["x"]),
        "calibration_fields": [
            "three",
            "nominal",
            "invalid",
            "unknown",
            "limit",
            "any_limit",
        ],
        "calibration": {k: v.tolist() for k, v in stats.items()},
        "eligible": approved,
        "selected": max(approved, key=lambda k: tuple(stats[k].sum(0)[:2])),
    }


def fit(folder):
    practice, cal = (dataset(folder, k) for k in ("practice", "calibration"))
    a, b = set(practice["seed"]), set(cal["seed"])
    assert not a & b and max(a | b) < 6300000
    assert all(set(d["sub"]) == {1, 2} for d in (practice, cal))
    f = json.loads((folder / "preparations.json").read_text())["room"]["fixed_finger"]
    model = train(practice, library(folder), f)
    model.update(calibrate(model, cal))
    text = json.dumps(model, separators=(",", ":"), allow_nan=False) + "\n"
    path = folder / "policy.json"
    if path.exists():
        assert path.read_text() == text
    else:
        path.write_text(text)
    return model


@lru_cache
def frozen(folder):
    m = json.loads((folder / "policy.json").read_text())
    if (
        m["rules"] != RULES
        or tuple(m["profiles"]) != PROFILES
        or m["selected"] not in METHODS[:-1]
    ):
        raise ValueError("unknown study or strategy")
    return m


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    m = fit(args.folder)
    print(m["calibration"], m["selected"])
