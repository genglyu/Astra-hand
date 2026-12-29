"""Train small local trees from paired branches. Each decision reads only the available prefix."""

import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import KFold
from thumb_reseat import MOVES, image, pack
from thumb_reseat_body import SEEDS as BODY_SEEDS
from thumb_reseat_body import TRAIN as BODY_TRAIN
from thumb_reseat_collect import SEEDS, TRAIN
from thumb_timing_data import write_csv


def tree():
    return ExtraTreesRegressor(
        n_estimators=16,
        min_samples_leaf=6,
        max_depth=5,
        random_state=91,
        max_features=1.0,
    )


def load(folder, body):
    blocks = []
    for k in MOVES:
        d = np.load(folder / f"k{k}.npz")
        r = np.genfromtxt(folder / f"k{k}.csv", names=True, delimiter=",").reshape(
            -1, 3
        )
        np.testing.assert_array_equal(r["seed"][:, 0], BODY_SEEDS if body else SEEDS)
        np.testing.assert_array_equal(r["launch"], np.tile(np.arange(3), (len(r), 1)))
        assert (r["move"] == k).all()
        if k == 0:
            early = d["early"]
            initial = d["q"][:, 0]
        else:
            np.testing.assert_array_equal(early, d["early"])
            np.testing.assert_array_equal(initial, d["q"][:, 0])
        blocks.append((d["late"], image(np.load(folder / f"v{k}_90.npy")), r))
    late, v90, result = [np.stack(x, axis=1) for x in zip(*blocks)]
    return early, image(np.load(folder / "v0_19.npy")), late, v90, result


def fit(x, y, n):
    model = tree().fit(x[:n], y[:n])
    pred = model.predict(x)
    for train, test in KFold(4, shuffle=True, random_state=95).split(x[:n]):
        pred[test] = tree().fit(x[train], y[train]).predict(x[test])
    return model, pred


def concat(*args):
    return np.concatenate(args, axis=-1)


def prepare_features(early, first):
    return concat(early, first) if first is not None else early


def interim(prefix, late):
    # Only pressures between t=30 and 89, excluding the 90 and 100 ms windows.
    return concat(prefix, late[..., -8:-2])


def launch_features(prefix, late, second):
    x = concat(prefix, late)
    return concat(x, second) if second is not None else x


def paired(folder, body):
    n = BODY_TRAIN if body else TRAIN
    early, v19, late, v90, result = load(folder, body)
    count = len(result)
    ix = np.arange(count)
    rewards = result["passed"] - (1 - result["safe"])
    models = {}
    plans = {}
    for first in (0, 1):
        prefix = prepare_features(early, v19 if first else None)
        arms = []
        for j, k in enumerate(MOVES):
            actions = []
            values = []
            for second in (0, 1):
                x = launch_features(prefix, late[:, j], v90[:, j] if second else None)
                model, pred = fit(x, rewards[:, j], n)
                models["launch", first, k, second] = model
                a = pred.argmax(axis=1)
                actions.append(a)
                values.append(rewards[ix, j, a] - 0.03 * second)
            models["look", first, k], views = fit(
                interim(prefix, late[:, j]), np.column_stack(values), n
            )
            choose = views.argmax(axis=1)
            arms.append((np.column_stack(actions), np.column_stack(values), choose))
        for strategy in ("never", "always", "request"):
            shots = (
                np.column_stack([z[2] for z in arms])
                if strategy == "request"
                else np.full((count, len(MOVES)), int(strategy == "always"))
            )
            picks = np.stack([z[0] for z in arms], axis=1)[
                ix[:, None], np.arange(len(MOVES)), shots
            ]
            benefit = np.stack([z[1] for z in arms], axis=1)[
                ix[:, None], np.arange(len(MOVES)), shots
            ]
            models["move", first, strategy], pred = fit(prefix, benefit, n)
            plans[first, strategy] = (pred.argmax(axis=1), shots, picks, benefit)
    options = [
        ("still", 0, "always", 0),
        ("preset", 0, "always", int(plans[0, "always"][3][:n].mean(0).argmax())),
        ("touch", 0, "never", None),
        ("after", 0, "always", None),
        ("before", 1, "never", None),
        ("both", 1, "always", None),
        ("request", 0, "request", None),
        ("before_request", 1, "request", None),
    ]
    options.extend(
        [
            ("still_early", 1, "never", 0),
            (
                "preset_early",
                1,
                "never",
                int(plans[1, "never"][3][:n].mean(0).argmax()),
            ),
            ("still_request", 0, "request", 0),
            (
                "preset_request",
                0,
                "request",
                int(plans[0, "request"][3][:n].mean(0).argmax()),
            ),
        ]
    )
    rows = []
    for name, first, strategy, force in options:
        move, shots, picks, _ = plans[first, strategy]
        for i in range(n, count):
            j = move[i] if force is None else force
            r = result[i, j, picks[i, j]]
            rows.append(
                {
                    "seed": int(r["seed"]),
                    "set": "body" if body else "repeat" if i < n + 160 else "fresh",
                    "policy": name,
                    "first": first,
                    "second": shots[i, j],
                    **{
                        f: int(r[f])
                        if f
                        in [
                            "move",
                            "launch",
                            "passed",
                            "safe",
                            "turn",
                            "solo",
                            "stable",
                            "support_ms",
                        ]
                        else round(r[f], 6)
                        for f in r.dtype.names
                        if f != "seed"
                    },
                    "possible": int(result["passed"][i].max()),
                    "still_possible": int(result["passed"][i, 0].max()),
                }
            )
    return rows, models


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    rows, models = paired(folder, "--body" in sys.argv)
    np.savez_compressed(folder / "policy.npz", **pack(models))
    write_csv(folder / "policies.csv", rows)
    for split in dict.fromkeys(r["set"] for r in rows):
        for name in dict.fromkeys(r["policy"] for r in rows):
            z = [r for r in rows if r["set"] == split and r["policy"] == name]
            print(
                split,
                name,
                *[
                    sum(r[f] for r in z)
                    for f in (
                        "passed",
                        "safe",
                        "first",
                        "second",
                        "possible",
                        "still_possible",
                    )
                ],
                np.bincount([MOVES.index(r["move"]) for r in z], minlength=len(MOVES)),
            )
