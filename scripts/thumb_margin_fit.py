"""Fit only on practice and calibration. Produce an inert data artifact."""

import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from thumb_margin import estimate, features


def labels(outcomes):
    y = outcomes.astype(bool)
    return np.column_stack(
        [
            y[:, i].all(1)
            for i in ([0], [0, 1, 2], [0, 1, 3], [0, 2, 4], [0, 1, 2, 3, 4])
        ]
    ).astype(int)


def dataset(folder, tag):
    raw = np.genfromtxt(
        folder / f"{tag}.csv", delimiter=",", names=True, dtype=None, encoding="utf8"
    ).reshape(-1, 5)
    assert np.all(raw["urad"] == [0, -200, 200, -600, 600])
    assert np.all(raw["seed"] == raw["seed"][:, :1]) and len(
        np.unique(raw["seed"])
    ) == len(raw)
    with np.load(folder / f"{tag}.npz") as data:
        x = data["x"]
        rgb = data["rgb"]
    assert len(x) == len(raw) == len(rgb)
    return raw[:, 0], x, rgb, labels(raw["passed"])


def train(folder):
    weights = {}
    for sub in (1, 2):
        _, x, v, y = dataset(folder, f"train_{sub}")
        _, u, w, z = dataset(folder, f"cal_{sub}")
        for name, use in [("local", False), ("rgb", True)]:
            key = f"s{sub}_{name}"
            train_x = features(x, v if use else None)
            cal_x = features(u, w if use else None)
            model = ExtraTreesRegressor(
                n_estimators=16,
                max_depth=4,
                min_samples_leaf=10,
                max_features=1.0,
                random_state=731,
            ).fit(train_x, y)
            forest = []
            for est in model.estimators_:
                t = est.tree_
                data = np.c_[
                    t.children_left,
                    t.children_right,
                    t.feature,
                    t.threshold,
                    t.value[:, :, 0],
                ]
                forest.append(np.pad(data, ((0, 31 - len(data)), (0, 0))))
            weights[key] = np.stack(forest)
            p = estimate(weights, key, cal_x)
            np.testing.assert_allclose(p, model.predict(cal_x), atol=1e-12)
            # Maximum coverage on a fixed threshold grid under a 10% empirical miss budget.
            bound = 2.0
            for value in (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95):
                mask = p[:, 1] >= value
                if mask.sum() >= 12 and z[mask, 1].mean() >= 0.90:
                    bound = value
                    break
            weights[key + "_threshold"] = np.array(bound)
            mask = p[:, 1] >= bound
            print(key, bound, int(mask.sum()), z[mask, 1].sum(), z.sum(0))
    return weights


if __name__ == "__main__":
    np.savez_compressed(sys.argv[2], **train(Path(sys.argv[1])))
