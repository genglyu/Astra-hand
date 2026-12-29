"""Train small joint-only and selective vision rules. No test set access."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.tree import DecisionTreeClassifier


def data(folder):
    from thumb_attention_data import cases

    with (folder / "dev.csv").open() as f:
        d = list(csv.DictReader(f))
    assert [(r["group"], int(r["seed"]), int(r["substeps"])) for r in d] == list(
        cases(1200000, 480)
    )
    x = np.array(
        [[r[f"s{j}_{t}"] for t in range(310, 351, 10) for j in range(5)] for r in d],
        dtype=int,
    )
    a, b, c = np.array(
        [[r[k] for k in ("pass1", "pass3", "passC")] for r in d], dtype=int
    ).T
    return x, a, b, c


def train(folder):
    x, a, b, c = data(folder)
    n = 320 * 6
    # Cover every train example on which seeing the pen rescues action 1.
    # Sum an extra 0.5 mrad across the window on each side for noise.
    loss = c > a
    candidates = []
    for width in range(1, 6):
        for joint in range(5):
            z = x[:, joint::5][:, -width:].sum(axis=1)
            needed = z[:n][loss[:n]]
            low, high = int(needed.min()) - 500, int(needed.max()) + 500
            skip = (z < low) | (z > high)
            if not (skip[n:] & loss[n:]).any():
                candidates.append((int(skip[n:].sum()), -width, joint, low, high))
    count, neg, joint, low, high = max(candidates)
    print("guard", count, "/ 960 skips, 0 lost")
    # Local empirical risk. Each leaf chooses action 1 or defers to C.
    tree = DecisionTreeClassifier(max_depth=2, min_samples_leaf=25, random_state=10)
    tree.fit(x[:n], loss[:n])

    def compact(i):
        t = tree.tree_
        if t.children_left[i] == -1:
            return (
                "C"
                if tree.predict_proba(x[:n][tree.apply(x[:n]) == i][:1])[0, 1] > 0.03
                else 1
            )
        left, right = compact(t.children_left[i]), compact(t.children_right[i])
        return (
            left
            if left == right
            else [int(t.feature[i]), int(t.threshold[i]), left, right]
        )

    # Fit a single comparison using only informative action pairs.
    stump = DecisionTreeClassifier(max_depth=1, min_samples_leaf=14, random_state=10)
    stump.fit(x[:n], b[:n] > a[:n], sample_weight=np.abs(b[:n] - a[:n]))
    t = stump.tree_
    return {
        "guard": [joint, -neg * 10, low, high],
        "sparse": compact(0),
        "joint": [
            int(t.feature[0]),
            int(t.threshold[0]),
            *[int(stump.classes_[v.argmax()]) * 2 + 1 for v in t.value[1:]],
        ],
    }


def band(folder, guard):
    """Second experiment. Inside the guard band, learn where to choose #3 directly."""
    x, _, b, c = data(folder)
    axis, width, low, high = guard
    z = x[:, axis::5][:, -(width // 10) :].sum(axis=1)
    scores = []
    for left in range(low, high + 1, 100):
        for right in range(left, high + 1, 100):
            use = (left <= z) & (z <= right)
            gain = ((b - c) * use).reshape(-1, 6)
            if (gain.sum(axis=0) < 0).any() or (
                gain[:320].sum() < 0 or gain[320:].sum() < 0
            ):
                continue
            if (gain < 0).sum() > 3:
                continue
            scores.append((int(use.sum()), int(gain.sum()), left, right))
    return list(max(scores)[2:])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    obj = train(args.folder)
    obj["band"] = band(args.folder, obj["guard"])
    args.out.write_text(json.dumps(obj, indent=2) + "\n")
