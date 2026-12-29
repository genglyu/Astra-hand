"""Local decision trees with three sensor deadlines. No simulator or fitting imports."""

import numpy as np

MOVES = (0, 47, 38, 8, 4, 65)


def image(x):
    x = x.copy()
    if not np.isfinite(x).all():
        raise ValueError("missing RGB estimate")
    if x.shape[-1] == 4:
        x[..., 2] = (x[..., 2] + 90) % 180 - 90
    return x


def pack(models):
    out = {}
    for key, model in models.items():
        if key[0] == "move" and key[2] != "request":
            continue
        trees = []
        for est in model.estimators_:
            t = est.tree_
            trees.append(
                np.c_[
                    t.children_left,
                    t.children_right,
                    t.feature,
                    t.threshold,
                    t.value[:, :, 0],
                ]
            )
        size = max(map(len, trees))
        out["_".join(map(str, key))] = np.stack(
            [np.pad(x, ((0, size - len(x)), (0, 0))) for x in trees]
        )
    return out


def vote(forest, x):
    x = x.astype(np.float32)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite feature")
    value = np.zeros(forest.shape[2] - 4)
    for tree in forest:
        node = tree[0]
        while node[0] >= 0:
            left, right, axis, cut = node[:4]
            node = tree[int(left if x[int(axis)] <= cut else right)]
        value += node[4:]
    return int(value.argmax())


class Local:
    def __init__(self, weights, first, fixed=None):
        self.fixed = fixed
        self.weights = weights
        self.first = first

    def move(self, early, photo):
        assert (photo is not None) == bool(self.first)
        self.prefix = np.r_[early, image(photo)] if self.first else early
        self.k = MOVES[vote(self.weights[f"move_{self.first}_request"], self.prefix)]
        if self.fixed is not None:
            self.k = self.fixed
        return self.k

    def look(self, force):
        means = force[30:90].reshape(6, 10).mean(1)
        self.second = vote(
            self.weights[f"look_{self.first}_{self.k}"], np.r_[self.prefix, means]
        )
        return self.second

    def launch(self, late, photo):
        assert (photo is not None) == bool(self.second)
        x = (
            np.r_[self.prefix, late, image(photo)]
            if self.second
            else np.r_[self.prefix, late]
        )
        return vote(self.weights[f"launch_{self.first}_{self.k}_{self.second}"], x)
