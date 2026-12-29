"""Causal one-frame timing policy. All inputs are encoder samples or requested pixels."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from thumb_once import features

TIMES = (160, 200, 240, 280, 310, 330, 350, 360)
ACTIONS = (1, 3, 104, 112)
DECISION = 370
MODEL = Path(__file__).resolve().parents[1] / "controls/thumb_timing.npz"


def history(q, t):
    """Batch by time by joint. No reads beyond t, even when a suffix is supplied."""

    def mean(end):
        return q[:, end - 19 : end + 1].mean(axis=1)

    return np.column_stack(
        (mean(100), mean(160), mean(t), mean(t) - mean(t - 20))
    ).astype(np.float32)


def image_input(obs):
    # Undirected orientation, including around the 180 degree wrap.
    x, y, axis, size = np.asarray(obs, dtype=float).T
    angle = np.radians(2 * axis)
    return np.nan_to_num(
        np.column_stack((x, y, np.cos(angle), np.sin(angle), size)), nan=-999
    ).astype(np.float32)


def evaluate(tree, x):
    index = 0
    while True:
        node = tree[index]
        if node[0] < 0:
            return node[4:]
        index = int(node[2] if x[int(node[0])] <= node[1] else node[3])


@lru_cache
def load_policy():
    with np.load(MODEL, allow_pickle=False) as f:
        return dict(f)


def look(m, slot, prefix):
    return evaluate(m[f"gate{slot}"], prefix)[0] > 0


def pick(m, slot, encoder, image=None):
    if slot < 0 or image is None:
        slot = -1
        x = encoder
    else:
        x = image if m["vision_only"] else np.r_[image, encoder]
    bank = m[f"pick{slot}"]
    score = sum(evaluate(bank[i:], x) for i in m[f"roots{slot}"])
    return ACTIONS[int(np.argmax(score))]


class Timed:
    def __init__(self, m=None, force=None):
        self.model = m if m is not None else load_policy()
        self.force = force
        self.encoder = np.zeros((DECISION + 1, 13), dtype=np.int32)
        self.slot = -1
        self.obs = None
        self.action = 1

    def sample(self, t, enc):
        if t <= DECISION:
            self.encoder[t] = enc[:13]
        if self.slot < 0 and t in TIMES:
            i = TIMES.index(t)
            if self.force == t or (
                self.force is None
                and look(self.model, i, history(self.encoder[None], t)[0])
            ):
                self.slot = i
                return True
        return False

    def update(self, t, image):
        if image is not None:
            if self.slot < 0 or t != TIMES[self.slot] + 10:
                raise ValueError("incorrect exposure time")
            x = features(image)
            if x is not None:
                self.obs = image_input([x])[0]
        if t == DECISION:
            self.action = pick(
                self.model, self.slot, history(self.encoder[None], t)[0], self.obs
            )
        return self.action
