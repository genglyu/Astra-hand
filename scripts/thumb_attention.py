"""Small local policies. The only inputs are quantized joint samples and requested RGB."""

import json
from functools import lru_cache
from pathlib import Path

from thumb_once import choose, features, load

POLICY = Path(__file__).resolve().parents[1] / "controls/thumb_attention.json"


@lru_cache
def rules():
    return json.loads(POLICY.read_text()), load()[1]["C"]


def decide(policy, x):
    if policy == "C":
        return "C"
    if isinstance(policy, int):
        return policy
    rule = rules()[0][policy]
    if policy in ("guard", "band"):
        axis, width, low, high = rules()[0]["guard"]
        total = sum(x[axis::5][-(width // 10) :])
        if policy == "band" and rule[0] <= total <= rule[1]:
            return 3
        return "C" if low <= total <= high else 1
    while isinstance(rule, list):
        col, threshold, left, right = rule
        rule = left if x[col] <= threshold else right
    return rule


class Local:
    def __init__(self, policy):
        self.policy = policy
        self.sums = [0] * 25
        self.action = 1
        self.request = None

    def sample(self, ms, enc):
        if 301 <= ms <= 350:
            start = (ms - 301) // 10 * 5
            for i in range(5):
                self.sums[start + i] += int(enc[i])
        if ms == 350:
            self.request = decide(self.policy, self.sums)
            return self.request == "C"
        return False

    def update(self, ms, image):
        if ms == 360:
            if self.request == "C":
                self.action = (
                    choose(rules()[1], features(image)) if image is not None else 0
                )
            else:
                self.action = self.request
        return self.action
