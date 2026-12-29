"""Shadow decisions at 109 ms, then challenge the untested interior of the inferred margin."""

import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from thumb_margin import TARGETS, decide, estimate, features
from thumb_margin_data import cases
from thumb_reseat_data import Sense, motion, reference, trial
from thumb_timing_data import visual, write_csv


@lru_cache
def model(folder):
    with np.load(folder / "policy.npz", allow_pickle=False) as data:
        return dict(data)


class Observe(Sense):
    def __init__(self, folder, case, sub):
        seed, group, mode = case
        super().__init__(
            seed, mode, reference(0), stress="start" if group == "mix" else "normal"
        )
        self.weights = model(folder)
        self.sub = sub
        self.predictions = []

    def __call__(self, t, m, d):
        super().__call__(t, m, d)
        if t == 90:
            self.rgb = np.array(visual(d.qpos.copy(), self.seed + 8100000), float)
            self.rgb[2] = (self.rgb[2] + 90) % 180 - 90
        if t == 109:
            e = self.estimate
            x = np.r_[e.pre(), e.force[30:110].reshape(8, 10).mean(1)]
            for variant, v in [("local", None), ("rgb", self.rgb)]:
                key = f"s{self.sub}_{variant}"
                inputs = features(x, v)
                p = estimate(self.weights, key, inputs)
                self.predictions.append(
                    {
                        "seed": self.seed,
                        "sub": self.sub,
                        "variant": variant,
                        "decision": decide(self.weights, key, inputs, self.sub),
                        **dict(zip(TARGETS, p, strict=True)),
                    }
                )


def verify(job):
    folder, case, sub = job
    seed, group, _ = case
    sensor = Observe(folder, case, sub)
    r = trial(("refined", group, seed, sub, -1), targets=motion(0, 0), servo=sensor)
    for item in sensor.predictions:
        item["passed"] = r["passed"]
    return sensor.predictions


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    with ProcessPoolExecutor(3) as pool:
        jobs = [(folder, c, b) for b in (1, 2) for c in cases("test")]
        write_csv(
            folder / "online.csv", [x for pair in pool.map(verify, jobs) for x in pair]
        )
