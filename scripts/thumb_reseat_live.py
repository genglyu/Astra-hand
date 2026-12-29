"""Check the two visual request policies online against the paired branch table."""

import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from thumb_attention_stats import read
from thumb_inspect_chain import simulate
from thumb_reseat import Local
from thumb_reseat_body import Prepare, photo
from thumb_reseat_data import MODES, Sense, motion, reference, trial
from thumb_timing_data import visual, write_csv


@lru_cache
def weights(folder):
    with np.load(folder / "policy.npz", allow_pickle=False) as f:
        return dict(f)


class Wrist:
    def __init__(self, seed, local):
        self.seed = seed
        self.local = local
        self.k = self.a = 0
        self.sensor = Sense(seed, MODES[seed % 4], reference(0), stress="start")
        self.v1 = self.v2 = None

    def __call__(self, t, q):
        e = self.sensor.estimate
        f = e.force
        s = 6200000 + (self.seed - 5100000) * 10
        if t == 19 and self.local.first:
            self.v1 = np.array(visual(q, s), float)
        if t == 29:
            x = np.r_[
                f[4:20].max(),
                np.argmax(f[4:20]),
                f[10:30].mean(),
                f[20:30].mean(),
                e.delta[:30, :13].mean(0),
            ]
            self.k = self.local.move(x, self.v1)
            self.sensor.estimate.ref = reference(self.k)
        if t == 89:
            self.local.look(f)
        if t == 90 and self.local.second:
            self.v2 = np.array(visual(q, s + 1), float)
        if t == 109:
            y = np.r_[e.pre(), f[30:110].reshape(8, 10).mean(1)]
            self.a = self.local.launch(y, self.v2)
        return motion(self.k, self.a)[t]


class BodyLive(Prepare):
    def __init__(self, seed, local):
        super().__init__(seed, 0, 0)
        self.commands = self.commands.copy()
        self.local = local
        self.v1 = self.v2 = None

    def read(self, t, q, pad):
        if t == 19 and self.local.first:
            self.v1 = photo((self.seed, q, t))
        if t in (29, 89, 109):
            f = np.r_[0.0, np.round(np.maximum(0, pad[:t, 0] + self.noise[:t]), 3)]
        if t == 29:
            self.early = np.r_[
                f[4:20].max(), np.argmax(f[4:20]), f[10:30].mean(), f[20:30].mean()
            ]
            self.k = self.local.move(self.early, self.v1)
            self.commands[30:] = motion(self.k, 0)[30:]
        if t == 89:
            self.local.look(f)
        if t == 90 and self.local.second:
            self.v2 = photo((self.seed, q, t))
        if t == 109:
            late = np.r_[
                f[40:91].mean(),
                f[40:91].std(),
                self.early[:2],
                f[30:110].reshape(8, 10).mean(1),
            ]
            self.a = self.local.launch(late, self.v2)
            self.commands[110:] = motion(self.k, self.a)[110:]


def verify(job):
    folder, old, sub = job
    seed = int(old["seed"])
    first = int(old["policy"] == "before_request")
    fixed = {"still_request": 0, "preset_request": 47}.get(old["policy"])
    local = Local(weights(folder), first, fixed)
    if old["set"] == "body":
        assert sub == 1
        hand = BodyLive(seed, local)
        r, _ = simulate(("mix", seed, 0), preparation=hand)
        r["safe"] = int(
            r["safe"] and r["speed"] <= 1 and r["range"] <= 1e-6 and r["torque"] <= 1
        )
        r["passed"] *= r["safe"]
    else:
        hand = Wrist(seed, local)
        r = trial(("refined", "mix", seed, sub, -1), servo=hand.sensor, driver=hand)
    row = {
        "seed": seed,
        "set": old["set"],
        "policy": old["policy"],
        "first": first,
        "second": local.second,
        "move": hand.k,
        "launch": hand.a,
        **{k: r[k] for k in ["safe", "turn", "solo", "stable", "passed"]},
    }
    if sub == 1:
        assert all(str(v) == old[k] for k, v in row.items()), (row, old)
    return row


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    sub = 2 if "--half" in sys.argv else 1
    jobs = [
        (folder, r, sub)
        for r in read(folder / "policies.csv")
        if (
            r["policy"] in ("request", "before_request")
            or (sub == 2 and r["policy"] in ("still_request", "preset_request"))
        )
        and (sub == 1 or r["set"] == "fresh")
    ]
    with ProcessPoolExecutor(3) as pool:
        rows = list(pool.map(verify, jobs))
    write_csv(folder / ("live.csv" if sub == 1 else "half.csv"), rows)
