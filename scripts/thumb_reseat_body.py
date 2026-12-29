"""Pre-aim the head before the loose start. Sample raw head images and simulated pads."""

import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from thumb_inspect_chain import simulate
from thumb_inspect_eye import Eye
from thumb_reseat import MOVES
from thumb_reseat_data import LABELS, motion
from thumb_timing_data import write_csv

TRAIN = 128
TEST = 64
SEEDS = [*range(5700000, 5700000 + TRAIN), *range(5400001, 5400001 + TEST)]


class Prepare:
    def __init__(self, seed, k, a):
        self.commands = motion(k, a)
        self.seed = seed
        self.noise = np.random.default_rng([722, seed]).normal(0, 0.0015, 110)
        self.photos = []

    def read(self, t, q, pad):
        if t in (19, 90):
            self.photos.append(q.copy())
        if t == 110:
            f = np.r_[0.0, np.round(np.maximum(0, pad[:109, 0] + self.noise[:109]), 3)]
            self.early = np.r_[
                f[4:20].max(), np.argmax(f[4:20]), f[10:30].mean(), f[20:30].mean()
            ]
            self.late = np.r_[
                f[40:91].mean(),
                f[40:91].std(),
                self.early[:2],
                f[30:110].reshape(8, 10).mean(1),
            ]

    def audit(self, q, pivot, v, load, peak, over, torque):
        y = q[110, 23] * 1000
        return {
            "y_mm": y,
            "rel_mm": y - pivot[110, 1] * 1000,
            "vy": (q[110, 23] - q[109, 23]) * 1e6,
            "support_ms": int((load[30:110, 0] > 0.005).sum()),
            "peak_n": load[30:110, 0].max(),
            "travel_mrad": 1000 * abs(np.diff(q[30:111, :5], axis=0)).sum(),
            "speed": peak,
            "range": over,
            "torque": torque,
        }


def case(job):
    seed, k = job
    first = None
    rows = []
    for a in range(3):
        prep = Prepare(seed, k, a)
        r, _ = simulate(("mix", seed, 0), preparation=prep)
        row = {
            "seed": seed,
            "move": k,
            "launch": a,
            **{
                f: r[f]
                for f in (
                    *LABELS,
                    "y_mm",
                    "rel_mm",
                    "vy",
                    "support_ms",
                    "peak_n",
                    "travel_mrad",
                    "speed",
                    "range",
                    "torque",
                )
            },
        }
        row["warning_ms"] = r.get("warning_ms", 0)
        row["safe"] = int(
            row["safe"] and r["speed"] <= 1 and r["range"] <= 1e-6 and r["torque"] <= 1
        )
        row["passed"] *= row["safe"]
        rows.append(row)
        if a:
            np.testing.assert_array_equal(prep.photos, first.photos)
            np.testing.assert_array_equal(prep.late, first.late)
        else:
            first = prep
    return rows, prep.early, prep.late, prep.photos


@lru_cache
def eye():
    return Eye()


def photo(job):
    seed, q, t = job
    rgb = eye().frame(q, 0, [1981, seed, t])
    r, g, b = np.moveaxis(rgb.astype(np.int16), -1, 0)
    y, x = np.where((r - g > 70) & (g - b > 12))
    if len(x) < 100:
        return np.zeros(5)
    return np.array(
        [
            x.mean(),
            y.mean(),
            np.mean((x - x.mean()) * (y - y.mean())) / x.var(),
            x.std(),
            len(x),
        ]
    )


def collect(folder):
    folder.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(18) as pool:
        for k in MOVES:
            result = list(pool.map(case, [(s, k) for s in SEEDS]))
            rows, x, y, q = zip(*result)
            write_csv(folder / f"k{k}.csv", [r for trial in rows for r in trial])
            np.savez_compressed(folder / f"k{k}.npz", early=x, late=y, q=q)
            print(k, "done", flush=True)
    with ProcessPoolExecutor(3) as pool:
        for k in MOVES:
            q = np.load(folder / f"k{k}.npz")["q"]
            for t in (19, 90) if k == 0 else (90,):
                np.save(
                    folder / f"v{k}_{t}.npy",
                    list(
                        pool.map(
                            photo,
                            [
                                (s, z[int(t == 90)], t)
                                for s, z in zip(SEEDS, q, strict=True)
                            ],
                        )
                    ),
                )


if __name__ == "__main__":
    collect(Path(sys.argv[1]))
