"""Collect the post-adjustment image once per movement and the early image once per seed."""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from thumb_reseat_data import sample
from thumb_timing_data import visual, write_csv

BASE = 5100000
TRAIN = 288
TEST = 160
SEEDS = [*range(BASE, BASE + TRAIN + TEST), *range(5600000, 5600000 + TEST)]


def case(job):
    s, k = job
    q0 = y0 = None
    results = []
    for a in (0, 1, 2):
        r, x, y, q = sample((s, k, a))
        if a:
            np.testing.assert_array_equal(q, q0)
            np.testing.assert_array_equal(y, y0)
            assert r["y_mm"] == results[0]["y_mm"]
        else:
            q0, y0 = q, y
        results.append(r)
    return results, x, y, q


def images(job):
    s, q, t = job
    return visual(q, 6200000 + (s - BASE) * 10 + int(t > 19))


def gather(folder, moves):
    with ProcessPoolExecutor(6) as pool:
        for k in moves:
            data = list(pool.map(case, [(s, k) for s in SEEDS]))
            rows, x, y, q = zip(*data)
            np.savez_compressed(folder / f"k{k}.npz", early=x, late=y, q=q)
            write_csv(folder / f"k{k}.csv", [r for tri in rows for r in tri])
            print(k, "done", flush=True)
    with ProcessPoolExecutor(3) as pool:
        for k in moves:
            q = np.load(folder / f"k{k}.npz")["q"]
            for t in (19, 90) if k == 0 else (90,):
                shots = list(
                    pool.map(
                        images,
                        [
                            (s, z[int(t == 90)], t)
                            for s, z in zip(SEEDS, q, strict=True)
                        ],
                    )
                )
                np.save(folder / f"v{k}_{t}.npy", np.asarray(shots, float))
            print(k, "photos", flush=True)


if __name__ == "__main__":
    gather(Path(sys.argv[1]), list(map(int, sys.argv[2:])))
