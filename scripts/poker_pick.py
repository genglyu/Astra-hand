"""Check sustained concealment on the full hold before comparing tracking errors."""

import argparse
from pathlib import Path

import numpy as np
from poker_hold import extend, source
from poker_play import occlusion
from poker_robust import CACHE, Lab, start
from poker_selection import batch


def evaluate(path, n, jobs):
    a = source(path)
    lab = Lab(a, jobs)
    with np.load(path) as f:
        first = 2 * len(f["prefix"])
        items = f["items"][:n]
    try:
        x = lab.advance(start(a, np.zeros((1, 2))), a["cmd"][: first // 2])[0]
        result = []
        for j in range(0, len(items), jobs * 2):
            u = items[j : j + jobs * 2]
            u = np.concatenate(
                [u, np.repeat(u[:, [-1]], 940 - first // 2 - len(u[0]), axis=1)], axis=1
            )
            s, r = lab.roll(x, u)
            sc = batch(a, s, r, first)
            z = s[:, 3::4, 1:37]
            edge, depth = occlusion(z, a["eye"], a["size"])
            cut = (
                np.maximum(
                    0,
                    np.where(
                        (edge <= 0) | (depth < 0), np.arange(1, z.shape[1] + 1), 0
                    ).max(1),
                )
                + first
            )
            score = (
                6.0 * (1.0 - sc[:, 0])
                + 0.014 * (cut - 500)
                + 0.1 * sc[:, 5]
                + 0.6 * sc[:, 6]
                + 0.014 * sc[:, 10]
                - 0.27 * np.minimum(sc[:, 2], 2.0)
                - 0.055 * np.minimum(sc[:, 3], 5.0)
            )
            result.append(np.column_stack([score, cut, sc]))
        sc = np.vstack(result)
        ids = np.argsort(sc[:, 0])
        for i in ids[:5]:
            print(path.stem, i, *sc[i].round(3), flush=True)
        name = CACHE / f"short{path.stem[4:]}.npz"
        np.savez_compressed(
            name,
            **{**a, "cmd": extend(source(path, ids[0])["cmd"], 940)},
            ids=ids,
            measure=sc,
        )
    finally:
        lab.lab.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--n", type=int, default=64)
    p.add_argument("--jobs", type=int, default=11)
    opt = p.parse_args()
    for path in opt.paths:
        evaluate(path, opt.n, opt.jobs)
