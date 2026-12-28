"""Screen stage-toss populations for sensitivity to small initial displacements."""

import argparse
from time import monotonic

import numpy as np
from stage_robust import PRIORS, batch, commands, samples
from stage_train import DUR, Lab
from tricks import CACHE


def select(kind, seed, n, jobs):
    tic = monotonic()
    z = dict(np.load(CACHE / (PRIORS[kind] + ".npz")))
    soft = np.load(CACHE / f"soft_{kind}70521.npz")["p"]
    p = np.vstack(
        [soft, np.column_stack([z["params"], np.zeros((len(z["params"]), 16))])]
    )
    lab = Lab(kind, jobs)
    try:
        x = samples(lab, z, n + 59, seed)
        for j, k, cap in [(1, 8, 48), (9, 26, 14), (35, 24, 7), (59, n, 4)]:
            ids = np.r_[0, j : j + k]
            v = batch(kind, lab, p, x[ids], DUR + 180)
            good = v[:, :, 1]
            grade = (
                good[:, 1:].mean(1) + 0.34 * good[:, 0] - 0.034 * v[:, 1:, 0].mean(1)
            )
            grade -= 0.005 * np.maximum(v[:, 0, 8] - 8.0, 0.0)
            order = np.argsort(-grade)[:cap]
            print(
                kind,
                k,
                round(monotonic() - tic, 2),
                good[order, 1:].sum(1)[:4],
                v[order[0], 0].round(3),
                flush=True,
            )
            p = p[order]
        mv = commands(kind, p)
        ctrl = np.concatenate([mv, np.repeat(mv[:, [-1]], 180, axis=1)], axis=1)
        np.savez_compressed(
            CACHE / f"screen_{kind}{seed}.npz",
            q=z["q"],
            p=p,
            pre=z["ctrl"][:170],
            ctrl=ctrl,
            stats=v[order],
        )
    finally:
        lab.pool.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("kinds", choices=list(PRIORS), nargs="+")
    for k, v in {"n": 96, "jobs": 8, "seed": 92952}.items():
        ap.add_argument("--" + k, default=v, type=type(v))
    opt = ap.parse_args()
    for k in opt.kinds:
        select(k, opt.seed, opt.n, opt.jobs)
