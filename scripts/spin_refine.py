"""Factor the multi-start orbit search into feasible motion and motion cost.
Reuse a common validation bank for both weights. Nothing is frozen by finger identity.
"""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
from spin import CACHE, GROUPS, SCALE, cycle, digits, placement
from spin_train import COL_NAMES, START, Lab, effort


def rank(v, penalty):
    base = np.minimum(1.65, v[:, :, 10])
    error = np.minimum(1.0, np.abs(v[:, :, 2] - np.rint(np.median(v[:, :, 2]))))
    error = np.minimum(1.0, np.abs(v[:, :, 2] - np.rint(v[:, :, 2])))
    # Additional margin against winding around a nearly vertical projection.
    actual = v[:, :, 0]
    charge = effort(v)
    measure = (
        0.63 * np.minimum(actual, 3.4)
        + 0.16 * base
        + 0.18 * error
        + 0.95 * (1.0 - v[:, :, 1])
    )
    measure += penalty * np.maximum(0.12, np.minimum(charge, 2.0))
    return (
        0.73 * measure.mean(1)
        + 0.17 * np.percentile(measure, 80, axis=1)
        + 0.10 * measure[:, 0]
    )


def warm(g, directory, files):
    pts = [np.load(START)["p"][g]]
    for fi in files:
        path = directory / fi
        if not path.exists():
            continue
        with np.load(path) as lib:
            if "p" in lib:
                pts.extend(lib["p"][:5])
    return np.unique(np.array(pts), axis=0)


def prepare(g, starts):
    grip = placement(g)[1]
    pts = []
    for p in starts:
        pts.append(p)
        # Sparsity path with every possible single digit removed, plus thresholded groups.
        for block in GROUPS:
            trial = p.copy()
            trial[1:, block] = 0
            pts.append(trial)
            trial = trial.copy()
            trial[0, block] = grip[block]
            pts.append(trial)
        for threshold in [0.04, 0.10, 0.2]:
            trial = p.copy()
            for sl in GROUPS:
                if abs(p[1:, sl]).max() < threshold:
                    trial[1:, sl] = 0
                    trial[0, sl] = grip[sl]
            pts.append(trial)
    return np.unique(pts, axis=0)


def propose(g, parents, amp, rng, size):
    pts = list(parents)
    rest = placement(g)[1]
    while len(pts) < size:
        p = parents[len(pts) % len(parents)].copy()
        bias = np.abs(p[1:]).max(0)
        live = np.where(bias > 1e-9)[0]
        if not len(live):
            live = np.arange(22)
        sl = GROUPS[rng.integers(5)]
        mix = rng.uniform()
        if mix < 0.12:
            if rng.random() < 0.45:
                sl = rng.choice(live)
            p[1:, sl] = 0
            if rng.random() < 0.5:
                p[0, sl] = rest[sl]
        elif mix < 0.22:
            sl = rng.choice(live)
            p[1:, sl] *= rng.uniform(0.62, 0.98)
        elif mix < 0.30:
            # A zeroed block may come back anywhere, at any time.
            p[:, sl] += (
                rng.normal(size=p[:, sl].shape)
                * SCALE[sl]
                * rng.choice([0.01, 0.08, 0.35, 0.8])
            )
        elif mix < 0.35:
            p = (p + parents[rng.integers(len(parents))]) * 0.5
        else:
            if rng.uniform() < 0.13:
                live = np.arange(22)
            n = rng.choice([1, 1, 2, 4, len(live)])
            keys = rng.choice(live, min(n, len(live)), replace=False)
            v = (
                rng.normal(size=(5, len(keys)))
                * SCALE[keys]
                * amp
                * rng.choice([0.007, 0.015, 0.032, 0.062, 0.125, 0.25])
            )
            if rng.random() < 0.15:
                v[1:] = 0.0
            if rng.random() < 0.28:
                p[1:, keys] *= rng.uniform(0.958, 1.0)
            p[:, keys] += v
        pts.append(p)
    return np.array(pts)


def choose(lab, g, allp, scenes, n, penalty, num=4):
    v = lab.batch(g, allp, scenes, n)
    order = rank(v, penalty).argsort()
    _, first = np.unique(allp[order], axis=0, return_index=True)
    order = order[np.sort(first)[:num]]
    return allp[order], v[order]


def run(lab, g, src, opt):
    seed = opt.seed + g * 13253
    rng = np.random.default_rng(seed)
    tic = monotonic()
    out = opt.out
    poses = prepare(g, src)
    vals = lab.batch(g, poses, lab.start(g, 4, seed), 4)
    indices = np.unique(
        np.r_[rank(vals, 0.0).argsort()[:14], rank(vals, 0.92).argsort()[:14]]
    )
    poses = poses[indices]
    scene = lab.start(g, 16, seed + 8215)
    val = lab.batch(g, poses, scene, 7)
    np.savez_compressed(out / f"warm{g}.npz", p=poses, stats=val, columns=COL_NAMES)
    for penalty in opt.penalties:
        rng = np.random.default_rng(seed + 1643)
        elite = poses[rank(val, penalty).argsort()[:4]]
        history = list(elite)
        path = out / f"{g}_{penalty:g}.npz"
        for step in range(opt.rounds):
            frac = step / opt.rounds
            n, k = (3, 5) if frac < 0.30 else ((5, 6) if frac < 0.68 else (7, 7))
            p = propose(g, elite, 1.0 - frac * 0.7, rng, opt.pop)
            elite, mat = choose(
                lab, g, p, lab.start(g, k, seed + step + 7512), n, penalty
            )
            history.append(elite[0])
            if (step + 1) % 10 == 0:
                # Keep the most reliable profile in a held-out screening bank.
                tested = np.unique(
                    np.array(history[-10:] + list(elite) + [history[0]]), axis=0
                )
                elite, mat = choose(lab, g, tested, scene, 8, penalty)
                history[0] = elite[0]
            if step % 10 == 9 or step == 0:
                print(
                    g,
                    penalty,
                    step,
                    round(monotonic() - tic, 1),
                    "ok,r,rev,travel,work",
                    mat[0][:, [1, 3, 5, 11, 12]].mean(0).round(3),
                    digits(cycle(elite[0])),
                    flush=True,
                )
                np.savez_compressed(path, hist=history, elite=elite)
        final = np.unique(np.concatenate([elite, history[::4]]), axis=0)
        stats = lab.batch(g, final, lab.start(g, opt.val, seed + 3721), 10)
        order = rank(stats, penalty).argsort()
        np.savez_compressed(
            path,
            hist=history,
            p=final[order],
            stats=stats[order],
            seed=seed,
            columns=COL_NAMES,
        )
        print(
            "SELECT",
            g,
            penalty,
            stats[order[0]].mean(0).round(3),
            digits(cycle(final[order[0]])),
            flush=True,
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=11)
    ap.add_argument("--rounds", type=int, default=100)
    ap.add_argument("--pop", type=int, default=24)
    ap.add_argument("--val", type=int, default=48)
    ap.add_argument("--seed", type=int, default=8116)
    ap.add_argument("--gaps", type=int, nargs="+", default=[2, 0, 1])
    ap.add_argument("--penalties", type=float, nargs="+", default=[0.95, 0.0])
    ap.add_argument("--out", type=Path, default=CACHE / "refine")
    ap.add_argument("--src", type=Path, default=CACHE)
    ap.add_argument("--sources", nargs="+", default=["training/{g}_0.68.npz"])
    opt = ap.parse_args()
    opt.out.mkdir(parents=True, exist_ok=True)
    lab = Lab(opt.jobs)
    try:
        for g in opt.gaps:
            run(lab, g, warm(g, opt.src, [s.format(g=g) for s in opt.sources]), opt)
    finally:
        lab.pool.close()
