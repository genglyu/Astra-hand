"""Continuous residuals on identified degrees of freedom. Fit from physics and delayed bearings."""

import argparse
from time import monotonic

import numpy as np
from spin import HIGH, LOW
from spin_adapt import FOLDER, Lab, config, grid, initial_batch, project, step
from spin_bank import state
from spin_camera import decide

FEATURE = np.array([0, 2, 5, 6, 7])
CENTER = np.array([6.9, 142.63, 0.12, -0.066, -0.014])
SCALE = np.array([2.1, 0.95, 0.125, 0.044, 0.042])


def feature(s):
    return np.clip((s[..., FEATURE] - CENTER) / SCALE, -2.1, 2.1)


def solve(db, net, goal, regularize, active):
    z = state(db["x"])
    v = feature(z)
    y = feature(db["stats"][:, :, 9:])[:, :, :3]
    choose = np.flatnonzero(
        (np.abs(v[:, :3]) < 1.6).all(1) & (db["stats"][:, :, 0].min(1) > 0.5)
    )
    if len(choose) < 20:
        raise RuntimeError("Insufficient training support")
    y = y[choose]
    pred = decide(net, project(db["q"][choose]))[2]
    x = np.column_stack([np.ones(len(choose)), feature(pred)])
    x = np.nan_to_num(x)
    a = y[:, 0]
    change = y[:, 1:] - a[:, None]
    change[:, :, 1] *= 0.65
    target = (goal - CENTER[:3]) / SCALE[:3] - a
    target[:, 1] *= 0.65
    # Regress expected squared closed-loop state error after the next full turn.
    A = np.einsum("nac,nk->ncka", change, x)
    A = A.reshape(len(y) * 3, -1)
    dim = len(x[0])
    beta = np.linalg.solve(
        A.T @ A + regularize * len(y) * np.eye(A.shape[1]), A.T @ target.ravel()
    ).reshape(dim, -1)
    basis = db["moves"][1:] - db["moves"][0]
    drive = (beta @ basis.reshape(len(basis), -1)).reshape(dim, *basis.shape[1:])
    return drive


def controls(net, beta, s, ok, limit=0.23):
    base = net["steer"][0]
    features = feature(np.nan_to_num(s))
    if beta.ndim == 3:
        delta = beta[0] + np.einsum("ni,itj->ntj", features, beta[1:])
    else:
        delta = beta[:, 0] + np.einsum("ni,nitj->ntj", features, beta[:, 1:])
    u = np.clip(base + np.clip(delta, -limit, limit), LOW, HIGH)
    u[~ok] = net["steer"][int(net["steerfallback"])]
    return u


def evaluate(lab, net, beta, n, horizon, seed, noise=0.197):
    x0, e0, q0 = initial_batch(lab, net, n, seed)
    ii, jj = np.indices([len(beta), n]).reshape(2, -1)
    x = x0[jj]
    q = q0[jj]
    e = e0[jj]
    rng = np.random.default_rng(seed + 116)
    hits = np.ones((len(beta), n))
    diag = np.zeros_like(hits)
    for k in range(1, horizon):
        pixels = project(q)
        pixels += (
            rng.normal(size=(n, 3, 2, 2))[jj] * noise
            + rng.normal(size=(n, 3, 1, 2))[jj] * noise * 0.7
        )
        pixels[rng.uniform(size=(n, 3))[jj] < 0.065] = np.nan
        _choice, valid, pred = decide(net, pixels)
        u = controls(net, beta[ii], pred, valid.sum(1) >= 2)
        y, w, info = step(lab, x, e, u)
        z = feature(state(y))
        condition = (
            np.clip(7 * (info[:, 2] - 0.1), -0.45, 0.9)
            - 0.22 * np.log1p((z[:, :3] ** 2).sum(1))
            - 0.038 * np.maximum(0.0, info[:, 5] - 0.045) * 10.0
            - 0.05 * np.maximum(info[:, 6] - 0.9, 0)
        )
        diag[ii, jj] += condition
        ok = info[:, 0] > 0.5
        ii = ii[ok]
        jj = jj[ok]
        if not len(ii):
            break
        hits[ii, jj] += 1
        x = y[ok]
        e = e[ok]
        q = w[ok]
    return hits, diag / horizon


def score(h, q, nc):
    return (0.67 * h / nc + 0.25 * q + 0.19 * (h == nc)).mean(1) + 0.052 * h[:, 0] / nc


def initial(db, net):
    params = []
    for a in [0.062, 0.139, 0.205]:
        for x in [6.15, 7.35]:
            for w in [0.06, 0.31, 0.96]:
                params.append(solve(db, net, np.array([x, 142.65, a]), w, None))
    return np.array(params)


def search(lab, net, db, opt):
    tic = monotonic()
    pop = initial(db, net)
    t = opt.seed
    rng = np.random.default_rng(t)
    snap = FOLDER / f"balance{opt.seed}.npz"
    hist = []
    best = []
    parents = pop[:4].copy()
    for i in range(opt.iter):
        if i:
            agents = list(parents)
            while len(agents) < opt.pop:
                j = len(agents) % len(parents)
                u = parents[j].copy()
                if rng.random() < 0.23:
                    u = 0.5 * (u + parents[rng.integers(len(parents))])
                ids = rng.choice(len(u), rng.choice([1, 2, 3, 6]), replace=False)
                if rng.random() < 0.3:
                    u[ids] *= rng.uniform(0.61, 1.22)
                else:
                    size = rng.choice([0.018, 0.038, 0.079, 0.19])
                    idx = (
                        rng.choice(
                            len(db["moves"]) - 1, rng.choice([1, 2, 6]), replace=False
                        )
                        + 1
                    )
                    B = db["moves"][idx] - db["moves"][0]
                    shift = (
                        rng.normal(size=(len(ids), len(idx))) @ B.reshape(len(idx), -1)
                    ).reshape(len(ids), *B.shape[1:])
                    u[ids] += shift * size
                agents.append(u)
            pop = np.stack(agents)
        n = opt.n
        horizon = opt.horizon
        h, q = evaluate(lab, net, pop, n, horizon, t + i)
        merit = score(h, q, horizon)
        order = merit.argsort()[::-1]
        j = order[0]
        print(
            "stage",
            i,
            round(monotonic() - tic, 2),
            "winner",
            j,
            merit[j].round(3),
            h[j].mean().round(2),
            h[j, 0],
            np.sum(h[j] == horizon),
            q[j].mean().round(3),
            flush=True,
        )
        parents = pop[order[:4]].copy()
        hist.append(parents[0])
        best.append(h[j])
        np.savez_compressed(snap, elite=parents, best=best, hist=hist)
    finalists = np.unique(np.concatenate([parents, hist[::3]]), axis=0)
    h, q = evaluate(lab, net, finalists, 56, 64, t + 3917)
    order = score(h, q, 64).argsort()[::-1]
    np.savez_compressed(
        FOLDER / f"decide{opt.seed}.npz", coef=finalists[order], h=h[order], q=q[order]
    )
    print(
        "final",
        h[order].mean(1).round(2),
        (h[order] == 64).sum(1),
        h[order, 0],
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for key, value in {
        "source": 261753,
        "seed": 64803,
        "n": 13,
        "horizon": 23,
        "jobs": 13,
        "pop": 16,
        "iter": 19,
    }.items():
        ap.add_argument("--" + key, default=value, type=int)
    o = ap.parse_args()
    net = dict(np.load(config(2)))
    lab = Lab(o.jobs)
    try:
        grid(lab)
        z = dict(np.load(FOLDER / f"fit2_{o.source}.npz"))
        search(lab, net, z, o)
    finally:
        lab.pool.close()
