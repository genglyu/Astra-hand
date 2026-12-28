"""Train a corrective motor policy on near-failure states. All simulation labels are offline."""

import argparse
from time import monotonic

import numpy as np
from learn import domain_model
from spin import CACHE, SPEED, cases, components, initial
from spin_bank import LAGS, project
from spin_camera import decide
from spin_run import config
from spin_train import Lab

FOLDER = CACHE / "adaptive"


def grid(lab):
    lab.env = [lab.m]
    for grams in (13.0, 14.0, 15.0):
        for mu in (0.65, 0.675, 0.70, 0.725, 0.75):
            if grams == 14.0 and mu == 0.70:
                continue
            lab.env.append(domain_model(lab.m, grams, mu))


def initial_batch(lab, net, n, seed):
    g = int(net["g"])
    rng = np.random.default_rng(seed + 340)
    env = rng.integers(len(lab.env), size=n)
    env[0] = 0
    x0 = initial(g, cases(n, seed, True))
    u = np.vstack([net["pre"], net["entry"]]).repeat(2, axis=0)
    s, _ = lab.pool.rollout([lab.env[j] for j in env], lab.ds, x0, u)
    return s[:, -1].copy(), env, s[:, -1 - LAGS, 1:30].copy()


def step(lab, x, env, u):
    xs = []
    qs = []
    vals = []
    for k in range(0, len(x), lab.chunk):
        p = slice(k, k + lab.chunk)
        cmd = u[p].repeat(2, axis=1)
        s, r = lab.pool.rollout([lab.env[j] for j in env[p]], lab.ds, x[p], cmd)
        _a, _c, phi, rad = components(s[:, :, 1:30])
        phase = components(x[p, 1:30])[2]
        turn = np.unwrap(phi - phase[:, None], axis=1)[:, -1] / (2.0 * np.pi)
        margin = rad.min(1)
        reverse = np.maximum(0.0, -np.diff(np.unwrap(phi, axis=1), axis=1)).sum(1) / (
            2.0 * np.pi
        )
        depth = -r[:, :, 0].min(1) * 1e3
        speed = (np.max(np.abs(s[:, :, 30:52]), axis=1) / SPEED).max(1)
        touch = (r[:, :, 1] > 0.005).mean(1)
        passes = (
            (abs(turn - 1.0) < 0.125)
            & (np.abs(phi[:, -1]) < 0.76)
            & (margin > 0.08)
            & (rad.mean(1) > 0.29)
            & (speed < 1.0)
            & (touch > 0.90)
            & (depth < 1.3)
        )
        xs.append(s[:, -1].copy())
        qs.append(s[:, -1 - LAGS, 1:30].copy())
        vals.append(
            np.column_stack(
                [
                    passes,
                    turn,
                    margin,
                    rad.mean(1),
                    rad.argmin(1),
                    reverse,
                    depth,
                    speed,
                    touch,
                ]
            )
        )
    return np.vstack(xs), np.vstack(qs), np.vstack(vals)


def observe(net, q, rng, noise=0.2):
    raw = project(q)
    pix = (
        raw
        + rng.normal(size=raw.shape) * noise
        + rng.normal(size=raw.shape[:-2] + (1, 2)) * noise * 0.7
    )
    pix[rng.random(pix.shape[:2]) < 0.056] = np.nan
    choice, valid, pred = decide(net, pix)
    return choice, valid, pred


def collect(lab, net, opt):
    start = monotonic()
    x, env, q = initial_batch(lab, net, opt.n, opt.seed)
    rng = np.random.default_rng(opt.seed)
    who = np.arange(len(x))
    rows = []
    for i in range(opt.horizon):
        choice, _valid, pred = observe(net, q, rng)
        if opt.explore:
            choice = np.where(
                rng.random(len(x)) < opt.explore,
                rng.integers(len(net["steer"]), size=len(x)),
                choice,
            )
        y, w, info = step(lab, x, env, net["steer"][choice])
        rows.append((x, env, q, choice, pred, info, y, who, np.full(len(who), i)))
        ok = info[:, 0] > 0.5
        if (i + 1) % 5 == 0 or i == 0:
            print(
                i + 1,
                round(monotonic() - start, 2),
                ok.sum(),
                np.percentile(info[:, 2], [10, 50, 90]).round(3),
                flush=True,
            )
        who = who[ok]
        x = y[ok]
        env = env[ok]
        q = w[ok]
        if not len(x):
            break
    out = dict(
        zip(
            ("x", "env", "q", "action", "pred", "info", "y", "who", "t"),
            (np.concatenate(v) for v in zip(*rows)),
        )
    )
    out["grid"] = np.array(
        [[m.body("pen").mass[0] * 1.0e3, m.geom("barrel").friction[0]] for m in lab.env]
    )
    np.savez_compressed(FOLDER / f"pool{opt.g}_{opt.seed}.npz", **out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=204738)
    ap.add_argument("--horizon", type=int, default=56)
    ap.add_argument("--g", type=int, default=2)
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--explore", type=float, default=0.0)
    opt = ap.parse_args()
    net = dict(np.load(config(opt.g)))
    FOLDER.mkdir(parents=True, exist_ok=True)
    lab = Lab(opt.jobs)
    try:
        grid(lab)
        collect(lab, net, opt)
    finally:
        lab.pool.close()
