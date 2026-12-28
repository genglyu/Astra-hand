"""Train a softer in-place catch with the same free props, initial hand, gravity, and solver."""

import argparse
from time import monotonic

import numpy as np
from spin import HIGH, LOW
from stage_train import DUR, PRE, Lab, action, evaluate
from trick_eval import TRACK
from tricks import CACHE, FE, PIP, SPLAY

PRIORS = {"prop": "prop156", "toss": "toss73"}


def commands(kind, p):
    # Shift the launch slightly, then cushion the landing with a flexion / extension pulse.
    raw = action(kind, p[:, :20])
    t = np.arange(0, DUR, 2)[:, None]
    center = 310 if kind == "toss" else 340
    w = np.minimum(1.0, np.maximum(0.0, 1.0 - abs(t - center) / 110.0))
    w2 = np.minimum(1.0, np.maximum(0.0, 1.0 - abs(t - center - 70) / 88.0))
    for j, (ids, scale) in enumerate(
        [(FE, 0.047), (SPLAY, 0.03), (PIP, 0.091), (FE, 0.078)]
    ):
        raw[:, :, ids] += (
            (w if j != 3 else w2).repeat(2, axis=0)
            * scale
            * p[:, None, 20 + 4 * j : 24 + 4 * j]
        )
    return np.clip(raw, LOW, HIGH)


def samples(lab, z, n, seed):
    q = z["q"]
    u = z["ctrl"][:PRE]
    x = np.tile(np.r_[0.0, q, np.zeros(28)], (n, 1))
    x[1:, 24:26] += np.random.default_rng(seed).uniform(-0.2, 0.2, (n - 1, 2)) * 0.001
    return lab.roll(x, u)[0][:, -1].copy()


def metrics(s, r, kind):
    a = evaluate(kind, s, r)
    n = len(r)
    pos = s[:, :, 23:26]
    speed = a[:, 5]
    depth = a[:, 6]
    hit = r[:, :, 1::3].sum(2) > 0.005
    end = -min(480, n and len(r[0]) - 440)
    grip = hit[:, end:].mean(1)
    drift = np.linalg.norm(np.ptp(pos[:, end:], axis=1), axis=1) * 1000
    err = abs(a[:, 2] - (0.985 if kind == "toss" else 1.008))
    target = 108 if kind == "toss" else 134.0
    peak = r[:, :, 1::3].sum(2).max(1)
    lost = (
        (pos[:, -1, 0] < 0.002)
        | (pos[:, -1, 0] > 0.12)
        | (abs(pos[:, -1, 1]) > 0.073)
        | (pos[:, -1, 2] > 0.199)
    )
    flight = (
        (a[:, 1] > 90)
        & (a[:, 4] > 225)
        & (err < 0.052)
        & (abs(a[:, 2] - a[:, 3]) < 0.045)
    )
    valid = (
        flight
        & (grip > 0.94)
        & (drift < 1.4)
        & (speed < 0.995)
        & (depth < 1.26)
        & (~lost)
    )
    loss = (
        0.55 * np.log1p((err * 27.0) ** 2)
        + 0.074 * np.log1p(((a[:, 1] - target) / 10) ** 2)
        + 0.25 * np.minimum(3.0, np.log1p(drift))
        + 1.1 * (1 - grip)
        + 1.85 * lost
        + 0.62 * (~valid)
        + 0.89 * (~flight)
        + 1.8 * np.maximum(0.0, depth - 0.95)
        + 0.011 * np.maximum(0.0, peak - 7.0)
        + 4.0 * np.maximum(0.0, speed - 0.94)
    )
    return np.column_stack(
        [
            np.minimum(loss, 8.0),
            valid,
            a[:, 1],
            a[:, 2],
            a[:, 3],
            a[:, 4],
            speed,
            depth,
            peak,
            grip,
            drift,
        ]
    )


def batch(kind, lab, candidates, x, n):
    u = commands(kind, candidates)
    if n > len(u[0]):
        u = np.concatenate([u, np.repeat(u[:, -1:], n - len(u[0]), axis=1)], axis=1)
    i, j = np.indices((len(u), len(x))).reshape(2, -1)
    rows = []
    for k in range(0, len(i), len(lab.ds) * 3):
        sl = slice(k, k + len(lab.ds) * 3)
        s, r = lab.roll(x[j[sl]], u[i[sl], :n])
        rows.append(metrics(s, r, kind))
    return np.vstack(rows).reshape(len(candidates), len(x), -1)


def score(s):
    return (
        s[:, :, 0].mean(1)
        + 0.18 * s[:, 0, 0]
        + 0.16 * np.percentile(s[:, :, 0], 80, axis=1)
        + 0.24 * (1 - s[:, 0, 1])
    )


def fit(kind, opt):
    tic = monotonic()
    rng = np.random.default_rng(opt.seed)
    lab = Lab(kind, opt.jobs)
    try:
        z = np.load(CACHE / (PRIORS[kind] + ".npz"))
        p = np.r_[z["params"][0], np.zeros(16)]
        ref = p.copy()
        history = [p]
        elites = [p]
        x = samples(lab, z, opt.n, opt.seed)
        for k in range(opt.rounds):
            items = list(elites)
            while len(items) < opt.pop:
                v = elites[len(items) % len(elites)].copy()
                if rng.random() < 0.16:
                    v = (v + elites[rng.integers(len(elites))]) * 0.5
                if rng.random() < 0.55:
                    idx = rng.choice(
                        20, size=rng.choice([1, 1, 2, 4, 8]), replace=False
                    )
                    v[idx] += rng.normal(size=len(idx)) * rng.choice(
                        [0.001, 0.003, 0.006, 0.018, 0.044]
                    )
                else:
                    idx = rng.choice(
                        np.arange(20, 36),
                        size=rng.choice([1, 2, 5, 9, 16]),
                        replace=False,
                    )
                    v[idx] += rng.normal(size=len(idx)) * rng.choice(
                        [0.04, 0.10, 0.18, 0.32, 0.74]
                    )
                items.append(v)
            candidates = np.array(items)
            ids = np.r_[0, rng.choice(np.arange(1, len(x)), 9, replace=False)]
            st = batch(kind, lab, candidates, x[ids], 950)
            merit = score(st) + 0.022 * np.mean((candidates - ref) ** 2, axis=1)
            elites = candidates[merit.argsort()[:4]]
            history.append(elites[0])
            if (k + 1) % 8 == 0 or k == opt.rounds - 1:
                block = np.unique(np.vstack([history[-8:], elites]), axis=0)
                ids = np.r_[0, rng.choice(np.arange(1, len(x)), 19, replace=False)]
                s = batch(kind, lab, block, x[ids], DUR + 180)
                order = score(s).argsort()
                elites = block[order[:4]]
                history.append(elites[0])
                print(
                    kind,
                    k,
                    round(monotonic() - tic, 1),
                    s[order[0]].mean(0).round(3),
                    flush=True,
                )
        arr = np.unique(np.vstack([history[::4], elites]), axis=0)
        st = batch(kind, lab, arr, x, DUR + 180)
        order = score(st).argsort()
        print(
            kind,
            "final",
            round(monotonic() - tic, 2),
            st[order[:7], :, 1].sum(1),
            st[order[0], 0].round(3),
            flush=True,
        )
        np.savez_compressed(
            CACHE / f"soft_{kind}{opt.seed}.npz",
            q=z["q"],
            p=arr[order],
            ctrl=commands(kind, arr[order]),
            stats=st[order],
            pre=z["ctrl"][:PRE],
        )
    finally:
        lab.pool.close()


def install(kind, seed, row):
    with np.load(CACHE / f"soft_{kind}{seed}.npz") as z:
        u = z["ctrl"][row]
        np.savez_compressed(
            TRACK / f"stage_{kind}.npz",
            q=z["q"],
            ctrl=np.vstack([z["pre"], u, np.tile(u[-1], (180, 1))]),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("items", nargs="+", choices=list(PRIORS))
    for k, v in {"seed": 70521, "jobs": 7, "rounds": 36, "n": 64, "pop": 16}.items():
        p.add_argument("--" + k, default=v, type=int)
    p.add_argument("--install", type=int, metavar="ROW")
    opt = p.parse_args()
    for kind in opt.items:
        if opt.install is None:
            fit(kind, opt)
        else:
            install(kind, opt.seed, opt.install)
