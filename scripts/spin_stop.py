"""Train one final closing stroke on the same snapshots for every observation mode."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
from spin import HIGH, HOLD, LOW, PERIOD, ROOT, SETTLE, SPEED, components
from spin_adapt import FOLDER, Lab, grid

PATH = ROOT / "models/spin_feedback.npz"


def batch(lab, x, env, moves):
    ii, jj = np.indices([len(moves), len(x)]).reshape(2, -1)
    results = []
    for k in range(0, len(jj), lab.chunk):
        p = slice(k, k + lab.chunk)
        cmds = moves[ii[p]].repeat(2, axis=1)
        s, r = lab.pool.rollout(
            [lab.env[i] for i in env[jj[p]]], lab.ds, x[jj[p]], cmds
        )
        _a, c, phi, rad = components(s[:, :, 1:30])
        travel = np.linalg.norm(np.ptp(c[:, -501:], axis=1), axis=1) * 1000.0
        drift = np.ptp(phi[:, -501:], axis=1) * 180.0 / np.pi
        angle = abs(np.unwrap(phi, axis=1)[:, -1]) * 180.0 / np.pi
        speed = (abs(s[:, :, 30:52]).max(1) / SPEED).max(1)
        keep = (r[:, -500:, 1] > 0.005).mean(1)
        overlap = -r[:, :, 0].min(1) * 1.0e3
        okay = (
            (travel < 2.0)
            & (angle < 21.6)
            & (drift < 7)
            & (speed < 1.0)
            & (rad.min(1) > 0.08)
            & (keep > 0.95)
            & (overlap < 1.3)
        )
        stab = np.log1p((travel / 1.75) ** 2 + (drift / 6.5) ** 2 + (angle / 21.0) ** 2)
        barrier = (
            np.maximum(speed - 0.92, 0.0)
            + np.maximum(0.12 - rad.min(1), 0.0)
            + np.maximum(0.984 - keep, 0.0)
        )
        cost = np.minimum(3.5, stab + 4 * barrier + 0.95 * ~okay)
        results.append(np.column_stack([cost, okay, travel, drift, angle]))
    return np.vstack(results).reshape(len(moves), len(x), -1)


def controls(net, p):
    ref = net["brake"][1]
    t = np.arange(0, HOLD, 2)[:, None]
    q = np.tile(ref, (len(p), 1, 1))
    fix = p[:, 0, None, None] * 0.2
    q += fix * (net["brake"][5] - ref)
    off = p[:, 1:].reshape(-1, 2, 9) * [
        0.029,
        0.017,
        0.036,
        0.03,
        0.008,
        0.026,
        0.012,
        0.036,
        0.03,
    ]
    q[:, :, 13:] += (
        np.clip(t / 63.0, 0, 1) * off[:, 0, None]
        + np.clip((t - 57) / 93.0, 0, 1) * off[:, 1, None]
    )
    return np.clip(q, LOW, HIGH)


def train(lab, opt):
    import cma

    net = dict(np.load(FOLDER / "feedback.npz"))
    db = np.load(FOLDER / "pool2_204738.npz")
    k = 100 * PERIOD + SETTLE
    f = np.load(FOLDER / "nominal.npz")
    start = np.r_[k * 0.001, f["qpos"][k], f["qvel"][k - 1]]
    x = np.vstack([start, db["x"]])
    env = np.r_[0, db["env"]]
    rng = np.random.default_rng(opt.seed + 200)
    es = cma.CMAEvolutionStrategy(
        np.zeros(19), 0.92, {"seed": opt.seed, "popsize": opt.pop, "verbose": -9}
    )
    history = [np.zeros(19)]
    t = monotonic()

    def score(p, n):
        j = np.r_[0, rng.integers(1, len(x), n - 1)]
        raw = batch(lab, x[j], env[j], controls(net, p))
        loss = raw[:, :, 0].mean(1) + 0.19 * raw[:, 0, 0] + 0.022 * (p * p).mean(1)
        return loss, raw

    for k in range(opt.rounds):
        p = np.array(es.ask())
        loss, raw = score(p, opt.n)
        es.tell(p, loss)
        i = loss.argmin()
        history.append(p[i])
        if k % 10 == 0:
            print(
                k,
                round(monotonic() - t, 2),
                round(loss[i], 3),
                raw[i, :, 1].sum(),
                raw[i, 0, 2:].round(3),
                flush=True,
            )
    p = np.vstack([history[0], *history[4::4], es.mean])
    loss, raw = score(p, opt.validate)
    order = np.argsort(loss)
    for i in order[:4]:
        print("selected", i, raw[i, :, 1].sum(), raw[i, 0].round(3), flush=True)
    i = order[0]
    net["brake"][1] = controls(net, p[[i]])[0]
    np.savez_compressed(opt.out, **net)
    np.savez_compressed(FOLDER / "common_stop.npz", pop=p, raw=raw, loss=loss)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=534888)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--pop", type=int, default=15)
    ap.add_argument("--rounds", type=int, default=92)
    ap.add_argument("--validate", type=int, default=184)
    ap.add_argument("--out", type=Path, default=PATH)
    opt = ap.parse_args()
    lab = Lab(opt.jobs)
    try:
        grid(lab)
        train(lab, opt)
    finally:
        lab.pool.close()
