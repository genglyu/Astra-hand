"""Refine the visible change and the two separate rear grips with continuous motor trajectories."""

import argparse
from time import monotonic

import numpy as np
from mujoco.rollout import Rollout
from scipy.spatial.transform import Rotation
from snap import CACHE, mj
from snap_hide import expand, moves, world
from snap_search import PRE, split
from snap_visibility import camera
from spin import HIGH, LOW, SPEED


def source(seed, row):
    with np.load(CACHE / f"fold{seed}.npz") as f:
        opt, _ = expand(int(f["parent"]))
        prefix = f["prefix"]
        return opt, np.vstack(
            [prefix, moves(f["p"][[row]], prefix[-1], int(f["length"]))[0]]
        )


def adjust(p, reference, knots):
    ms = np.arange(len(reference)) * 2
    H = np.array([np.interp(ms, knots, w) for w in np.eye(len(knots))])
    u = np.tile(reference, (len(p), 1, 1))
    scale = np.array(
        [
            0.030,
            0.021,
            0.039,
            0.04,
            0.065,
            0.050,
            0.033,
            0.06,
            0.067,
            0.068,
            0.063,
            0.10,
            0.11,
        ]
    )
    u[:, :, :13] += (H.T @ p.reshape(len(p), len(knots), 13)) * scale
    return np.clip(u, LOW, HIGH)


def metrics(s, r, R, c, opt, eye, at):
    t = round(0.002 / opt.dt)
    z = s[:, t - 1 :: t]
    x, n, y, v = split(z, R, c)
    w, h = opt.width * 0.5, opt.height * 0.5
    speed = (np.abs(s[:, :, 37:59]).max(1) / SPEED).max(1)
    overlap = -r[:, :, 0].min(1) * 1000.0
    between = -r[:, :, -1].min(1) * 1000.0
    signal = r[:, :, 1:19:3]
    power = signal.max((1, 2))
    portion = (signal[:, -45 * t :, :] > 0.012).mean(1)
    contact = signal[:, -45 * t :, :].mean(1)
    thumb, red, black, support = (
        portion[:, 0],
        portion[:, 2],
        portion[:, 4],
        portion[:, 3],
    )
    control = (
        8.0 * np.maximum(speed - 0.94, 0.0)
        + 5.0 * np.maximum(between - 0.25, 0.0)
        + 4.0 * np.maximum(overlap - 0.45, 0.0)
        + 0.03 * np.maximum(power - 10.0, 0.0)
        + 0.08 * np.maximum(0.0, contact.max(1) - 4.5)
    )

    def norm(A, B, r):
        return np.log1p(np.sum(((A - B) / r) ** 2, axis=-1))

    def unit(A):
        return A / np.linalg.norm(A, axis=-1, keepdims=True)

    middle = x[:, -1]
    back = y[:, -1]
    n0 = n[:, -1]
    nb = v[:, -1]
    facing = (v * unit(eye - y)).sum(2)
    cone = np.abs((n * unit(eye - x)).sum(2))
    behind = ((y - x) * v).sum(2)
    drift = np.linalg.norm(np.ptp(x[:, -25:], axis=1), axis=1) + np.linalg.norm(
        np.ptp(y[:, -25:], axis=1), axis=1
    )
    roll = (
        Rotation.from_quat(z[:, -1, 33:37], scalar_first=True).as_matrix()[:, :, 0]
        @ R[:, 0]
    )
    timing = at + np.arange(1, len(z[0]) + 1) * 2
    sweep = cone[:, (timing >= 95) & (timing <= 210)]
    path = cone[:, timing >= 128]
    loss = (
        0.35 * norm(middle, [-5.0, h - 15.0, -20.0], [13.0, 20.0, 15.0])
        + 0.52 * norm(back, [w, h, 1.0], [15.0, 16.0, 17.0])
        + 0.33 * norm(nb, [0.15, 0.08, 0.97], [0.46, 0.46, 0.52])
        + 0.12 * norm(y, [w, h, 0.0], [16.0, 20.0, 18.0]).mean(1)
        + control
        + 0.38 * np.log1p(drift)
        + 0.062 * np.maximum(17.0 - behind[:, -1], 0.0)
        + 0.018 * np.maximum(9.0 - behind[:, timing > 130], 0.0).mean(1)
        + 1.65 * np.maximum(0.91 - facing[:, -1], 0.0)
        + 0.85 * (1.0 - roll)
        + 1.1 * np.maximum(0.84 - facing, 0.0).mean(1)
        + 1.3 * sweep.mean(1)
        + 1.05 * sweep.max(1)
        + 1.22 * path.mean(1)
        + 1.1 * path.max(1)
        + 2.3 * cone[:, -1]
    )
    loss += (
        1.1 * (1 - red)
        + 1.0 * (1 - thumb)
        + 1.3 * (1 - black)
        + 1.1 * (1 - support)
        + 0.28 * portion[:, 1]
        + 0.18 * np.log1p(np.linalg.norm(z[:, -1, 59:62], axis=1) * 3.0)
        + 0.17 * np.log1p(np.linalg.norm(z[:, -1, 65:68], axis=1) * 3.0)
    )
    return np.column_stack(
        [
            loss,
            speed,
            overlap,
            between,
            drift,
            roll,
            behind[:, -1],
            facing[:, -1],
            cone[:, -1],
            sweep.max(1),
            path.max(1),
            middle,
            back,
            n0,
            nb,
            contact,
            power,
            portion,
        ]
    )


def fit(a):
    import cma

    tic = monotonic()
    opt, ref = source(a.parent, a.row)
    m, q, _v, R, c = world(opt)
    t = round(0.002 / opt.dt)
    cut = (PRE + a.at) // 2
    prefix = ref[:cut]
    base = ref[cut:]
    knots = np.array([0, 38, 92, 164, 230])
    eye = (camera(R, c, a.a, a.b) * 1000 - c) @ R
    ds = [mj.MjData(m) for _ in range(a.jobs)]
    with Rollout(nthread=a.jobs) as lab:
        state = lab.rollout(
            m, ds, np.r_[0.0, q, np.zeros(m.nv)], prefix.repeat(t, axis=0)
        )[0][0, -1].copy()
        es = cma.CMAEvolutionStrategy(
            np.zeros(len(knots) * 13),
            a.sigma,
            {"seed": a.seed, "popsize": a.pop, "verbose": -9},
        )
        library = []
        best = np.inf
        for k in range(a.rounds):
            p = np.array(es.ask())
            controls = adjust(p, base, knots)
            control = np.concatenate(
                [controls, controls[:, -1:].repeat(53, axis=1)], axis=1
            )
            s, r = lab.rollout(m, ds, state, control.repeat(t, axis=1))
            scores = metrics(s, r, R, c, opt, eye, a.at)
            loss = scores[:, 0] + 0.02 * np.mean(p**2, axis=1)
            es.tell(p, loss)
            ids = loss.argsort()
            for j in ids[:2]:
                library.append((loss[j], p[j], scores[j]))
            if loss[ids[0]] < best:
                best = loss[ids[0]]
                print(
                    k,
                    round(monotonic() - tic, 1),
                    scores[ids[0], :11].round(3),
                    scores[ids[0], -6:].round(2),
                    flush=True,
                )
            if k % 20 == 19 or k + 1 == a.rounds:
                library.sort(key=lambda row: row[0])
                best_set = library[:90]
                np.savez_compressed(
                    CACHE / f"polish{a.seed}.npz",
                    p=[row[1] for row in best_set],
                    stats=[row[2] for row in best_set],
                    ctrl=np.vstack(
                        [prefix, adjust(best_set[0][1][None], base, knots)[0]]
                    ),
                    knots=knots,
                    **vars(a),
                )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k, v in {
        "seed": 311,
        "rounds": 208,
        "pop": 26,
        "jobs": 7,
        "parent": 215,
        "row": 2,
        "at": 74,
        "sigma": 0.38,
        "a": 0.21,
        "b": 0.48,
    }.items():
        ap.add_argument("--" + k, type=type(v), default=v)
    fit(ap.parse_args())
