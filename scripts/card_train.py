"""Two-card turnover. Both cards are free, unbonded solids that start back to back."""

import argparse
from time import monotonic

import numpy as np
from hand import axis
from scipy.spatial.transform import Rotation
from spin import HIGH, LOW, SPEED
from tricks import CACHE, DIP, FE, PIP, SPLAY, toss_hand
from walk_train import Lab

PRE = 420
POST = 1390


def start(z=0.156):
    u = toss_hand()
    u[FE] = 0.0
    r = Rotation.from_euler("y", np.pi / 2)
    c = np.array([0.019, 0.0, z])
    dz = np.array([0.0015, 0.0, 0.0])
    return np.r_[
        u,
        c + dz,
        r.as_quat(scalar_first=True),
        c - dz,
        (r * Rotation.from_euler("y", np.pi)).as_quat(scalar_first=True),
    ], np.tile(u, (PRE, 1))


def ctrl(p, u, duration):
    h = np.arange(0, duration, 2)[None, :, None]
    p = p[:, None, :]
    y = np.tile(u, (len(p), h.size, 1))
    a = [5, 5, 7, 8] + p[:, :, :4] * 6.0
    b = [30.0, 25.0, 20.0, 18.0] + p[:, :, 4:8] * 6.0
    fire = np.clip((h - a) / 9.0, 0.0, 1.0) * np.clip((b + 7.0 - h) / 7.0, 0.0, 1.0)
    grab = np.clip((h - 221) / 143.0, 0.0, 1.0)
    y[:, :, FE] += fire * ([0.78, 0.56, 0.29, 0.14] + p[:, :, 8:12] * 0.21) + grab * (
        0.075 + p[:, :, 20:24] * 0.044
    )
    y[:, :, SPLAY] += fire * p[:, :, 12:16] * 0.038
    y[:, :, PIP] += fire * ([0.40, 0.26, 0.19, 0.10] + p[:, :, 16:20] * 0.18) + grab * (
        0.30 + p[:, :, 24:28] * 0.13
    )
    y[:, :, DIP] += grab * 0.23
    return np.clip(y, LOW, HIGH).repeat(2, axis=1)


def cost(s, r):
    A = s[:, :, 23:26]
    B = s[:, :, 30:33]
    na = axis(s[:, :, 26:30])
    nb = axis(s[:, :, 33:37])
    center = (A + B) * 0.5
    gap = np.linalg.norm(A - B, axis=2)
    separation = gap[:, -1] * 1000.0
    end = center[:, -1]
    alignment = np.linalg.norm(na + nb, axis=2)
    spin = np.unwrap(np.arctan2(na[:, :, 1], na[:, :, 0]), axis=1)
    vel = (np.max(abs(s[:, :, 37:59]), axis=1) / SPEED).max(1)
    depth = -r[:, :, 0].min(1) * 1e3
    front = na[:, -1, 0]
    rear = nb[:, -1, 0]
    err = np.maximum(front + 0.945, 0) + np.maximum(0.945 - rear, 0.0)
    h = center[:, :, 0].max(1)
    span = np.linalg.norm(np.ptp(center[:, -70:], axis=1), axis=1) * 1e3
    risk = (
        0.55 * np.log1p(span)
        + 0.6
        * np.log1p(np.sum(((end - [0.019, 0.0, 0.137]) * [34, 44, 29]) ** 2, axis=1))
        + 0.9 * np.log1p(((h - 0.082) / 0.044) ** 2)
        + 1.4 * err
        + 0.8 * np.log1p((separation / 6.0) ** 2)
        + 0.55 * np.log1p((gap.max(1) / 0.01) ** 2)
        + 0.75 * np.log1p((alignment.max(1) / 0.25) ** 2)
        + 0.6 * np.log1p(((np.abs(spin[:, -1]) - np.pi) / 0.54) ** 2)
        + 6.0 * np.maximum(0.0, end[:, 0] * -1)
        + 4.0 * np.maximum(-0.03 - end[:, 0], 0)
        + 5.0 * np.maximum(vel - 0.92, 0)
        + 5.0 * np.maximum(depth - 0.56, 0)
        + np.maximum(0.032 - h, 0) * 60
        + 1.5 * (end[:, 0] < 0.007)
    )
    times = np.arange(len(h) * 0 + s.shape[1])
    touch = (r[:, :, 1] + r[:, :, 4]) > 0.0001
    peak = center[:, :, 0].argmax(1)
    release = np.where((times < peak[:, None]) & touch, times, 0).max(1) + 1
    catch = np.where((times >= peak[:, None]) & touch, times, len(times)).min(1)
    over = (na[:, :, 0] < 0.0).argmax(1)
    depth_swap = ((A - B)[:, :, 0] < 0.0).argmax(1)
    along = ((A - B) * na).sum(2)
    risk += 2.0 * np.maximum(0.0, (over - catch + 10.0) / 40.0) + 0.018 * np.maximum(
        0, depth_swap - catch + 8
    )
    risk += (
        0.010 * np.maximum(0, 145 - (catch - release))
        + 0.28 * np.maximum(0.0, (1.0 - 1000 * along.min(1)))
        + 2.0 * np.maximum(depth - 0.28, 0.0)
    )
    return np.column_stack(
        [
            risk,
            h * 1000,
            front,
            rear,
            spin[:, -1],
            separation,
            gap.max(1) * 1e3,
            alignment.max(1),
            vel,
            depth,
            span,
            end * 1e3,
        ]
    )


def train(opt):
    import cma

    tic = monotonic()
    q, u = start(opt.z)
    lab = Lab("cards", opt.jobs)
    try:
        x = lab.roll(np.r_[0.0, q, np.zeros(34)], u)[0][0, -1].copy()
        es = cma.CMAEvolutionStrategy(
            np.zeros(28),
            opt.sigma,
            {"seed": opt.seed, "popsize": opt.pop, "verbose": -9},
        )
        best = np.inf
        library = []
        for j in range(opt.rounds):
            pop = np.asarray(es.ask())
            controls = ctrl(pop, u[0], 464)
            s, r = lab.roll(x, controls)
            mat = cost(s, r)
            loss = mat[:, 0] + 0.014 * np.mean(pop**2, axis=1)
            es.tell(pop, loss)
            ids = loss.argsort()
            library.extend(pop[ids[:3]])
            if loss[ids[0]] < best:
                best = loss[ids[0]]
                print(j, round(monotonic() - tic, 1), mat[ids[0]].round(3), flush=True)
        pars = np.array(library)
        rows = []
        for i in range(0, len(pars), opt.pop):
            a = ctrl(pars[i : i + opt.pop], u[0], POST)
            rows.extend(cost(*lab.roll(x, a)))
        rows = np.array(rows)
        order = rows[:, 0].argsort()
        targets = np.vstack([u, ctrl(pars[order[:1]], u[0], POST)[0]])
        np.savez_compressed(
            CACHE / f"cards{opt.seed}.npz",
            q=q,
            ctrl=targets,
            p=pars[order],
            scores=rows[order],
        )
        print("Final", opt.seed, rows[order[0]].round(3), flush=True)
    finally:
        lab.pool.close()


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("--jobs", type=int, default=6)
    arg.add_argument("--rounds", type=int, default=140)
    arg.add_argument("--pop", type=int, default=24)
    arg.add_argument("--z", type=float, default=0.156)
    arg.add_argument("--sigma", type=float, default=0.77)
    arg.add_argument("--seed", type=int, default=180)
    opt = arg.parse_args()
    CACHE.mkdir(exist_ok=True, parents=True)
    train(opt)
