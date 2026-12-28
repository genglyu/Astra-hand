"""Limit brief re-exposure during the regrasp and place the first card behind the second."""

import argparse
import time

import numpy as np
from snap_play import CACHE, CONTROL, Rotation
from snap_robust import Bench
from snap_visibility import camera
from spin import HIGH, LOW, SPEED, axis

AT = 376
k = np.array([0.0, 18.0, 47.0, 79.0, 120.0, 192.0, 258.0])


def layout(a, p):
    u = np.broadcast_to(a["cmd"][AT // 2 : 319], (len(p), 319 - AT // 2, 22)).copy()
    w = np.array([np.interp(np.arange(u.shape[1]) * 2, k, v) for v in np.eye(len(k))]).T
    scale = np.array(
        [
            0.052,
            0.026,
            0.067,
            0.05,
            0.084,
            0.07,
            0.044,
            0.092,
            0.099,
            0.095,
            0.069,
            0.12,
            0.109,
        ]
    )
    u[:, :, :13] += (w @ p.reshape(len(p), len(k), 13)) * scale
    return np.clip(u, LOW, HIGH)


def project(x, y, a, b, eyes):
    # Box corners projected into spectator rays at depth of black plane.
    m = (
        Rotation.from_quat(a.reshape(-1, 4), scalar_first=True)
        .as_matrix()
        .reshape(*a.shape[:-1], 3, 3)
    )
    n = (
        Rotation.from_quat(b.reshape(-1, 4), scalar_first=True)
        .as_matrix()
        .reshape(*b.shape[:-1], 3, 3)
    )
    pts = (x - y)[..., None, :] + np.array(
        [[-0.020, 0.027, 0], [-0.020, -0.027, 0], [0.020, -0.027, 0], [0.020, 0.027, 0]]
    ) @ m.swapaxes(-1, -2)
    scr = pts @ n
    cam = (eyes - y)[..., None, :] @ n
    offset = (
        (scr * cam[..., 2:3] - cam * scr[..., 2:3])
        / np.maximum(0.1, cam[..., 2:3] - scr[..., 2:3])
        * 1000
    )
    peak = np.max(np.abs(offset[..., :2]), axis=2)
    # Prefer the projected long edge to lie within the new face footprint.
    ext = np.maximum(0.0, peak - [21.0, 27.0])
    rear = 1000 * np.sum((y - x) * n[..., 2], axis=-1)
    return ext, rear


def fitness(s, r, eye, duration):
    z = s[:, 7::8]
    x = z[:, :, 23:26]
    y = z[:, :, 30:33]
    a = axis(z[:, :, 26:30])
    b = axis(z[:, :, 33:37])
    K = round((560 - AT) / 4.0)
    i = round((380 - AT) / 4.0)

    def cosine(v, n):
        return np.sum(v * n, axis=-1) / np.linalg.norm(v, axis=-1)

    edge = np.abs(cosine(eye[None, None] - x, a))
    face = cosine(eye[None, None] - y, b)
    speed = (np.max(abs(s[:, :, 37:59]), axis=1) / SPEED).max(1)
    grip = r[:, -duration:, 1:19:3]
    hold = (grip > 0.01).mean(1)[:, [0, 2, 3, 4]].min(1)
    strength = grip.mean(1).max(1)
    depth = -r[:, :, 0].min(1) * 1000
    inner = -r[:, :, -1].min(1) * 1000
    end = slice(-min(duration // 8, 40), None)
    drift = (
        np.maximum(
            np.linalg.norm(np.ptp(x[:, end], axis=1), axis=1),
            np.linalg.norm(np.ptp(y[:, end], axis=1), axis=1),
        )
        * 1000
    )
    ex, behind = project(
        x[:, K::8], y[:, K::8], z[:, K::8, 26:30], z[:, K::8, 33:37], eye
    )
    worst = edge[:, i:42].max(1)
    late = edge[:, 42:].max(1)
    margin = 3.0 * np.maximum(0.77 - face[:, K:].min(1), 0.0) + 1.8 * np.maximum(
        0.60 - face[:, i:].min(1), 0.0
    )
    loss = (
        0.82 * np.log1p(drift)
        + 1.85 * (1 - hold)
        + 0.18 * np.maximum(0.0, strength - 5.0)
        + 0.45 * (hold < 0.95)
        + margin
    )
    loss += (
        0.11 * np.maximum(0.0, 16.0 - behind[:, -1])
        + 5.0 * np.maximum(depth - 0.46, 0.0)
        + 4.0 * np.maximum(inner - 0.24, 0.0)
        + 8.0 * np.maximum(speed - 0.91, 0.0)
    )
    loss += (
        2.8 * edge[:, i:42].mean(1)
        + 5.1 * worst
        + 8.0 * np.maximum(0.0, worst - 0.055)
        + 2.8 * late
        + 6.0 * edge[:, end].mean(1)
    )
    loss += 0.06 * np.mean(np.minimum(40.0, ex[:, :, 1]), axis=1) + 0.039 * np.mean(
        np.minimum(40.0, ex[:, :, 0]), axis=1
    )
    loss += 0.015 * np.maximum(0.0, r[:, :, 1:19:3].max((1, 2)) - 12)
    return np.column_stack(
        [
            loss,
            hold,
            drift,
            worst,
            late,
            edge[:, end].mean(1),
            ex[:, -1],
            behind[:, -1],
            face[:, -1],
            strength,
            speed,
            depth,
            inner,
        ]
    )


def train(opt):
    import cma

    lab = Bench(312, opt.jobs)
    wall = time.monotonic()
    a = dict(np.load(CONTROL.with_name("snap_stage.npz")))
    eye = camera(a["R"], a["c"], opt.a, opt.b)
    rng = np.random.default_rng(opt.seed)
    try:
        xx = np.tile(np.r_[0.0, a["q"], np.zeros(34)], (opt.n, 1))
        off = rng.uniform(-0.2, 0.2, (opt.n - 1, 2)) @ a["R"][:, :2].T * 0.001
        for j in [23, 30]:
            xx[1:, j : j + 3] += off
        state, _read = lab.pool.rollout(
            lab.m, lab.ds, xx, a["cmd"][: AT // 2].repeat(4, axis=0)
        )
        x = state[:, -1].copy()

        def evaluate(u, x, post):
            i, j = np.indices((len(u), len(x))).reshape(2, -1)
            blocks = []
            for k in range(0, len(i), lab.chunk):
                h = i[k : k + lab.chunk]
                row = j[k : k + lab.chunk]
                commands = np.concatenate(
                    [
                        u[h],
                        np.repeat(
                            u[
                                h,
                                -1:,
                            ],
                            post // 2,
                            axis=1,
                        ),
                    ],
                    axis=1,
                )
                s, r = lab.pool.rollout(
                    lab.m, lab.ds, x[row], commands.repeat(4, axis=1)
                )
                blocks.append(fitness(s, r, eye, min(post * 2, 1000)))
            return np.vstack(blocks).reshape(len(u), len(x), -1)

        ref = np.zeros(len(k) * 13)
        print(
            "ref", evaluate(layout(a, ref[None]), x, 1220).mean(1).round(3), flush=True
        )
        es = cma.CMAEvolutionStrategy(
            ref, opt.sigma, {"seed": opt.seed, "verbose": -9, "popsize": opt.pop}
        )
        hall = [ref]
        best = 99.0
        for j in range(opt.steps):
            p = np.array(es.ask())
            idx = np.r_[
                0, rng.choice(np.arange(1, len(x)), size=opt.group - 1, replace=False)
            ]
            stats = evaluate(layout(a, p), x[idx], 230 if j < opt.steps * 0.8 else 520)
            cost = (
                0.58 * stats[:, 0, 0]
                + 0.42 * stats[:, :, 0].mean(1)
                + 0.018 * (p * p).mean(1)
            )
            es.tell(p, cost)
            h = cost.argmin()
            hall.append(p[h])
            if cost[h] < best or j % 20 == 19:
                best = min(best, cost[h])
                print(
                    j,
                    round(time.monotonic() - wall, 1),
                    round(cost[h], 3),
                    stats[h, 0].round(3),
                    flush=True,
                )
            if j % 20 == 19 or j == opt.steps - 1:
                np.savez_compressed(
                    CACHE / f"retake{opt.seed}.npz", p=hall, eye=eye, a=opt.a, b=opt.b
                )
        us = layout(a, np.stack(hall))
        s = evaluate(us, x[:1], 1220)
        idx = np.r_[0, s[:, 0, 0].argsort()[:18]]
        s = evaluate(us[idx], x, 1220)
        reference = 0.42 * s[:, 0, 0] + 0.58 * s[:, :, 0].mean(1)
        order = reference.argsort()
        np.savez_compressed(
            CACHE / f"retake_select{opt.seed}.npz",
            cmd=us[idx[order]],
            stats=s[order],
            eye=eye,
            index=idx[order],
        )
        print(
            "final",
            reference[order[:4]],
            s[order[:4], 0].round(3),
            s[order[:4]].mean(1).round(3),
            flush=True,
        )
    finally:
        lab.close()


def install(seed, row):
    with np.load(CONTROL.with_name("snap_stage.npz")) as f:
        a = dict(f)
    with np.load(CACHE / f"retake_select{seed}.npz") as z:
        ref = z["cmd"][row]
        a["cmd"][AT // 2 : 319] = ref
        a["cmd"][319:] = ref[-1]
        a["eye"] = z["eye"]
    np.savez_compressed(CONTROL, **a)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k0, v in {
        "a": 0.1775,
        "b": 0.6686,
        "steps": 155,
        "n": 24,
        "group": 3,
        "jobs": 7,
        "seed": 419,
        "sigma": 0.33,
        "pop": 22,
    }.items():
        p.add_argument("--" + k0, default=v, type=type(v))
    p.add_argument("--install", type=int, metavar="ROW")
    a = p.parse_args()
    if a.install is None:
        train(a)
    else:
        install(a.seed, a.install)
