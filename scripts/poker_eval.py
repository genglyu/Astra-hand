"""Screen captured ending poses and check the complete projection of both sides of the first card."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
from mujoco.rollout import Rollout
from poker_hold import PARAMS, SPEED, H, W, coords, mj, model, orient, source

SIGNS = np.array(list(product([-0.5, 0.5], repeat=3)))


def coverage(q, eye, size):
    a = orient(q[..., 25:29], np.eye(3))
    b = orient(q[..., 32:36], np.eye(3)).swapaxes(-1, -2)
    pts = ((q[..., None, 22:25] - q[..., None, 29:32]) * 1e3 + (SIGNS * size) @ a) @ b
    viewer = (eye[..., None, :] - q[..., None, 29:32]) @ b * 1.0e3
    uv = (pts[..., :2] * viewer[..., 2:] - viewer[..., :2] * pts[..., 2:]) / (
        viewer[..., 2:] - pts[..., 2:]
    )
    margin = 0.5 * np.array([W, H]) - abs(uv)
    depth = -pts[..., 2] - 0.5 * size[-1]
    return margin, depth, uv


def scan(path, jobs=6, n=60, extra=1120):
    with np.load(path) as z:
        a = source(path)
        moves = z["items"][:n]
        prefix = z["prefix"]
    m = model(**{k: a[k] for k in PARAMS}, audit="tips")
    ds = [mj.MjData(m) for _ in range(jobs)]
    step = round(0.002 / float(a["dt"]))
    with Rollout(nthread=jobs) as lab:
        s, r = lab.rollout(
            m, ds, np.r_[0.0, a["q"], np.zeros(m.nv)], prefix.repeat(step, axis=0)
        )
        start = s[0, -1].copy()
        out = []
        for j in range(0, len(moves), jobs * 2):
            u = moves[j : j + jobs * 2]
            u = np.concatenate([u, np.repeat(u[:, [-1]], extra // 2, axis=1)], axis=1)
            s, r = lab.rollout(m, ds, start, u.repeat(step, axis=1))
            last = s[:, -step * 250 :: step * 5]
            mid, axes, _pts = coords(last)
            ang = np.degrees(np.arccos(np.clip(axes[..., 2, 2], -1.0, 1.0)))
            ends = last[:, -1, 1:37]
            drift = (
                np.linalg.norm(
                    np.ptp(last[:, :, [23, 24, 25, 30, 31, 32]], axis=1).reshape(
                        -1, 2, 3
                    ),
                    axis=2,
                ).max(1)
                * 1000
            )
            dir = orient(ends[:, 32:36], a["R"])[:, 2]
            contact = r[:, -step * 250 :, [1, 7, 10, 13]]
            frac = (contact > 0.005).mean(1).min(1)
            force = contact.mean(1).max(1)
            speed = (np.max(np.abs(s[:, :, 37:59]), axis=1) / SPEED).max(1)
            overlap = -r[:, :, 0].min(1) * 1000.0
            between = -r[:, :, -1].min(1) * 1000.0
            margin, depth, _uv = coverage(last[..., 1:37], a["eye"], a["size"])
            gap = margin.min((1, 2, 3))
            back = depth.min((1, 2))
            cost = (
                abs(ang[:, -1] - 91.0) / 14.0
                + np.maximum(2.0 - gap, 0) / 4
                + np.maximum(0.15 - back, 0) / 1.8
                + np.minimum(drift, 80)
                + np.maximum(force - 3.7, 0.0) / 3.0
                + (1 - frac) * 13.0
                + np.maximum(0.85 - dir[:, 2], 0) * 7.0
                + np.maximum(speed - 1.0, 0.0) * 12
                + np.maximum(between - 0.22, 0) * 40.0
                + np.maximum(overlap - 0.48, 0) * 9.0
            )
            out.append(
                np.column_stack(
                    [
                        cost,
                        ang[:, -1],
                        drift,
                        frac,
                        force,
                        gap,
                        back,
                        overlap,
                        between,
                        speed,
                        dir,
                        mid[:, -1],
                    ]
                )
            )
    return np.vstack(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("--n", type=int, default=60)
    p.add_argument("--jobs", type=int, default=6)
    a = p.parse_args()
    for path in a.paths:
        sc = scan(path, a.jobs, a.n)
        np.save(path.with_suffix(".npy"), sc)
        for i in sc[:, 0].argsort()[:5]:
            print(path.stem, i, *sc[i].round(3), flush=True)
