"""Maximize the minimum corner margin after the transfer, at a single predetermined viewpoint."""

import numpy as np
from poker_eval import coverage
from poker_hold import CACHE, camera, coords, orient, parser, score, search


def objective(s, r, Z, o):
    sc = score(s, r, Z, o)
    dt = round(0.002 / float(Z["dt"]))
    z = s[:, -84 * dt :: 7 * dt]
    q = z[..., 1:37]
    _mid, axes, _pts = coords(z)
    eyes = camera(Z["R"], Z["c"], o.sx, o.sy, r=650)
    margin, depth, _ = coverage(q, eyes, Z["size"])
    depth = depth.min((1, 2))
    short = margin.min((1, 2, 3))
    b = orient(q[..., 32:36], Z["R"])
    tilt = np.linalg.norm(b[:, :, 2, :2] - [o.sx * 0.75, o.sy * 0.53], axis=-1)
    angle = np.abs(np.degrees(np.arccos(np.clip(axes[:, :, 2, 2], -1.0, 1.0))) - 91)
    contact = r[:, -72 * dt :, [1, 7, 10, 13]]
    support = (contact > 0.02).mean(1)
    load = contact.mean(1).max(1)
    low = contact.mean(1).min(1)
    drift = (
        np.linalg.norm(
            np.ptp(z[:, :, [23, 24, 25, 30, 31, 32]], axis=1).reshape(-1, 2, 3), axis=2
        ).max(1)
        * 1000
    )

    def barrier(x):
        return np.log1p(np.maximum(0.0, x))

    cost = (
        0.36 * sc[:, 0]
        + 0.41 * barrier((5.0 - short) / 2.0)
        + 1.35 * barrier(0.7 - short)
        + 0.35 * barrier((2.0 - depth) / 2.0)
        + 0.65 * barrier(-depth)
    )
    cost += (
        0.44 * barrier((angle.mean(1) - 1.5) / 6.0)
        + 0.3 * barrier((angle.max(1) - 4.0) / 5.0)
        + 0.3 * tilt.mean(1)
    )
    cost += 0.48 * barrier(drift / 0.26) + 0.63 * barrier((drift - 1.0) / 2.0)
    cost += (
        0.31 * barrier(load - 3.5)
        + 0.37 * barrier((0.43 - low) * 6)
        + 2.4 * (1 - support).sum(1)
    )
    cost += 0.15 * barrier(sc[:, 20] - 10.0) + 2 * barrier((sc[:, 4] - 0.18) * 20)
    sc[:, 0] = cost
    sc[:, 9:14] = np.column_stack([short, depth, drift, low, load])
    return sc


if __name__ == "__main__":
    ap = parser()
    ap.set_defaults(
        seed=631,
        length=516,
        cut=274,
        knots=[38, 96, 138],
        sigma=0.49,
        thumb=0.95,
        sx=0.13,
        sy=0.34,
        source=CACHE / "hold621.npz",
        row=19,
        rounds=146,
    )
    search(ap.parse_args(), objective)
