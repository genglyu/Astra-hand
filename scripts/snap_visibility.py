"""Perspective visibility from a fixed audience position. Ray tests use the hand's visual meshes."""

from time import monotonic

import mujoco as mj
import numpy as np

TARGET = np.array([6.0, 12.0, 0.0])
DIST = 535.0


def camera(R, c, a, b, r=DIST):
    center = c + R @ TARGET
    direction = R @ np.array([a, b, 1.0])
    return (center + r * direction / np.linalg.norm(direction)) * 0.001


def query(m, d, eye, vec):
    target = np.ascontiguousarray(vec)
    count = np.prod(target.shape[:-1])
    geom = np.empty(count, dtype=np.int32)
    dist = np.empty(count)
    mj.mj_multiRay(
        m,
        d,
        eye,
        target.ravel(),
        np.array([1, 1, 0, 0, 0, 0], dtype=np.uint8),
        1,
        -1,
        geom,
        dist,
        None,
        int(count),
        2.0,
    )
    return geom.reshape(target.shape[:-1])


def faces(m, d, eye, n=18, edge=True):
    # Sample each potentially visible plane of a box. Its solid angle sets the contribution.
    out = []
    for name in ("red", "black"):
        j = m.geom(name).id
        geom = d.geom(j)
        rot = geom.xmat.reshape(3, 3)
        rays = []
        area = []
        width = m.geom_size[j]
        rel = (eye - geom.xpos) @ rot
        for k in [2, 1, 0] if edge else [2]:
            a, b = (k + 1) % 3, (k + 2) % 3
            if abs(rel[k]) <= width[k]:
                continue
            nu = rot[:, k] * np.sign(rel[k])
            va, vb = [max(round(n * width[t] / width[0]), 2) for t in (a, b)]
            grid = [(np.arange(t) + 0.5) * 2.0 / t - 1.0 for t in (va, vb)]
            x, y = np.meshgrid(*grid)
            pts = (
                geom.xpos
                + width[k] * nu
                + (x.ravel() * width[a])[:, None] * rot[:, a]
                + (y.ravel() * width[b])[:, None] * rot[:, b]
            )
            delta = pts - eye
            norm = np.linalg.norm(delta, axis=1)
            uv = delta / norm[:, None]
            patch = 4.0 * width[a] * width[b] / len(uv)
            rays.append(uv)
            area.append(-(uv @ nu) * patch / norm**2)
        full = np.concatenate(area)
        seen = query(m, d, eye, np.vstack(rays)) == j
        face_size = len(rays[0]) if abs(rel[2]) > width[2] else 0
        out.append(
            [
                full[seen].sum(),
                full.sum(),
                np.sum(full[:face_size] * seen[:face_size]),
                full[:face_size].sum(),
                rel[2] / np.linalg.norm(rel),
            ]
        )
    return np.array(out)


def scan(m, d, R, c, n=17):
    a, b = np.meshgrid(np.linspace(-0.65, 0.85, n), np.linspace(-0.65, 0.85, n))
    rows = []
    for u, v in zip(a.ravel(), b.ravel()):
        eye = camera(R, c, u, v)
        r, f = faces(m, d, eye, 11)
        ratio = r[0] / max(1.0e-12, f[0])
        normal = f[4]
        total = f[2] / max(f[3], 1.0e-10)
        loss = (
            ratio
            + 0.15 * max(0.0, 0.94 - normal)
            + 0.12 * max(0, 0.77 - total)
            + 0.004 * (u * u + v * v)
        )
        rows.append([loss, u, v, ratio, normal, total, r[4], r[2] / max(1.0e-10, f[0])])
    return np.asarray(rows)


if __name__ == "__main__":
    import sys

    from snap import CACHE, explicit
    from snap_hide import expand, world

    for seed in sys.argv[1:]:
        tic = monotonic()
        z = np.load(CACHE / f"check{seed}.npz")
        opt, _ = expand(int(np.load(CACHE / f"fold{seed}.npz")["parent"]))
        m, _, _, R, c = world(opt)
        d = explicit(m, z["qpos"][-1])
        p = scan(m, d, R, c, 19)
        ix = p[:, 0].argsort()[:5]
        print(seed, round(monotonic() - tic, 1), p[ix].round(4), flush=True)
        np.savez_compressed(CACHE / f"view{seed}.npz", points=p)
