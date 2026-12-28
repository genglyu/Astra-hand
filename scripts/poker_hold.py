"""Search for the second pinch. All offsets are motor commands, never card poses."""

import argparse
import time
from itertools import product
from pathlib import Path

import mujoco as mj
import numpy as np
from mujoco.rollout import Rollout
from poker import CACHE, HIGH, LOW, PRE, SPEED, H, W, model, orient
from snap_play import PARAMS
from snap_search import split
from snap_visibility import camera


def source(path, row=0):
    with np.load(path) as z:
        v = {k: z[k] for k in ["q", "R", "c", *PARAMS[1:]]}
        size = z["size"] if "size" in z else np.array([W, H, z["thick"]])
        if "items" in z:
            cmd = (
                z["items"][row]
                if "prefix" not in z
                else np.vstack([z["prefix"], z["items"][row]])
            )
        else:
            cmd = z["cmd"]
        eye = z["eye"] if "eye" in z else camera(v["R"], v["c"], 0.0, 0.22, r=650)
    return dict(**v, size=size, cmd=cmd, eye=eye)


def extend(cmd, n):
    return np.vstack([cmd, np.tile(cmd[-1], (max(n - len(cmd), 0), 1))])[:n]


def knots(T, k):
    t = np.arange(0, T, 2)
    return np.array([np.interp(t, k, row) for row in np.eye(len(k))[1:]]).T


def shape(p, K, base):
    amps = np.array(
        [
            0.033,
            0.035,
            0.055,
            0.045,
            0.062,
            0.06,
            0.043,
            0.09,
            0.096,
            0.13,
            0.075,
            0.144,
            0.189,
        ]
    )
    delta = K @ p.reshape(len(p), -1, 13) * amps
    u = np.tile(base, (len(p), 1, 1))
    u[:, :, :13] += delta
    return np.clip(u, LOW, HIGH)


CORNERS = np.array(list(product([-0.5, 0.5], [-0.5, 0.5], [0.0]))) * [W, H, 0.0]


def coords(s):
    a = orient(s[..., 26:30], np.eye(3))
    b = orient(s[..., 33:37], np.eye(3))
    tr = b.swapaxes(-2, -1)
    rel = a @ tr
    mid = np.einsum("...j,...ji->...i", (s[..., 23:26] - s[..., 30:33]) * 1e3, tr)
    return mid, rel, mid[..., None, :] + CORNERS @ rel


def score(s, r, Z, o):
    R, c = Z["R"], Z["c"]
    t = round(0.002 / float(Z["dt"]))
    z = s[:, t - 1 :: t]
    x, n, y, v = split(z, R, c)
    speed = (np.abs(s[:, :, 37:59]).max(1) / SPEED).max(1)
    overlap = -r[:, :, 0].min(1) * 1000.0
    between = -r[:, :, -1].min(1) * 1000.0
    signal = r[:, :, 1:19:3]
    power = signal.max((1, 2))
    portion = (signal[:, -27 * t :, :] > 0.012).mean(1)
    contact = signal[:, -27 * t :, :].mean(1)
    thumb, red, black, support = (
        portion[:, 0],
        portion[:, 2],
        portion[:, 4],
        portion[:, 3],
    )

    def norm(v, w, den):
        return np.log1p(np.sum(((v - w) / den) ** 2, axis=-1))

    mid, axes, pts = coords(z[:, [-24, -12, -1]])
    turn = np.degrees(np.arccos(np.clip(axes[:, -1, 2, 2], -1.0, 1.0)))
    ctrl = (
        6.0 * np.maximum(speed - 0.94, 0.0)
        + 4.2 * np.maximum(overlap - 0.30, 0.0)
        + 5.0 * np.maximum(between - 0.16, 0.0)
    )
    ctrl += 0.03 * np.maximum(power - 12.0, 0.0) + 0.10 * np.maximum(
        contact.max(1) - 4.0, 0.0
    )
    dist = norm(mid, [-11.0, -19.0, -47.0], [18.0, 13.0, 16.0])
    target = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    align = norm(axes, target, [0.57, 0.31, 0.37]).mean(2)
    near = pts[:, :, :2, 2].max(2)
    penalty = (
        np.log1p(np.maximum(near + 0.4, 0.0) / 8.0) + 0.6 * np.maximum(near, 0.0) / 23.0
    )
    below = np.maximum(pts[:, :, :2, 1].max(2) + 32.0, 0.0)
    # The front short edge must clear the bottom of the shown card before passing it.
    avoid = np.minimum(np.maximum(near + 0.4, 0.0), below)
    screen = pts[..., :2] - pts[..., 2:] * np.array([o.sx, o.sy])
    miss = np.maximum(abs(screen) - [W * 0.5 - 3, H * 0.5 - 2.0], 0.0)
    lack = np.log1p(np.max(miss, axis=(2, 3)) / 9.0)
    path = (
        0.9 * dist
        + 0.94 * align
        + o.depth * penalty
        + 0.36 * np.log1p(avoid / 6.0)
        + 0.42 * lack
    )
    loss = ctrl + 0.54 * path.mean(1) + 0.65 * path[:, -1]
    loss += 0.45 * norm(y[:, -1], [44.0, 33.0, 1.0], [22.0, 20.0, 24.0]) + 0.67 * norm(
        v[:, -1], [0.03, -0.02, 0.98], [0.64, 0.59, 0.53]
    )
    loss += 0.19 * norm(y, [44.5, 31.7, 0.0], [16.0, 17.0, 22.0]).mean(1) + 0.35 * norm(
        n[:, -1], [0.0, -1.0, 0.0], [0.6, 0.47, 0.59]
    )
    loss += (
        0.93 * (1 - red)
        + 1.18 * (1 - black)
        + 1.02 * (1 - support)
        + o.thumb * (1 - thumb)
        + 0.27 * portion[:, 1]
        + 0.15 * portion[:, 5]
    )
    stability = np.linalg.norm(x[:, -1] - x[:, -15], axis=1) + np.linalg.norm(
        y[:, -1] - y[:, -15], axis=1
    )
    loss += 0.18 * np.log1p(stability / 3.0)
    return np.column_stack(
        [
            loss,
            turn,
            speed,
            overlap,
            between,
            mid[:, -1],
            near[:, -1],
            lack[:, -1],
            stability,
            v[:, -1],
            contact,
            power,
            portion,
        ]
    )


def search(o, func=score):
    CACHE.mkdir(parents=True, exist_ok=True)
    import cma

    start = time.monotonic()
    Z = source(o.source, o.row)
    m = model(**{k: Z[k] for k in PARAMS}, audit="tips")
    nstep = round(0.002 / float(Z["dt"]))
    ds = [mj.MjData(m) for _ in range(o.jobs)]
    cut = (PRE + o.cut) // 2
    ref = extend(Z.pop("cmd"), (PRE + o.length) // 2)
    prefix = ref[:cut]
    base = ref[cut:]
    K = knots(o.length - o.cut, [0, *o.knots])
    with Rollout(nthread=o.jobs) as lab:
        s, r = lab.rollout(
            m, ds, np.r_[0.0, Z["q"], np.zeros(m.nv)], prefix.repeat(nstep, axis=0)
        )
        state = s[0, -1].copy()
        es = cma.CMAEvolutionStrategy(
            np.zeros(13 * K.shape[1]),
            o.sigma,
            {"seed": o.seed, "popsize": o.pop, "verbose": -9},
        )
        library = []
        best = np.inf
        for k in range(o.rounds):
            p = np.array(es.ask())
            u = shape(p, K, base)
            s, r = lab.rollout(m, ds, state, u.repeat(nstep, axis=1))
            sc = func(s, r, Z, o)
            loss = sc[:, 0] + 0.018 * (p * p).mean(1)
            es.tell(p, loss)
            ids = loss.argsort()
            for j in ids[:3]:
                library.append((loss[j], p[j], sc[j]))
            if loss[ids[0]] < best:
                best = loss[ids[0]]
                a = sc[ids[0]]
                print(
                    k,
                    round(time.monotonic() - start, 1),
                    *a[:14].round(3),
                    "contact",
                    *a[-6:].round(2),
                    flush=True,
                )
            if k % 20 == 19 or k + 1 == o.rounds:
                cap = sorted(library, key=lambda item: item[0])[:95]
                moves = shape(np.stack([v1 for _, v1, _ in cap]), K, base)
                np.savez_compressed(
                    CACHE / f"hold{o.seed}.npz",
                    items=moves,
                    **Z,
                    prefix=prefix,
                    stats=[s1 for _, _, s1 in cap],
                    **{k: str(v) if k == "source" else v for k, v in vars(o).items()},
                )


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, default=CACHE / "pull603.npz")
    p.add_argument("--knots", type=int, nargs="+", default=[36, 78, 134])
    for k, v in {
        "seed": 611,
        "row": 0,
        "rounds": 183,
        "jobs": 5,
        "pop": 28,
        "cut": 60,
        "length": 244,
        "sigma": 0.86,
        "depth": 1.0,
        "thumb": 0.57,
        "sx": 0.0,
        "sy": 0.22,
    }.items():
        p.add_argument("--" + k, type=type(v), default=v)
    return p


if __name__ == "__main__":
    search(parser().parse_args())
