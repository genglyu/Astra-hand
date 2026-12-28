"""Contact curriculum and supervision labels. qpos of the pen stays here."""

import argparse
import time
from pathlib import Path

import numpy as np
from hand import ROOT
from pen_lab import WORK
from pick_lab import DONE, Jig, path, trial
from pick_shape import load
from spin import SPEED

MODEL = ROOT / "models/grip_reflex.npz"
DATA = WORK / "pickup.npz"
STAMPS = np.r_[
    np.arange(285, 415, 10),
    np.arange(415, 560, 5),
    np.arange(560, 820, 10),
    840,
    900,
    960,
    1000,
]
HIST = np.array([0, 6, 16, 36])


def draw(rng, n, bench, grips, miss=0.14, stress=0.3):
    wide = rng.random(n) < stress

    def vary(a, b):
        return rng.uniform(-1, 1, n) * np.where(wide, b, a)

    mode = rng.random(n)
    height = vary(0.38, 0.92)
    offset = vary(2.4, 5)
    tilt = vary(1.7, 6.0)
    axial = vary(25, 45)
    fail = mode < miss
    offset[fail] = rng.choice([-1, 1], fail.sum()) * rng.uniform(10, 46, fail.sum())
    mass = 14.0 + vary(4.0, 7.0)
    com = vary(15.8, 18.0)
    mu = 0.7 + vary(0.21, 0.33)
    f = 0.75 + vary(0.28, 0.43)
    f[mode > 0.86] = rng.uniform(0.14, 0.49, (mode > 0.86).sum())
    bias = rng.normal(0.0, 0.00035, (n, 13))
    delay = rng.integers(0, 7, n)
    ms = bench.prepare(np.c_[mass, com, mu, np.full(n, 0.325)])
    for i, m in enumerate(ms):
        k = rng.uniform(-0.065, 0.065, 22)
        m.actuator_gainprm[:22, 0] = bench.gain * (1 + k)
        m.actuator_biasprm[:22, 1] = -m.actuator_gainprm[:22, 0]
        m.geom("barrel").solref[0] = rng.uniform(0.0026, 0.0042)
        m.geom("table").friction[0] = rng.uniform(0.38, 0.86)
    angles = rng.choice(list(grips), n)
    initial = np.stack(
        [
            trial(grips[a], y, p, t, h)
            for a, y, p, t, h in zip(angles, offset, axial, tilt, height)
        ]
    )
    config = np.stack(
        [angles, mass, com, mu, height, offset, axial, tilt, f, delay], axis=-1
    )
    return ms, initial, config, bias


def labels(st, r, x):
    p = st[:, :, 24:27] * 1e3
    z = p[:, :, 2]
    axis = st[:, :, 27:31]
    q0 = x[:, None, 27:31]
    (axis * q0).sum(-1)
    # For a directed thin shaft, ignore free spin about its own long axis.
    w, a, b, c = np.moveaxis(axis, -1, 0)
    heading = np.stack(
        [2 * (a * c + w * b), 2 * (b * c - w * a), 1 - 2 * (a * a + b * b)], axis=-1
    )
    speed = (np.abs(st[:, :, 32:54]) / SPEED).max(axis=(1, 2))
    depth = -r[:, :, 0].min(axis=1) * 1e3
    terminal = z[:, -180:].min(1)
    height = terminal > 75.0
    angle = np.abs(heading[:, -180:, 2]).max(1)
    drift = np.linalg.norm((p[:, -1] - p[:, -180]), axis=1)
    tip = r[:, :, -3:] > 0.095
    support = (tip[:, -180:, 0] & (tip[:, -180:, 1] | tip[:, -180:, 2])).mean(axis=1)
    secure = (
        height
        & (angle < 0.19)
        & (support > 0.85)
        & (drift < 3)
        & (depth < 1.3)
        & (speed < 1)
    )
    return np.c_[secure, height, terminal, speed, depth, support, angle, drift], tip


def collect(n, seed, jobs, dest):
    rng = np.random.default_rng(seed)
    grips = load()
    bench = Jig(jobs)
    db = {}
    started = time.monotonic()
    try:
        for start in range(0, n, 64):
            count = min(64, n - start)
            ms, x, conf, bias = draw(rng, count, bench, grips)
            u = np.stack(
                [path(grips[a], bench.weight, h, f) for a, h, f in conf[:, [0, 4, 8]]]
            )
            u[:, :, :22] = u[:, :, :22].clip(*bench.limits.T)
            delayed = u.copy()
            delayed[:, :, :22] = u[
                np.arange(count)[:, None],
                np.maximum(0, np.arange(DONE) - conf[:, 9:10].astype(int)),
                :22,
            ]
            st, r = bench.run(ms, x, delayed)
            stats, touch = labels(st, r, x)
            idx = STAMPS[:, None] - HIST - 1
            assert idx.min() >= 0 and idx.max() < DONE
            readings = (
                st[:, idx, 2:15]
                + bias[:, None, None]
                + rng.normal(0, 0.00040, (count, *idx.shape, 13))
            )
            bits = touch[:, idx]
            for k, v in {
                "config": conf,
                "observed": readings,
                "report": stats,
                "sw": bits,
            }.items():
                db.setdefault(k, []).append(
                    np.asarray(v, dtype=np.uint8 if k == "sw" else np.float32)
                )
            if start % (64 * 12) == 0:
                print(
                    start + count,
                    round(time.monotonic() - started, 2),
                    np.vstack(db["report"])[:, :2].mean(axis=0).round(3),
                    flush=True,
                )
    finally:
        bench.close()
    dest.parent.mkdir(exist_ok=True, parents=True)
    np.savez(dest, **{k: np.concatenate(v) for k, v in db.items()}, t=STAMPS, h=HIST)


def check(dest):
    with np.load(dest) as z:
        conf = z["config"]
        report = z["report"]
    for angle in np.unique(conf[:, 0]):
        idx = conf[:, 0] == angle
        normal = (
            idx
            & (abs(conf[:, 5]) <= 2.4)
            & (abs(conf[:, 4]) <= 0.4)
            & (abs(conf[:, 6]) <= 25)
            & (conf[:, 8] >= 0.5)
        )
        print(
            angle,
            idx.sum(),
            report[idx, :2].mean(0).round(3),
            normal.sum(),
            report[normal, :2].mean(0).round(3),
            report[idx, 3:5].max(0).round(3),
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", type=Path, default=DATA)
    ap.add_argument("--seed", type=int, default=7315049)
    ap.add_argument("--n", type=int, default=12288)
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if not args.check:
        collect(args.n, args.seed, args.jobs, args.file)
    check(args.file)
