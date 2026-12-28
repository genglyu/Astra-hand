"""Population search on all 22 joints. Fitness uses motor trajectories and free object physics."""

import argparse
import time
from pathlib import Path

import mujoco as mj
import numpy as np
from effort import WEIGHTS
from hand import ROOT, model
from learn import domain_model
from mujoco.rollout import Rollout
from spin import (
    CACHE,
    FWD,
    GROUPS,
    HIGH,
    LOW,
    PERIOD,
    POLE,
    SCALE,
    SETTLE,
    SPEED,
    cases,
    components,
    cycle,
    digits,
    initial,
    placement,
)

START = ROOT / "controls/spin_start.npz"
NORM = np.array([5.0, 0.6, 0.5, 2.0])
COL_NAMES = (
    "task",
    "passed",
    "net",
    "min_r",
    "mean_r",
    "reverse",
    "delta_mm",
    "depth_mm",
    "speed",
    "touch",
    "quality",
    "travel",
    "work",
    "torque2",
    "group",
)


def init_params(g, seed):
    p = np.load(START)["p"][g]
    rng = np.random.default_rng(seed)
    # Open every parked channel, including the thumb's five axes and the little finger CMC.
    idle = np.max(abs(p[1:]), axis=0) < 1e-8
    p[1:, idle] = rng.normal(size=(4, idle.sum())) * 0.15 * SCALE[idle]
    return p


def drive_terms(x0, s, u, r):
    n = s.shape[1] // PERIOD
    dq = np.diff(s[:, :, 1:23], prepend=x0[:, None, 1:23], axis=1)
    tau = r[:, :, 4:]
    travel = np.abs(dq).sum((1, 2)) / n
    work = np.maximum(dq * tau, 0).sum((1, 2)) / n
    force = np.einsum("ijk,ijk->i", tau, tau) * 0.001 / n
    amp = abs(np.diff(u[:, :PERIOD], axis=1, prepend=u[:, PERIOD - 1 : PERIOD])).sum(1)
    groups = np.stack([amp[:, g].sum(1) for g in GROUPS], axis=1)
    group = (groups / (0.25 + groups)).sum(1)
    return np.column_stack([travel, work, force, group])


def effort(stats):
    return (stats[..., -4:] / NORM) @ WEIGHTS


class Lab:
    def __init__(self, jobs):
        m = self.m = model(slug_mm=49, audit=True)
        m.opt.gravity[:] = 0, 0, -9.81
        assert m.nsensordata == 26 and np.all(m.actuator_gear[:, 0] == 1)
        self.ds = [mj.MjData(m) for _ in range(jobs)]
        self.pool = Rollout(nthread=jobs)
        self.chunk = jobs * 2
        self.env = [m] + [
            domain_model(m, mg, mu)
            for mg in (13, 14, 15)
            for mu in (0.65, 0.70, 0.75)
            if (mg, mu) != (14, 0.7)
        ]
        self.starts = {}

    def start(self, g, n, seed, nominal=True):
        z = cases(n, seed, nominal)
        domain = np.random.default_rng(seed + 52).integers(0, len(self.env), n)
        if nominal:
            domain[0] = 0
        ms = [self.env[j] for j in domain]
        rest = placement(g)[1]
        s, _ = self.pool.rollout(ms, self.ds, initial(g, z), np.tile(rest, (SETTLE, 1)))
        return s[:, -1].copy(), ms

    def batch(self, g, p, scenes, n):
        x, ms = scenes
        u = cycle(p)
        i, j = np.indices((len(p), len(ms))).reshape(2, -1)
        stats = []
        for pos in range(0, len(j), self.chunk):
            a, b = i[pos : pos + self.chunk], j[pos : pos + self.chunk]
            ctrl = np.tile(u[a], (1, n, 1))
            s, r = self.pool.rollout([ms[k] for k in b], self.ds, x[b], ctrl)
            stats.append(self.metrics(g, x[b], s, r, ctrl))
        return np.concatenate(stats).reshape(len(p), len(ms), -1)

    def metrics(self, g, x, s, r, u):
        nc = s.shape[1] // PERIOD
        cost = drive_terms(x, s, u, r)
        # Graded physical loss before binary validation. All checks are repeated at 1 kHz.
        a, c, phi, rad = components(s[:, 3::4, 1:30])
        phi0 = components(x[:, 1:30])[2]
        t = np.arange(4, s.shape[1] + 1, 4) / PERIOD
        turns = np.unwrap(phi - phi0[:, None], axis=1) / (2 * np.pi)
        err = np.abs(turns - t)
        e = err[:, PERIOD // 4 - 1 :: PERIOD // 4].max(1)
        reverse = np.maximum(0, -np.diff(turns, axis=1)).reshape(len(s), -1).sum(1) / nc
        rmin = rad.min(1)
        rmean = rad.mean(1)
        rcycle = rad.reshape(len(s), nc, -1).mean(2).min(1)
        low = rad.reshape(len(s), nc, -1).min(2)
        rgoal = 0.42
        goal = POLE * np.cos(rgoal) + np.sin(rgoal) * (
            FWD * np.cos(t[:, None] * 2 * np.pi)
            - np.array([0.0, 1.0, 0.0]) * np.sin(t[:, None] * 2 * np.pi)
        )
        orient = np.sum((a - goal) ** 2, axis=-1)
        anchor = components(placement(g)[0])[1] + np.array([-0.005, 0, -0.005])
        ends = c[:, PERIOD // 4 - 1 :: PERIOD // 4]
        dist = np.linalg.norm(ends - anchor, axis=-1) * 1e3
        wobble = np.linalg.norm(ends - ends[:, 0:1], axis=-1) * 1e3
        slip = dist.max(1)
        depth = -1.0e3 * r[:, :, 0].min(1)
        speed = (abs(s[:, :, 30:52]).max(1) / SPEED).max(1)
        touch = (r[:, :, 1] > 0.01).reshape(len(s), nc, -1).mean(2).min(1)
        local = np.maximum(0, 0.225 - low)
        regularity = (
            0.56 * np.log1p(15 * orient).mean(1)
            + 0.080 * np.log1p((dist / 4) ** 2).mean(1)
            + 0.14 * np.log1p((wobble / 2) ** 2).mean(1)
            + 0.07 * np.minimum(wobble[:, -1] / 4, 2.5)
            + 1.35 * np.minimum(err, 0.55).mean(1)
            + 0.67 * np.minimum(e, 0.6)
            + 1.4 * reverse
            + 1.7 * local.mean(1)
            + 1.6 * local.max(1)
            + 2.0 * np.maximum(0.365 - rcycle, 0)
            + 3.5 * np.maximum(0.978 - touch, 0.0)
            + 1.4 * np.maximum(depth - 0.88, 0.0)
            + 4.0 * np.maximum(speed - 0.94, 0.0)
        )
        good = (
            (e < 0.095)
            & (rmin > 0.105)
            & (rcycle > 0.29)
            & (depth < 1.3)
            & (speed < 1.0)
            & (touch > 0.90)
            & (slip < 17)
        )
        grade = (
            np.minimum(0.4, np.maximum(0, 0.145 - low) * 6)
            + 0.55 * (low < 0.08)
            + 0.65 * (err[:, PERIOD // 4 - 1 :: PERIOD // 4] > 0.12)
        ).mean(1)
        task = regularity + 0.25 * (~good) + grade
        result = np.column_stack(
            [
                np.minimum(task, 5.0),
                good,
                turns[:, -1],
                rmin,
                rmean,
                reverse,
                slip,
                depth,
                speed,
                touch,
                regularity,
                cost,
            ]
        )
        result[~np.isfinite(result).all(1)] = [
            8.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
            1000.0,
            10.0,
            4.0,
            0.0,
            10.0,
            *NORM,
        ]
        return result


def score(a, lam):
    obj = a[:, :, 0]
    weight = np.where(a[:, :, 1] > 0.5, effort(a), 1.0)
    return 0.82 * obj.mean(1) + 0.18 * obj.max(1) + lam * weight.mean(1)


def propose(elite, n, rng, f):
    out = []
    while len(out) < n:
        p = elite[len(out) % len(elite)].copy()
        branch = rng.random()
        mode = rng.integers(5)
        sl = GROUPS[mode]
        if branch < 0.13:
            p[1:, sl] = 0
            if rng.random() < 0.3:
                p[0, sl] = elite[0, 0, sl]
        elif branch < 0.20:
            j = rng.integers(22)
            p[1:, j] *= rng.choice([0.0, 0.6, 0.85])
        elif branch < 0.27:
            p[1:, sl] *= rng.uniform(0.85, 1.01)
        elif branch < 0.33:
            # Whole-finger reopen, including alternate static configurations.
            p[0, sl] = np.clip(
                p[0, sl]
                + rng.normal(size=p[0, sl].shape) * SCALE[sl] * rng.uniform(0.05, 4),
                LOW[sl],
                HIGH[sl],
            )
            if rng.random() < 0.5:
                p[1:, sl] = (
                    rng.normal(size=p[1:, sl].shape)
                    * SCALE[sl]
                    * rng.uniform(0.01, 1.5)
                )
        elif branch < 0.41:
            p = (p + elite[rng.integers(len(elite))]) * 0.5
        else:
            amp = np.max(abs(p[1:]), axis=0)
            active = amp > 1e-9
            if rng.random() < 0.16 or not np.any(active):
                active[:] = True
            if rng.random() < 0.58:
                ids = np.where(active)[0]
                live = rng.choice(
                    ids, size=rng.integers(1, min(len(ids), 5) + 1), replace=False
                )
                active[:] = False
                active[live] = True
            width = rng.choice([0.012, 0.03, 0.055, 0.1, 0.20, 0.38]) * f
            v = rng.normal(size=p.shape) * width * SCALE
            if rng.random() < 0.25:
                v[1:] = 0
            if rng.random() < 0.24:
                p[1:, active] *= rng.uniform(0.91, 1.0)
            p[:, active] += v[:, active]
        p[0] = np.clip(p[0], LOW - SCALE * 1.5, HIGH + SCALE * 1.5)
        out.append(p)
    return np.concatenate([elite, out], axis=0)


def search(lab, g, lam, opt):
    tic = time.monotonic()
    seed = opt.seed + g * 20000
    rng = np.random.default_rng(seed)
    p = init_params(g, seed)
    hist = []
    elite = p[None]
    path = opt.out / f"{g}_{lam:g}.npz"
    for step in range(opt.rounds):
        prog = step / opt.rounds
        n, k = (
            (3, 4)
            if prog < 0.22
            else ((4, 5) if prog < 0.55 else ((5, 7) if prog < 0.8 else (6, 10)))
        )
        population = propose(
            elite, opt.population + 1 - len(elite), rng, 1.0 - prog * 0.8
        )
        if step == 0:
            for j, sl in enumerate(GROUPS):
                population[j + 1] = p
                population[j + 1, 1:, sl] = 0
            population[6] = np.load(START)["p"][g]
        mat = lab.batch(g, population, lab.start(g, k, seed + step), n)
        order = score(mat, lam).argsort()
        _, indices = np.unique(population[order], axis=0, return_index=True)
        elite = population[order[np.sort(indices)[:5]]]
        best = order[0]
        hist.append(elite[0])
        if step % 5 == 0 or step == opt.rounds - 1:
            print(
                g,
                lam,
                step,
                f"{time.monotonic() - tic:.1f}s",
                "ok",
                mat[best, :, 1].sum(),
                k,
                "r,work,tr",
                mat[best][:, [3, 12, 11]].mean(0).round(3),
                digits(cycle(elite[0])),
                flush=True,
            )
            np.savez_compressed(path, hist=hist, elite=elite)
    candidates = np.unique(
        np.concatenate([elite, np.array(hist)[::3], p[None]]), axis=0
    )
    stats = lab.batch(g, candidates, lab.start(g, opt.val, seed + 2222), opt.turns)
    idx = np.lexsort((score(stats, lam), -stats[:, :, 1].sum(1)))
    np.savez_compressed(
        path,
        hist=hist,
        elite=elite,
        p=candidates[idx],
        stats=stats[idx],
        penalty=lam,
        seed=seed,
        columns=COL_NAMES,
    )
    print(
        "VAL",
        g,
        lam,
        float(stats[idx[0], :, 1].mean()),
        stats[idx[0]].mean(0).round(3),
        digits(cycle(candidates[idx[0]])),
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=18)
    ap.add_argument("--rounds", type=int, default=80)
    ap.add_argument("--population", type=int, default=27)
    ap.add_argument("--val", type=int, default=32)
    ap.add_argument("--turns", type=int, default=10)
    ap.add_argument("--seed", type=int, default=48917)
    ap.add_argument("--gaps", type=int, nargs="+", default=[1, 0, 2])
    ap.add_argument("--penalties", type=float, nargs="+", default=[0.68, 0.0])
    ap.add_argument("--out", type=Path, default=CACHE / "training")
    opt = ap.parse_args()
    opt.out.mkdir(parents=True, exist_ok=True)
    lab = Lab(opt.jobs)
    try:
        for lam in opt.penalties:
            for g in opt.gaps:
                search(lab, g, lam, opt)
    finally:
        lab.pool.close()
