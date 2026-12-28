"""Sequential shooting for a bidirectional knuckle roll. Only motor targets are optimized."""

import argparse
from pathlib import Path
from time import monotonic

import mujoco as mj
import numpy as np
from hand import axis
from mujoco.rollout import Rollout
from spin import HIGH, LOW, SPEED
from tricks import CACHE, FE, LOCAL, SPLAY, local, specimen, walk_hand, walk_pose

PATH = [0, 1, 2, 3, 2, 1, 0]
COUNT = 6
PRE = 140
KNOTS = np.arange(0, 421, 70)
SPAN = 580
WEIGHTS = np.maximum(0.0, 1.0 - abs(np.arange(2, SPAN + 2, 2)[:, None] - KNOTS) / 70)
WEIGHTS[:, -1] = np.maximum(
    WEIGHTS[:, -1], (np.arange(2, SPAN + 2, 2) >= KNOTS[-1]).astype(float)
)
REST = np.array([0.30, 0.36, 0.245, 0.145])
POSES = np.array(
    [
        [0.30, 0.06, 0.31, 0.27, -0.21, 0.17, 0.19, 0.23],
        [0.43, 0.36, 0.30, 0.25, -0.24, -0.095, 0.235, 0.265],
        [0.4, 0.44, 0.245, 0.22, -0.19, -0.155, -0.02, 0.272],
        [0.4, 0.4, 0.32, 0.145, -0.18, -0.095, -0.025, 0.276],
        [0.36, 0.36, 0.245, 0.28, -0.24, -0.21, 0.123, 0.265],
        [0.38, 0.36, 0.33, 0.23, -0.28, 0.045, 0.215, 0.235],
        [0.3, 0.40, 0.28, 0.22, -0.17, 0.115, 0.18, 0.23],
    ]
)
POS = np.array([-0.033, -0.0107, 0.0110, 0.0375, 0.0125, -0.0107, -0.031])


def endpoint(j):
    u = walk_hand()
    u[FE] = POSES[j, :4]
    u[SPLAY] = POSES[j, 4:]
    return u


def start():
    u = endpoint(0)
    return walk_pose(u, POS[0], 0.032), np.tile(u, (PRE, 1))


def blueprint(j, prev):
    a, b = PATH[j : j + 2]
    d = b - a
    n = len(KNOTS)
    end = endpoint(j + 1)
    base = np.linspace(prev, end, n)
    # Lift the next finger beside the rim, sweep it in, lower the rim and complete the flip.
    A = FE[a]
    B = FE[b]
    x, y = prev[A + 1], prev[B + 1]
    h = (x + y) * 0.5
    base[1:-1, A] = REST[a] + np.array([0.0, 0.024, 0.04, -0.05, -0.06])
    base[1:-1, A + 1] = x + d * np.array([0.025, 0.065, 0.105, 0.16, 0.16])
    base[1:-1, B] = REST[b] + np.array([-0.43, -0.48, -0.17, 0.23, 0.09])
    base[1:-1, B + 1] = [
        y - 0.06 * d,
        h - 0.02 * d,
        h - 0.052 * d,
        h - 0.064 * d,
        h - 0.04 * d,
    ]
    base = np.clip(base, LOW, HIGH)
    base[0] = prev
    return base


def quality(s, read, j, ctrl):
    d = PATH[j + 1] - PATH[j]
    t = np.arange(4, SPAN + 1, 4)
    z = s[:, 3::4]
    a = axis(z[:, :, 26:30]) @ LOCAL.T * (-1.0) ** j
    c = local(z[:, :, 23:26]) * 1000
    phi = np.unwrap(np.arctan2(d * a[:, :, 0], a[:, :, 2]), axis=1)
    k = np.clip((t - 188.0) / 212.0, 0.0, 1.0)
    k = k**2 * (3.0 - 2.0 * k)
    x = 1000 * (POS[j] + k * (POS[j + 1] - POS[j]))
    h = 11.6 + 5.0 * np.sin(k * np.pi)
    err = np.stack(
        [
            (c[:, :, 0] - x) / 10.0,
            (c[:, :, 1] - 32.0) / 7.0,
            (c[:, :, 2] - h) / 9.0,
            1.05 * (phi - k * np.pi),
            a[:, :, 1] * 2.0,
        ],
        axis=2,
    )
    tr = np.log1p(np.sum(err**2, axis=2)).mean(1)
    end = c[:, -1]
    rad = np.hypot(a[:, :, 0], a[:, :, 2]).min(1)
    reverse = np.maximum(0.0, -np.diff(phi, axis=1)).sum(1)
    slip = np.linalg.norm(np.ptp(c[:, -23:], axis=1), axis=-1)
    speed = (np.abs(s[:, :, 30:52]).max(1) / SPEED).max(1)
    depth = -read[:, :, 0].min(1) * 1e3
    load = read[:, :, 1]
    touch = load > 0.005
    settled = touch[:, -70:].mean(1)
    # Long gaps in support must not turn this into a throw.
    gaps = np.maximum.accumulate(np.where(touch, np.arange(SPAN) + 1, 0), axis=1)
    longest = (np.arange(SPAN) + 1 - gaps).max(1)
    terms = np.stack(
        [
            (end[:, 0] - x[-1]) / 3.0,
            (end[:, 1] - 32.0) / 3.0,
            (end[:, 2] - h[-1]) / 3.3,
            (phi[:, -1] - np.pi) * 4.0,
            a[:, -1, 1] * 4.0,
        ],
        axis=1,
    )
    final = np.log1p(np.sum(terms**2, axis=1))
    drift = np.abs(np.ptp(phi[:, -23:], axis=1))
    velocity = np.linalg.norm(s[:, -1, 52:55], axis=1)
    effort = np.abs(np.diff(ctrl[:, ::4], axis=1)).sum((1, 2))
    success = (
        (abs(phi[:, -1] - np.pi) < 0.23)
        & (abs(end[:, 0] - x[-1]) < 4)
        & (abs(end[:, 1] - 32) < 6)
        & (abs(end[:, 2] - 11.6) < 5.0)
        & (np.abs(a[:, -1, 1]) < 0.33)
        & (settled > 0.85)
        & (slip < 1.5)
        & (depth < 1.0)
        & (speed < 0.98)
        & (rad > 0.75)
        & (longest < 65)
    )
    penalty = (
        1.65 * final
        + 0.7 * tr
        + 0.3 * np.log1p(slip * 1.2)
        + 0.48 * np.log1p(velocity * 50)
        + 0.34 * np.log1p(drift * 6.0)
        + 0.11 * reverse
        + 2 * np.maximum(0.87 - rad, 0.0)
        + 1.8 * np.maximum(0.0, 0.92 - settled)
        + 0.90 * (1 - touch.mean(1))
        + 0.015 * np.maximum(0.0, longest - 16)
        + 3.2 * np.maximum(depth - 0.43, 0.0)
        + 6.0 * np.maximum(speed - 0.90, 0.0)
        + 0.022 * effort
        + 0.025 * np.maximum(load.max(1) - 8.0, 0.0)
        + 0.33 * (~success)
    )
    return np.column_stack(
        [
            penalty,
            success,
            end,
            phi[:, -1],
            rad,
            slip,
            settled,
            longest,
            depth,
            speed,
            touch.mean(1),
            reverse,
        ]
    )


def solve(lab, j, x, prev, opt, code):
    import cma

    base = blueprint(j, prev)
    ids = np.r_[FE[PATH[j : j + 2]], SPLAY[PATH[j : j + 2]]]
    scale = np.array([0.115, 0.12, 0.072, 0.073])
    seed = opt.seed + 91 * j + 1031 * code
    gen = np.random.default_rng(seed)
    n = opt.population
    std = opt.std
    base[1:-1, ids] += gen.normal(size=(len(base) - 2, 4)) * scale * 0.20
    es = cma.CMAEvolutionStrategy(
        np.zeros((len(base) - 1) * 4), std, {"seed": seed, "popsize": n, "verbose": -9}
    )
    best = np.inf
    tic = monotonic()
    for it in range(opt.rounds):
        ps = np.asarray(es.ask())
        q = np.tile(base, (n, 1, 1))
        q[:, 1:, ids] += ps.reshape(n, -1, 4) * scale
        q = np.clip(q, LOW, HIGH)
        ctrl = (WEIGHTS @ q).repeat(2, axis=1)
        s, r = lab.roll(x, ctrl)
        result = quality(s, r, j, ctrl)
        loss = result[:, 0] + 0.008 * np.mean(ps**2, axis=1)
        es.tell(ps, loss)
        i = np.argmin(loss)
        if loss[i] < best:
            best = loss[i]
            chosen = (result[i].copy(), ctrl[i].copy(), s[i, -1].copy())
            if result[i, 1] or it % 8 == 0:
                print(
                    "step",
                    j,
                    "try",
                    code,
                    "gen",
                    it,
                    round(monotonic() - tic, 1),
                    chosen[0].round(3),
                    flush=True,
                )
        if it > 50 and best < opt.threshold and chosen[0][1]:
            break
    print("best", j, code, chosen[0].round(3), flush=True)
    return chosen


class Lab:
    def __init__(self, kind, jobs):
        self.m = specimen(kind, True)
        self.ds = [mj.MjData(self.m) for _ in range(jobs)]
        self.pool = Rollout(nthread=jobs)

    def roll(self, x, u):
        return self.pool.rollout(self.m, self.ds, x, u)


def run(lab, opt):
    q, ctrl = start()
    info = []
    if opt.resume:
        with np.load(opt.resume) as src:
            ctrl = src["ctrl"][: PRE + opt.begin * SPAN]
            info = list(src["info"][: opt.begin])
            assert np.array_equal(q, src["q"])
    x0 = np.r_[0.0, q, np.zeros(28)]
    x = lab.roll(x0, ctrl)[0][0, -1].copy()
    for j in range(len(info), min(opt.end, COUNT)):
        best = None
        for k in range(opt.tries):
            z = solve(lab, j, x, ctrl[-1], opt, k)
            if (
                best is None
                or z[0][1] > best[0][1]
                or z[0][1] == best[0][1]
                and z[0][0] < best[0][0]
            ):
                best = z
            if best[0][1] and best[0][0] < opt.threshold:
                break
        info.append(best[0])
        ctrl = np.vstack([ctrl, best[1]])
        x = best[2]
        np.testing.assert_allclose(lab.roll(x0, ctrl)[0][0, -1], x, atol=1e-10)
        np.savez_compressed(opt.out, q=q, ctrl=ctrl, info=np.asarray(info))
        if not best[0][1] and not opt.allow:
            break


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=72)
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--population", type=int, default=30)
    ap.add_argument("--rounds", type=int, default=100)
    ap.add_argument("--tries", type=int, default=3)
    ap.add_argument("--std", type=float, default=0.92)
    ap.add_argument("--threshold", type=float, default=1.15)
    ap.add_argument("--allow", action="store_true")
    ap.add_argument("--resume", type=Path)
    ap.add_argument("--begin", type=int, default=0)
    ap.add_argument("--end", type=int, default=6)
    ap.add_argument("--out", type=Path, default=CACHE / "plan.npz")
    opt = ap.parse_args()
    opt.out.parent.mkdir(parents=True, exist_ok=True)
    lab = Lab("walk", opt.jobs)
    try:
        run(lab, opt)
    finally:
        lab.pool.close()


def polish(path, out, rounds=85, jobs=8):
    """Refine the final catch from the achieved fifth transfer, without changing its incoming state."""
    import cma

    lab = Lab("walk", jobs)
    try:
        with np.load(path) as z:
            ctrl = z["ctrl"]
            q = z["q"]
            stats = z["info"]
        x = lab.roll(np.r_[0.0, q, np.zeros(28)], ctrl[:-SPAN])[0][0, -1].copy()
        base = ctrl[-SPAN:]
        ids = np.array([5, 6, 9, 10])
        es = cma.CMAEvolutionStrategy(
            np.zeros(12), 0.14, {"seed": 119, "popsize": 24, "verbose": -9}
        )
        winner = base.copy()
        best = stats[-1, 0]
        for it in range(rounds):
            z = np.asarray(es.ask())
            u = np.tile(base, (len(z), 1, 1))
            u[:, :, ids] += (
                WEIGHTS[:, 4:]
                @ (z.reshape(-1, 3, 4) * np.array([0.051, 0.055, 0.058, 0.040]))
            ).repeat(2, axis=1)
            u = np.clip(u, LOW, HIGH)
            s, r = lab.roll(x, u)
            result = quality(s, r, 5, u)
            val = result[:, 0] + 0.002 * np.sum(z * z, axis=1)
            es.tell(z, val)
            i = val.argmin()
            if val[i] < best:
                stats[-1] = result[i]
                best = val[i]
                winner = u[i].copy()
                print("Catch", it, stats[-1].round(3), flush=True)
        np.savez_compressed(
            out, q=q, ctrl=np.vstack([ctrl[:-SPAN], winner]), info=stats
        )
    finally:
        lab.pool.close()
