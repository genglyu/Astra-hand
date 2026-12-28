"""Offline labels for a periodic, camera-corrected skill. Inference uses no labels."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
from optics import RIG
from spin import (
    HIGH,
    LOW,
    PERIOD,
    SCALE,
    SETTLE,
    SPEED,
    cases,
    components,
    cycle,
    digits,
    end_ramp,
    initial,
    placement,
)
from spin_camera import VIEW
from spin_train import Lab, drive_terms, effort

LAGS = np.array([100, 60, 20])
DURATION = PERIOD


def state(s):
    q = s[..., 1:30]
    a, c, _phi, _r = components(q)
    return np.concatenate([c * 1000, a, s[..., 52:55]], axis=-1)


def project(q):
    from hand import axis

    a = axis(q[..., 25:])
    pts = q[..., None, 22:25] + a[..., None, :] * np.array([-0.06, 0.06])[:, None]
    return RIG[VIEW].project(pts)


def reset(lab, g, n, seed):
    z = cases(n, seed, True)
    domain = np.random.default_rng(seed + 44).integers(0, len(lab.env), n)
    domain[0] = 0
    ms = [lab.env[j] for j in domain]
    s, _ = lab.pool.rollout(
        ms, lab.ds, initial(g, z), np.tile(placement(g)[1], (SETTLE, 1))
    )
    return s[:, -1].copy(), domain, s[:, -1 - LAGS, 1:30].copy()


def gather(lab, g, p, n, steps, seed):
    u = cycle(p)
    x, domain, q = reset(lab, g, n, seed)
    rows = []
    for k in range(steps):
        next_x = []
        next_q = []
        keep = []
        for j in range(0, len(x), lab.chunk):
            ii = np.arange(j, min(j + lab.chunk, len(x)))
            m = [lab.env[b] for b in domain[ii]]
            s, r = lab.pool.rollout(m, lab.ds, x[ii], u)
            _a, c, phi, rad = components(s[:, 3::4, 1:30])
            startang = components(x[ii, 1:30])[2]
            turn = np.unwrap(phi - startang[:, None], axis=1)[:, -1] / (2 * np.pi)
            ok = (
                (abs(turn - 1.0) < 0.24)
                & (abs(phi[:, -1]) < 0.9)
                & (rad.min(1) > 0.025)
                & (r[:, :, 1].max(1) > 0.05)
                & (
                    np.linalg.norm(c[:, -1] - components(placement(g)[0])[1], axis=1)
                    < 0.020
                )
            )
            next_x.append(s[:, -1].copy())
            next_q.append(s[:, -1 - LAGS, 1:30].copy())
            keep.append(ok)
        rows.append((x, domain, q, k))
        keep = np.concatenate(keep)
        if keep.sum() == 0:
            break
        x, domain, q = np.vstack(next_x)[keep], domain[keep], np.vstack(next_q)[keep]
    x, d, q, step = zip(*rows)
    return (
        np.vstack(x),
        np.concatenate(d),
        np.vstack(q),
        np.repeat(step, [len(r) for r in x]),
    )


def candidates(g, p, n, rng):
    live = np.flatnonzero(abs(p[1:]).max(0) > 1.0e-9)
    u = cycle(p)[::2]
    t = np.arange(len(u)) * 2
    sigma = np.where(np.isin(np.arange(22), live), 1.0, 0.3)
    bank = [u]
    for i in range(n - 1):
        count = rng.choice([1, 2, 3, 4, 8])
        axes = live if rng.random() < 0.82 else np.arange(22)
        idx = rng.choice(axes, size=min(count, len(axes)), replace=False)
        width = rng.choice([80, 120, 180, 240, 320, 420])
        ctr = rng.uniform(width / 2, PERIOD - width / 2)
        env = 0.5 * (
            1.0 + np.cos(np.pi * np.clip((t - ctr) / (0.5 * width), -1.0, 1.0))
        )
        effect = (
            rng.normal(size=len(idx))
            * SCALE[idx]
            * sigma[idx]
            * rng.choice([0.08, 0.20, 0.42, 0.8, 1.25])
        )
        trial = u.copy()
        trial[:, idx] += env[:, None] * effect
        bank.append(np.clip(trial, LOW, HIGH))
    return np.stack(bank).repeat(2, axis=1)


def brake_candidates(g, p, n, rng):
    """Transition from a moving hand to a final resting pose, optimized against incoming states."""
    b = placement(g)[1]
    u = cycle(p)
    cols = np.where(np.max(abs(p[1:]), axis=0) > 1.0e-8)[0]
    out = [end_ramp(u[-1], b)]
    for k in range(n - 1):
        target = b.copy()
        active = cols if rng.random() < 0.86 else np.arange(22)
        target[active] = rng.choice([b, u[0], u[-60], u[-90], 0.5 * (b + u[-90])])[
            active
        ]
        target[active] += (
            rng.normal(size=len(active)) * SCALE[active] * rng.uniform(0.15, 2.0)
        )
        dur = int(rng.choice([24, 40, 56, 80, 96, 112, 148, 188, 226]))
        tail = end_ramp(u[-1], np.clip(target, LOW, HIGH), dur)
        pre = rng.integers(0, 3)
        if pre:
            v = dur // 2
            mid = (
                (0.5 - 0.5 * np.cos(np.linspace(0, 2 * np.pi, v)))[:, None]
                * rng.normal(size=22)
                * SCALE
                * rng.uniform(0.4, 1.4)
            )
            tail[: 2 * v, active] += mid.repeat(2, axis=0)[:, active]
        out.append(np.clip(tail, LOW, HIGH))
    return np.stack(out)


def metrics(x, s, r, u, target, braking):
    _a, c, phi, rad = components(s[:, 3::4, 1:30])
    phi0 = components(x[:, 1:30])[2]
    ang = np.unwrap(np.column_stack([phi0, phi]), axis=1)
    t = ang / (2 * np.pi)
    turns = t[:, -1]
    radius = rad.min(1)
    depth = -1000.0 * r[:, :, 0].min(1)
    speed = (np.abs(s[:, :, 30:52]).max(1) / SPEED).max(1)
    touch = (r[:, :, 1] > 0.005).mean(1)
    fault = (speed >= 0.991) | (depth > 1.2) | (radius < 0.092)
    margin = (
        6.0 * np.maximum(0.0, 0.15 - radius)
        + 6.0 * np.maximum(0.0, speed - 0.925)
        + 1.6 * np.maximum(depth - 0.9, 0.0)
    )
    if braking:
        delta = np.linalg.norm(np.ptp(c[:, -125:], axis=1), axis=1) * 1000
        angular = np.ptp(t[:, -125:], axis=1) * 360
        fault |= (
            (np.abs(turns) > 0.047) | (delta > 2.0) | (angular > 7) | (touch < 0.975)
        )
        loss = (
            margin
            + 0.26 * np.log1p(delta)
            + 0.28 * np.log1p(angular)
            + 3.0 * np.minimum(abs(turns), 0.5)
            + 0.6 * np.max(abs(t), axis=1)
        )
        loss += 5.0 * np.maximum(0.0, 0.98 - touch) + 0.03 * np.minimum(
            50.0, np.linalg.norm(c[:, -1] - c[:, 0], axis=1) * 1000
        )
        dq = np.diff(s[:, :, 1:23], prepend=x[:, None, 1:23], axis=1)
        work = np.maximum(0.0, dq * r[:, :, 4:]).sum((1, 2))
        loss += 0.25 * work + 0.022 * np.abs(dq).sum((1, 2))
    else:
        delta = state(s[:, -1]) - target
        dist = np.sum((delta[:, :6] / [2.4, 1.6, 1.8, 0.15, 0.16, 0.17]) ** 2, axis=1)
        reverse = np.maximum(0.0, -np.diff(t, axis=1)).sum(1)
        fault |= (
            (np.abs(turns - 1.0) > 0.10)
            | (touch < 0.915)
            | (rad.mean(1) < 0.29)
            | (reverse > 0.18)
        )
        loss = (
            margin
            + 0.56 * np.log1p(dist)
            + 1.9 * reverse
            + 5.0 * np.maximum(0.969 - touch, 0.0)
        )
        loss += (
            np.maximum(0.0, 0.195 - radius) * 4.0
            + np.maximum(0.37 - rad.mean(1), 0.0) * 1.5
        )
        loss += np.minimum(1.0, abs(turns - 1.0)) * 2.5 + 0.43 * effort(
            drive_terms(x, s, u, r)
        )
    loss = np.minimum(14.0, loss + 3.5 * fault)
    return np.column_stack([loss, ~fault, turns, radius, speed, depth, touch])


def scorebank(lab, states, env, bank, goal, brake=False):
    ids, actions = np.indices((len(states), len(bank))).reshape(2, -1)
    out = []
    for pos in range(0, len(ids), lab.chunk):
        i = ids[pos : pos + lab.chunk]
        models = [lab.env[j] for j in env[i]]
        ctrl = bank[actions[pos : pos + lab.chunk]]
        s, r = lab.pool.rollout(models, lab.ds, states[i], ctrl)
        out.append(metrics(states[i], s, r, ctrl, goal, brake))
    return np.concatenate(out).reshape(len(states), len(bank), -1)


def select(mat, k):
    s = np.log(0.14 + mat[:, :, 0])
    best = s[:, 0].copy()
    keep = [0]
    for _ in range(k - 1):
        gains = np.maximum(0.0, best[:, None] - s).mean(0)
        gains[keep] = -np.inf
        j = int(gains.argmax())
        keep.append(j)
        best = np.minimum(best, s[:, j])
    return keep


def learn(lab, g, p, opt):
    begin = monotonic()
    rng = np.random.default_rng(opt.seed)
    prefix = opt.out
    prefix.mkdir(exist_ok=True, parents=True)
    print("Gather", g, digits(cycle(p)), flush=True)
    x, e, q, step = gather(lab, g, p, opt.initial, 12, opt.seed)
    middle = (step >= 2) & (step <= 5)
    goal = np.median(state(x[middle]), axis=0)
    if opt.target:
        goal[:3] = opt.target
    np.savez_compressed(
        prefix / "drive.npz", p=p, g=g, x=x, e=e, q=q, step=step, goal=goal
    )
    print("states", len(x), "med", goal.round(3), flush=True)
    for stop in (False, True):
        rows = np.flatnonzero(step > 0)
        take = rng.choice(rows, opt.screen, replace=False)
        src = (brake_candidates if stop else candidates)(g, p, opt.candidates, rng)
        result = scorebank(lab, x[take], e[take], src, goal, stop)
        keep = select(result, opt.keep)
        # Preserve the best single command for the clock-only ablation.
        default = int(result[:, :, 0].mean(0).argmin())
        if default not in keep:
            keep[-1] = default
        bank = src[keep]
        print(
            "bank",
            stop,
            round(monotonic() - begin, 2),
            keep,
            "default",
            keep.index(default),
            "pass",
            result[:, :, 1].mean(0).max(),
            result[:, keep, 1].max(1).mean(),
            flush=True,
        )
        ids = rng.choice(rows, min(opt.labels, len(rows)), replace=False)
        labels = scorebank(lab, x[ids], e[ids], bank, goal, stop)
        np.savez_compressed(
            prefix / ("brake.npz" if stop else "steer.npz"),
            ids=ids,
            bank=bank,
            labels=labels,
            default=keep.index(default),
            keep=keep,
            screen=result,
        )
        print(
            "labels",
            stop,
            len(ids),
            round(monotonic() - begin, 2),
            labels[:, :, 1].mean(0).max(),
            labels[:, :, 1].max(1).mean(),
            flush=True,
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("source", type=Path)
    ap.add_argument("gap", type=int)
    ap.add_argument("out", type=Path)
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--labels", type=int, default=1600)
    ap.add_argument("--initial", type=int, default=320)
    ap.add_argument("--candidates", type=int, default=148)
    ap.add_argument("--screen", type=int, default=56)
    ap.add_argument("--keep", type=int, default=14)
    ap.add_argument("--seed", type=int, default=4724)
    ap.add_argument("--row", type=int, default=0)
    ap.add_argument("--target", nargs=3, type=float)
    opt = ap.parse_args()
    p = np.load(opt.source)["p"]
    lab = Lab(opt.jobs)
    try:
        learn(lab, opt.gap, p[opt.row] if p.ndim == 3 else p, opt)
    finally:
        lab.pool.close()
