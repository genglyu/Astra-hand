"""Carry the pair through the critical handoff with less sliding and lower impact.

Sample whole-stack offsets only before the initial grip. Optimize an open-loop
motor spline on the same unsensed trials for every candidate in a generation.
"""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
from poker_hold import HIGH, LOW, SPEED, coords, knots, orient
from poker_play import occlusion
from poker_robust import CACHE, CONTROL, Lab, read, start, subset


def score(a, s, r, target, t0, t1, impact=0.45):
    per = round(0.001 / float(a["dt"]))
    ticks = (np.arange(s.shape[1]) + 1) / per + t0
    tips = r[:, :, 1:19:3].reshape(len(s), len(ticks), 2, 3)
    forces = np.maximum(tips, 0.0).sum(-1)
    peak = forces.max((1, 2))
    high = (np.abs(s[:, :, 37:59]).max(1) / SPEED).max(1)
    overlap = -r[:, :, 0].min(1) * 1000.0
    clash = -r[:, :, -1].min(1) * 1000.0
    over = (
        np.maximum(0.0, clash - 0.15) * 11.0
        + np.maximum(high - 0.925, 0.0) * 13.0
        + np.maximum(0.0, overlap - 0.38) * 6.0
    )
    shock = np.maximum(peak - 15.0, 0.0) * 0.027 + np.maximum(peak - 32.0, 0.0) * 0.024
    t = np.arange(1, len(ticks) + 1)[None, :, None]
    gap = (t - np.maximum.accumulate(t * (forces > 0.005), axis=1)).max(1) / per
    lost = (forces < 0.005).mean(1).sum(1)
    drag = 0.2 * np.maximum(gap - 11, 0.0).sum(1) / 13.0 + 0.46 * lost
    transfer = np.zeros(len(s))
    if t0 <= 316:
        old = np.where(tips[:, :, 0, 1] > 0.005, ticks, -1).max(1)
        new = np.where(tips[:, :, 1, 1] > 0.005, ticks, t1).min(1)
        transfer = (new <= old) * 1.8 + (new >= t1) * 2.0 + 0.007 * abs(new - old - 15)

    def varying(x):
        return np.log1p((x * x).sum(axis=-1))

    # Match absolute and relative geometry of the physical nominal trajectory.
    # The rounded front card is checked from the fixed spectator's eye.
    ix = np.flatnonzero((ticks >= t1 - 26) & (ticks % 6 == 0))
    end = s[:, ix]
    ref = target[:, ix]
    position = 0.0
    for j, scale in [(23, 0.0036), (30, 0.003)]:
        position += 0.23 * varying((end[..., j : j + 3] - ref[..., j : j + 3]) / scale)
        rotation = orient(end[..., j + 3 : j + 7], a["R"])
        head = orient(ref[..., j + 3 : j + 7], a["R"])
        position += 0.17 * varying(
            ((rotation - head) / 0.125).reshape(len(s), len(ix), 9)
        )
    point, axes, pts = coords(end)
    center, rot, ideal = coords(ref)
    position += 0.24 * varying((point - center) / 3.0) + 0.23 * varying(
        ((axes - rot) / 0.108).reshape(len(s), len(ix), 9)
    )
    position += 0.18 * varying((pts - ideal) / 4.0).mean(-1)
    distance = position.mean(1)
    risk = 0.35 * over + impact * shock + drag + transfer
    speed = varying(
        (s[:, -1, 59:] - target[:, -1, 59:])
        / [0.4, 0.4, 0.4, 11, 11, 11, 0.35, 0.35, 0.35, 11, 11, 11]
    )
    if t1 < 555:
        pose = distance + 0.145 * speed
        ok = (distance < 1.48) & (transfer < 0.7) & (over < 0.64)
        cost = pose + risk + 0.24 * ~ok
        return np.column_stack(
            [cost, ok, distance, peak, high, clash, transfer, gap, lost]
        )
    z = s[:, max(0, round((min(t1 - 40, 650) - t0) * per) - 1) :: per * 6]
    margin, depth = occlusion(z[..., 1:37], a["eye"], a["size"])
    edge = margin.min(1)
    behind = depth.min(1)
    angle = np.degrees(np.arccos(np.clip(coords(z)[1][..., 2, 2], -1.0, 1.0)))
    dev = abs(angle - 91.0).max(1)
    pinch = (
        (tips[:, -40 * per :].reshape(len(s), -1, 6)[:, :, [0, 2, 3, 4]] > 0.005)
        .mean(1)
        .min(1)
    )

    def deficit(u):
        return np.log1p(np.maximum(u, 0.0))

    complete = (
        (pinch > 0.8)
        & (dev < 11.0)
        & (edge > 0)
        & (behind > 0.0)
        & (over < 0.95)
        & (transfer < 0.7)
    )
    fail = (
        0.65 * deficit((1.4 - edge) / 1.8)
        + 0.49 * deficit((1.95 - behind) / 2.5)
        + 0.52 * deficit((dev - 2.5) / 6.0)
    )
    cost = (
        0.31 * distance
        + 0.055 * speed
        + fail
        + 0.67 * ~complete
        + 0.62 * (1.0 - pinch)
        + risk
    )
    return np.column_stack(
        [
            np.minimum(cost, 12.0),
            complete,
            edge,
            behind,
            dev,
            peak,
            high,
            clash,
            transfer,
            gap,
            pinch,
            distance,
        ]
    )


def train(o):
    a = read(o.source)
    ref = read(o.reference)
    lo, hi = o.start // 2, o.stop // 2
    assert (
        o.start % 2 == o.stop % 2 == 0
        and o.start < o.stop
        and o.knots[-1] < o.stop - o.start
    )
    rng = np.random.default_rng(o.seed)
    lab = Lab(a, o.jobs)
    tic = monotonic()
    folder = CACHE / f"transfer{o.seed}.npz"
    CACHE.mkdir(exist_ok=True, parents=True)
    try:
        x0 = start(
            a, np.vstack([np.zeros(2), rng.uniform(-o.width, o.width, (o.n - 1, 2))])
        )
        x = lab.advance(x0, a["cmd"][:lo])
        goal = lab.roll(x0[:1], ref["cmd"][:hi])[0][:, lo * lab.step :].copy()
        base = a["cmd"][lo:hi]
        amp = np.array(
            [
                0.03,
                0.023,
                0.035,
                0.04,
                0.045,
                0.062,
                0.037,
                0.084,
                0.09,
                0.085,
                0.063,
                0.078,
                0.093,
            ]
        )
        K = knots(o.stop - o.start, [0, *o.knots, o.stop - o.start])[:, :-1]

        def objective(a, s, r, goal):
            return score(a, s, r, goal, o.start, o.stop, o.impact)

        def ranks(v):
            err = v[:, :, 0]
            return (
                err.mean(1)
                + 0.16 * np.quantile(err, 0.75, axis=1)
                + 0.17 * err[:, 0]
                + 0.35 * (1.0 - v[:, 0, 1])
                - 0.63 * v[:, :, 1].mean(1)
            )

        pool = [base]
        best = base
        archive = []
        history = []
        for i in range(o.rounds):
            batch = list(pool)
            while len(batch) < o.pop:
                u = batch[len(batch) % len(pool)].copy()
                step = (
                    o.sigma
                    * rng.choice([0.019, 0.036, 0.069, 0.13, 0.23, 0.4, 0.78, 1.2])
                    * (1 - 0.53 * i / o.rounds)
                )
                if rng.uniform() < 0.25:
                    w = rng.random()
                    u = w * u + (1 - w) * pool[rng.integers(len(pool))]
                change = rng.normal(size=(K.shape[1], 13)) * step * amp
                if rng.uniform() < 0.74:
                    change[rng.random(len(change)) < 0.56] = 0
                if rng.uniform() < 0.53:
                    change[:, rng.random(13) < 0.56] = 0
                if not np.any(change):
                    continue
                u[:, :13] += K @ change
                batch.append(np.clip(u, LOW, HIGH))
            batch = np.stack(batch)
            small = subset(rng, x, o.batch + int(6 * i / o.rounds))
            v = lab.evaluate(small, batch, objective, goal)
            pool = batch[ranks(v).argsort()[:4]]
            archive.append(pool[0])
            if i % 10 == 9 or i == 0 or i == o.rounds - 1:
                batch = np.unique([*pool, base, best, *archive[-10:]], axis=0)
                test = subset(rng, x, o.check)
                check = lab.evaluate(test, batch, objective, goal)
                order = ranks(check).argsort()
                pool = batch[order[:4]]
                best = pool[0]
                hist = check[order[0]]
                history.append(best)
                print(
                    i,
                    round(monotonic() - tic, 2),
                    round(hist[:, 0].mean(), 3),
                    int(hist[:, 1].sum()),
                    hist[0].round(2),
                    flush=True,
                )
                cmd = a["cmd"].copy()
                cmd[lo:hi] = best
                np.savez_compressed(
                    folder, **{**a, "cmd": cmd}, history=np.stack(history), lo=lo, hi=hi
                )
    finally:
        lab.lab.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, default=CONTROL)
    ap.add_argument("--reference", type=Path, default=CONTROL)
    ap.add_argument("--knots", type=int, nargs="+", default=[9, 18, 28, 40, 56, 75, 96])
    for k, v in {
        "jobs": 10,
        "n": 256,
        "batch": 9,
        "check": 42,
        "rounds": 112,
        "pop": 17,
        "seed": 782,
        "sigma": 0.36,
        "impact": 0.45,
        "start": 304,
        "stop": 448,
        "width": 0.215,
    }.items():
        ap.add_argument("--" + k, type=type(v), default=v)
    train(ap.parse_args())
