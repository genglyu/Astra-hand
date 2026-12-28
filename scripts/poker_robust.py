"""Refine one control trace on perturbed, unreset initial grasps. No contact feedback during playback."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
from poker import CACHE, ROOT
from poker_eval import PARAMS, SPEED, Rollout, coords, coverage, mj, model, orient
from poker_hold import HIGH, LOW, PRE, knots

PRIOR = ROOT / "controls/poker_prior.npz"
CONTROL = ROOT / "controls/poker.npz"
KEYS = ["q", "cmd", "eye", "R", "c", *PARAMS]


def read(path):
    with np.load(path) as f:
        return {k: f[k] for k in KEYS}


def start(a, offset):
    x = np.tile(np.r_[0.0, a["q"], np.zeros(34)], (len(offset), 1))
    xyz = offset @ a["R"][:, :2].T * 1.0e-3
    x[:, 23:26] += xyz
    x[:, 30:33] += xyz
    return x


def safe(s, r):
    speed = (np.max(np.abs(s[:, :, 37:59]), axis=1) / SPEED).max(1)
    overlap = -r[:, :, 0].min(1) * 1.0e3
    between = -r[:, :, -1].min(1) * 1.0e3
    force = r[:, :, 1:19:3].max((1, 2))
    return (
        12.0 * np.maximum(speed - 0.96, 0.0)
        + 6.0 * np.maximum(overlap - 0.33, 0.0)
        + 13.0 * np.maximum(between - 0.175, 0.0)
        + 0.038 * np.maximum(force - 10.0, 0.0)
    )


def target_loss(a, s, r, goal):
    last = s[:, -1]
    motion = last[:, 23:26] - goal[23:26]
    new = last[:, 30:33] - goal[30:33]
    m, axes, _corners = coords(last)
    gm, ga, _gc = coords(goal)

    def mismatch(x, scale):
        return np.log1p(np.sum((x / scale) ** 2, axis=-1))

    def heading(k):
        h = orient(last[:, k : k + 4], a["R"])
        g = orient(goal[k : k + 4], a["R"])
        return mismatch((h - g).reshape(-1, 9), 0.13)

    loss = (
        0.71 * mismatch(motion, 0.005)
        + 0.61 * mismatch(new, 0.005)
        + 0.96 * mismatch(m - gm, 0.005 * 1000)
    )
    loss += (
        0.36 * heading(26)
        + 0.42 * heading(33)
        + 0.41 * mismatch((axes - ga).reshape(-1, 9), 0.18)
    )
    loss += 0.28 * mismatch(last[:, 59:62] - goal[59:62], 0.53) + 0.22 * mismatch(
        last[:, 65:68] - goal[65:68], 0.49
    )
    loss += 0.18 * mismatch(last[:, 1:14] - goal[1:14], 0.071)
    dist = np.linalg.norm(m - gm, axis=1)
    head = np.degrees(np.arccos(np.clip(axes[:, 2, 2], -1.0, 1.0)))
    ok = (
        (dist < 5.0)
        & (np.linalg.norm(new, axis=1) < 0.008)
        & (abs(head - np.degrees(np.arccos(ga[2, 2]))) < 9.0)
    )
    return np.column_stack([np.minimum(loss + safe(s, r), 14.0), ok, dist, head])


def handoff(a, s, r, goal):
    sc = target_loss(a, s, r, goal)
    tick = np.arange(len(s[0]))
    red = np.where(r[:, :, 4] > 0.005, tick, -1).max(1)
    black = np.where(r[:, :, 13] > 0.005, tick, len(tick)).min(1)
    gap = (black - red - 1) * float(a["dt"]) * 1000
    valid = (gap > 0) & (black < len(tick))
    gap_cost = 0.98 * ~valid + 0.08 * np.minimum(20.0, np.maximum(1.0 - gap, 0.0))
    err = abs(gap - 12.0)
    extra = 0.15 * np.log1p((err / 8.0) ** 2)
    sc[:, 0] = sc[:, 0] * 0.68 + gap_cost + extra + np.maximum(0.15 - sc[:, 1], 0.0)
    sc[:, 1] *= valid
    return np.column_stack([sc, gap])


def performance(a, s, r, goal):
    t = round(0.002 / float(a["dt"]))
    z = s[:, -70 * t :: t * 10]
    _mid, axes, _pts = coords(z)
    margin, depth, _uv = coverage(z[..., 1:37], a["eye"], a["size"])
    edge = margin.min((1, 2, 3))
    back = depth.min((1, 2))
    angle = np.degrees(np.arccos(np.clip(axes[..., 2, 2], -1.0, 1.0)))
    dev = np.abs(angle - 91.0).max(1)
    heading = orient(z[..., 33:37], a["R"])[..., 2, 2].min(1)
    drift = (
        np.linalg.norm(
            np.ptp(z[:, :, [23, 24, 25, 30, 31, 32]], axis=1).reshape(-1, 2, 3), axis=2
        ).max(1)
        * 1.0e3
    )
    force = r[:, -51 * t :, [1, 7, 10, 13]]
    hold = (force > 0.005).mean(1)
    peak = force.mean(1).max(1)
    low = force.mean(1).min(1)
    penalty = safe(s, r)

    def fail(x):
        return np.log1p(np.maximum(0.0, x))

    cost = (
        0.58 * fail((1.6 - edge) / 2.0)
        + 0.61 * fail((0.6 - back) / 2.0)
        + 0.53 * fail((dev - 3.0) / 6.0)
    )
    cost += (
        0.38 * fail(drift / 0.8)
        + 0.26 * fail(peak - 4.0)
        + 0.29 * fail((0.23 - low) * 10)
        + 0.52 * fail((0.93 - heading) * 14.0)
    )
    cost += 1.12 * (1.0 - hold).sum(1) + 0.88 * penalty
    stable = (hold.min(1) > 0.90) & (dev < 14) & (heading > 0.85) & (drift < 2.45)
    good = stable & (edge > 0.0) & (back > -0.02) & (penalty < 1.8)
    cost += 0.65 * ~stable + 0.71 * ~good
    return np.column_stack(
        [np.minimum(cost, 11.0), good, stable, angle[:, -1], edge, back, drift, penalty]
    )


class Lab:
    def __init__(self, a, jobs):
        self.a = a
        self.m = model(**{k: a[k] for k in PARAMS}, audit="tips")
        self.ds = [mj.MjData(self.m) for _ in range(jobs)]
        self.lab = Rollout(nthread=jobs)
        self.step = round(0.002 / float(a["dt"]))
        self.chunk = jobs * 2

    def roll(self, x, u):
        return self.lab.rollout(self.m, self.ds, x, u.repeat(self.step, axis=-2))

    def advance(self, x, u):
        return np.vstack(
            [
                self.roll(x[i : i + self.chunk], u)[0][:, -1].copy()
                for i in range(0, len(x), self.chunk)
            ]
        )

    def evaluate(self, x, us, func, goal):
        ii, jj = np.indices([len(us), len(x)]).reshape(2, -1)
        stats = []
        for k in range(0, len(ii), self.chunk):
            j = slice(k, k + self.chunk)
            s, r = self.roll(x[jj[j]], us[ii[j]])
            stats.append(func(self.a, s, r, goal))
        return np.vstack(stats).reshape(len(us), len(x), -1)


def rank(sc, init=True):
    loss = sc[:, :, 0]
    score = loss.mean(1) + 0.18 * np.quantile(loss, 0.72, axis=1)
    if init:
        score += 0.22 * loss[:, 0] + 0.62 * (1.0 - sc[:, 0, 1])
    return score


def subset(rng, x, n):
    return x[
        np.r_[
            0, rng.choice(np.arange(1, len(x)), min(n - 1, len(x) - 1), replace=False)
        ]
    ]


def train(a, lab, o):
    CACHE.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(o.seed)
    clock = monotonic()
    ref = a["cmd"]
    lo = (PRE + o.cut) // 2
    hi = (PRE + o.length) // 2
    axes = np.array(o.axes)
    x0 = start(
        a, np.vstack([np.zeros(2), rng.uniform(-o.width, o.width, (o.n - 1, 2))])
    )
    x = lab.advance(x0, ref[:lo])
    base = ref[lo:hi].copy()
    if o.guide or o.handoff:
        target = lab.advance(x0[:1], read(o.reference)["cmd"][:hi])[0]
    else:
        target = None
    func = handoff if o.handoff else target_loss if o.guide else performance
    amp = np.array(
        [
            0.033,
            0.025,
            0.039,
            0.03,
            0.05,
            0.04,
            0.03,
            0.065,
            0.066,
            0.072,
            0.04,
            0.089,
            0.089,
        ]
    )[axes]
    weight = knots(o.length - o.cut, [0, *o.knots])
    original = [base]
    parents = original
    best = base
    archive = [base]
    history = []
    for k in range(o.rounds):
        candidates = list(parents)
        while len(candidates) < o.pop:
            trial = parents[len(candidates) % len(parents)].copy()
            if rng.uniform() < 0.12:
                trial = 0.68 * trial + 0.32 * parents[rng.integers(len(parents))]
            step = (
                rng.choice([0.032, 0.069, 0.12, 0.23, 0.44, 0.76, 1.1])
                * o.sigma
                * (1 - 0.4 * k / o.rounds)
            )
            delta = rng.normal(size=(len(o.knots), len(axes))) * amp * step
            if rng.random() < 0.58:
                delta[rng.random(len(delta)) < 0.56] = 0.0
            if rng.random() < 0.48:
                delta[:, rng.random(len(axes)) < 0.47] = 0.0
            if (o.guide or o.handoff) and rng.random() < 0.68:
                delta[-1] = 0.0
            if abs(delta).max() < 1.0e-10:
                continue
            trial[:, axes] += weight @ delta
            candidates.append(np.clip(trial, LOW, HIGH))
        us = np.array(candidates)
        small = subset(rng, x, o.batch if k < o.rounds * 0.8 else o.batch + 5)
        stats = lab.evaluate(small, us, func, target)
        order = rank(stats).argsort()
        parents = us[order[:4]]
        archive.append(parents[0])
        if k % 7 == 6 or k == o.rounds - 1 or k == 0:
            b = np.unique(np.stack([base, best, *parents, *archive[-7:]]), axis=0)
            check = lab.evaluate(subset(rng, x, o.check), b, func, target)
            order = rank(check).argsort()
            parents = b[order[:4]]
            best = parents[0]
            history.append(best)
            v = check[order[0]]
            print(
                k,
                round(monotonic() - clock, 1),
                v[:, 0].mean().round(2),
                v[:, 1].sum(),
                v[0].round(2),
                flush=True,
            )
            ctrl = ref.copy()
            ctrl[lo:hi] = best
            if not (o.guide or o.handoff):
                ctrl[hi:] = best[-1]
            np.savez_compressed(
                CACHE / f"robust{o.seed}.npz",
                **{**a, "cmd": ctrl},
                history=np.stack(history),
                lo=lo,
                hi=hi,
            )
    return best


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, default=PRIOR)
    ap.add_argument("--guide", action="store_true")
    ap.add_argument("--reference", type=Path, default=PRIOR)
    ap.add_argument("--handoff", action="store_true")
    ap.add_argument("--knots", nargs="+", type=int, default=[30, 63, 98, 135, 170])
    ap.add_argument("--axes", nargs="+", type=int, default=list(range(13)))
    for k, v in {
        "seed": 741,
        "jobs": 8,
        "n": 160,
        "pop": 16,
        "batch": 7,
        "check": 20,
        "rounds": 84,
        "cut": 118,
        "length": 446,
        "width": 0.225,
        "sigma": 1.0,
    }.items():
        ap.add_argument("--" + k, type=type(v), default=v)
    return ap


if __name__ == "__main__":
    o = parser().parse_args()
    a = read(o.source)
    lab = Lab(a, o.jobs)
    try:
        train(a, lab, o)
    finally:
        lab.lab.close()
