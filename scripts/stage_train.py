"""Optimize an in-place stage toss with an open hand underneath the returning prop."""

import argparse
from time import monotonic

import numpy as np
from hand import axis
from spin import HIGH, LOW, SPEED
from tricks import CACHE, DIP, FE, PIP, SPLAY, toss_hand, toss_pose
from walk_train import Lab

PRE = 170
DUR = 1160


def start(kind):
    u = toss_hand()
    xyz = (0.181, 0.018, 0.006) if kind == "toss" else (0.175, 0.0, 0.008)
    return toss_pose(u, *xyz), np.tile(u, (PRE, 1))


def action(kind, p, nt=DUR):
    coin = kind == "toss"
    t = np.arange(0, nt, 2)[None, :, None]
    u = np.tile(toss_hand(), (len(p), t.size, 1))
    a = p[:, None, :]
    on = a[:, :, :4] * 5 + np.array([5, 6, 10, 8])
    off = a[:, :, 4:8] * 6 + np.array([36, 29, 25, 22])
    f = np.clip((t - on) / 6.0, 0.0, 1.0) * np.clip((off + 6 - t) / 6.0, 0.0, 1.0)
    rise = np.clip((t - 125) / 85.0, 0.0, 1.0)
    close = np.clip((t - 384) / 145.0, 0.0, 1.0)
    tgt = a[:, :, 8:12] * 0.25 + (
        [0.92, 0.69, 0.30, 0.27] if coin else [1.08, 0.76, 0.12, 0.10]
    )
    pip = a[:, :, 12:16] * 0.3 + [0.72, 0.45, 0.25, 0.21]
    u[:, :, FE] += f * (np.maximum(tgt, 0.0) + 0.135) + 0.135 * rise + 0.32 * close
    u[:, :, SPLAY] = a[:, :, 16:20] * 0.037 * f
    u[:, :, PIP] = f * pip + 0.17 * rise + 0.9 * close
    u[:, :, DIP] = 0.06 * rise + 0.50 * close
    return np.clip(u, LOW, HIGH).repeat(2, axis=1)


def direction(q, kind):
    if kind == "toss":
        return axis(q)
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack(
        [2 * (x * y - w * z), 1.0 - 2 * (x * x + z * z), 2 * (y * z + w * x)], axis=-1
    )


def world_w(q, v):
    b = np.cross(q[..., 1:], v)
    return v + 2 * (q[..., 0:1] * b + np.cross(q[..., 1:], b))


def air_metrics(p, v, w, n, touch):
    h = p[..., 0]
    top = h.argmax(axis=1)
    tick = np.arange(h.shape[1])
    i = np.arange(len(h))
    first = np.max(np.where((tick <= top[:, None]) & touch, tick + 1, 0), axis=1)
    last = np.min(
        np.where((tick >= top[:, None]) & touch, tick - 1, len(tick) - 1), axis=1
    )
    last = np.maximum(last, first)
    first = np.minimum(first, len(tick) - 1)
    last = np.minimum(last, len(tick) - 1)
    flying = (tick >= first[:, None]) & (tick <= last[:, None])
    omega = world_w(v, w)
    normal_spin = omega - n * np.sum(n * omega, axis=2, keepdims=True)
    axis_w = np.sum(normal_spin * flying[:, :, None], axis=1) * 0.001
    count = np.linalg.norm(axis_w, axis=1) / (2 * np.pi)
    path = (
        np.sum(np.linalg.norm(normal_spin, axis=2) * flying, axis=1)
        * 0.001
        / (2 * np.pi)
    )
    return i, top, first, last, count, path, p[i, last], p[i, top], axis_w


def evaluate(kind, s, r, full=False):
    p = s[:, :, 23:26]
    q = s[:, :, 26:30]
    n = direction(q, kind)
    touch = r[:, :, 1::3].sum(axis=2) > 0.005
    _i, _top, first, last, turn, path, landing, apex, axis_w = air_metrics(
        p, q, s[:, :, 55:58], n, touch
    )
    speed = (abs(s[:, :, 30:52]).max(1) / SPEED).max(1)
    depth = -1e3 * r[:, :, 0].min(1)
    flight = last - first
    coin = kind == "toss"
    # Goal is a controlled vertical flourish, followed by an in-hand catch of the stage piece.
    # Return near the cupped hand at 0.02 m above the base.
    phase = (
        np.minimum(abs(turn - 1), 0.75 * abs(turn - 1.5)) if coin else abs(turn - 1.0)
    )
    rise = apex[:, 0]
    end = p[:, -1]
    wobble = np.linalg.norm(np.ptp(p[:, -200:], axis=1), axis=1) * 1e3
    catch = touch[:, -175:].mean(1)
    landing_dev = np.linalg.norm(
        (landing - [0.016, 0.005, 0.128]) * [50, 45, 31], axis=1
    )
    v = axis_w / np.maximum(np.linalg.norm(axis_w, axis=1, keepdims=True), 1.0e-6)
    loss = (
        1.2 * np.log1p(landing_dev**2)
        + 1.25 * np.log1p(((rise - 0.119) / 0.030) ** 2)
        + 0.75 * np.log1p(((flight - 290) / 65.0) ** 2)
        + 1.35 * np.log1p((phase * 6) ** 2)
        + 1.2 * np.abs(path - turn) * 3.0
        + 1.0 * np.maximum(speed - 0.945, 0.0) * 20.0
        + 0.75 * np.maximum(depth - 0.84, 0.0) * 4.0
        + np.maximum(0.0, 0.096 - rise) * 16.0
        + 0.8 * (1.0 - abs(v[:, 2])) * (not coin)
        + 0.4 * np.log1p(((apex[:, 1] - 0.007) * 30) ** 2)
    )
    if full:
        held = (
            (end[:, 0] > 0.0)
            & (end[:, 0] < 0.09)
            & (np.abs(end[:, 1]) < 0.07)
            & (end[:, 2] > 0.03)
            & (end[:, 2] < 0.19)
        )
        loss += (
            1.65 * np.log1p(wobble)
            + 0.55
            * np.log1p(
                np.linalg.norm((end - [0.03, 0.0, 0.105]) * [21, 19, 14], axis=1) ** 2
            )
            + 2.0 * (1.0 - catch)
            + 4.0 * (~held)
        )
    return np.column_stack(
        [
            loss,
            rise * 1e3,
            turn,
            path,
            flight,
            speed,
            depth,
            landing * 1000,
            end * 1000,
            catch,
            wobble,
        ]
    )


def train(kind, opt):
    import cma

    q, pre = start(kind)
    if kind == "prop":
        q[23:25] = opt.across, opt.long
    lab = Lab(kind, opt.jobs)
    try:
        x = lab.roll(np.r_[0.0, q, np.zeros(28)], pre)[0][0, -1].copy()
        prior = np.zeros(20)
        if kind == "prop" and opt.long > 0.178:
            prior[8:12] = 0.8, 0.1, -1.6, -1.6
            prior[12:16] = 0.36, -0.2, -1.3, -1.0
        es = cma.CMAEvolutionStrategy(
            prior, 0.78, {"seed": opt.seed, "popsize": opt.population, "verbose": -9}
        )
        tic = monotonic()
        library = []
        best = np.inf
        for j in range(opt.rounds):
            p = np.array(es.ask())
            u = action(kind, p, 395)
            s, r = lab.roll(x, u)
            scores = evaluate(kind, s, r)
            val = scores[:, 0]
            if kind == "prop":
                val = val + 5.0 * np.abs(scores[:, 2] - 1.0)
            es.tell(p, val)
            idx = val.argsort()[:4]
            library.extend(p[idx])
            if val[idx[0]] < best:
                best = val[idx[0]]
                if j % 3 == 0:
                    print(
                        kind,
                        j,
                        round(monotonic() - tic, 1),
                        scores[idx[0], :10].round(3),
                        flush=True,
                    )
        pool = np.array(library)
        batch = opt.jobs * 3
        findings = []
        for i in range(0, len(pool), batch):
            s, r = lab.roll(x, action(kind, pool[i : i + batch]))
            findings.extend(evaluate(kind, s, r, True))
        findings = np.array(findings)
        order = np.argsort(
            findings[:, 0]
            + (6.0 * np.abs(findings[:, 2] - 1.0) if kind == "prop" else 0.0)
        )
        ctrl = np.vstack([pre, action(kind, pool[order[:1]])[0]])
        np.savez_compressed(
            opt.out / (kind + str(opt.seed) + ".npz"),
            q=q,
            ctrl=ctrl,
            params=pool[order],
            results=findings[order],
        )
        print(
            "Final",
            kind,
            round(monotonic() - tic, 1),
            findings[order[0]].round(4),
            flush=True,
        )
    finally:
        lab.pool.close()


if __name__ == "__main__":
    opt = argparse.ArgumentParser()
    opt.add_argument("--seed", type=int, default=73)
    opt.add_argument("--across", type=float, default=0.0)
    opt.add_argument("--long", type=float, default=0.183)
    opt.add_argument("--rounds", type=int, default=90)
    opt.add_argument("--population", type=int, default=24)
    opt.add_argument("--jobs", type=int, default=8)
    opt.add_argument("--out", type=type(CACHE), default=CACHE)
    opt.add_argument("--kinds", nargs="+", default=["toss", "prop"])
    args = opt.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for kind in args.kinds:
        train(kind, args)
