"""After the index finger clears, retract and retain the displaced card."""

import argparse
from time import monotonic

import numpy as np
from mujoco.rollout import Rollout
from snap import CACHE, mj
from snap_regrip import shape
from snap_search import PRE, parser, split, world
from spin import HIGH, LOW, SPEED


def expand(name):
    with np.load(CACHE / f"trial{name}.npz") as f:
        data = dict(f)
    opt = parser().parse_args([])
    for k in vars(opt):
        if k in data:
            setattr(opt, k, data[k].item())
    return opt, data


def moves(p, start, length):
    t = np.arange(0, length, 2)[None, :, None]
    u = np.tile(start, (len(p), t.size, 1))
    p = p[:, None, :]
    scale = np.array(
        [
            0.054,
            0.04,
            0.088,
            0.083,
            0.14,
            0.085,
            0.042,
            0.115,
            0.166,
            0.225,
            0.112,
            0.245,
            0.214,
        ]
    )
    first = np.clip((t + 6) / 18.0, 0.0, 1.0)
    second = np.clip((t - 49 - p[:, :, 26:27] * 14) / 46.0, 0.0, 1.0)
    u[:, :, :13] += scale * (
        first * (1.0 - second) * p[:, :, :13] + second * p[:, :, 13:26]
    )
    return np.clip(u, LOW, HIGH)


def score(s, r, R, c, opt, view):
    factor = round(0.002 / opt.dt)
    z = s[:, factor - 1 :: factor]
    x, n, y, v = split(z, R, c)
    w, h = opt.width * 0.5, opt.height * 0.5
    speed = (np.abs(s[:, :, 37:59]).max(1) / SPEED).max(1)
    overlap = -r[:, :, 0].min(1) * 1000.0
    between = -r[:, :, -1].min(1) * 1000.0
    signal = r[:, :, 1:19:3]
    power = signal.max((1, 2))
    portion = (signal[:, -38 * factor :, :] > 0.02).mean(1)
    contact = signal[:, -38 * factor :, :].mean(1)
    red, black, support = portion[:, 2], portion[:, 4], portion[:, 3]
    control = (
        6.0 * np.maximum(speed - 0.95, 0.0)
        + 4.0 * np.maximum(between - 0.23, 0.0)
        + 2.6 * np.maximum(overlap - 0.48, 0.0)
        + 0.025 * np.maximum(power - 11.0, 0.0)
        + 0.08 * np.maximum(0.0, contact.max(1) - 6.0)
    )

    def norm(A, B, r):
        return np.log1p(np.sum(((A - B) / r) ** 2, axis=-1))

    middle = x[:, -1]
    back = y[:, -1]
    n0 = n[:, -1]
    nb = v[:, -1]
    nu = view / np.linalg.norm(view)
    facing = nb @ nu
    cone = n0 @ nu
    behind = np.einsum("ij,ij->i", back - middle, nb)
    gap = (back - middle) @ nu
    drift = np.linalg.norm(np.ptp(x[:, -18:], axis=1), axis=1) + np.linalg.norm(
        np.ptp(y[:, -18:], axis=1), axis=1
    )
    seen = np.mean(np.abs(n[:, -18:] @ nu), axis=1)
    plane = np.linalg.norm((back - middle) - gap[:, None] * nu, axis=1)
    target = [-6.0, h - 14.0, opt.depth]
    loss = (
        0.76 * norm(middle, target, [16.0, 20.0, 16.0])
        + 0.8 * norm(back, [w, h, 2], [18.0, 20.0, 19.0])
        + 0.66 * norm(nb, [0.15, 0.08, 0.97], [0.46, 0.46, 0.52])
        + 0.14 * norm(y, [w, h, 0.0], [16.0, 20.0, 18.0]).mean(1)
        + control
        + 0.58 * np.log1p(drift)
        + 0.60 * np.log1p((plane / 24.0) ** 2)
        + 0.044 * np.maximum(14.0 - behind, 0.0)
        + 0.032 * np.maximum(16.0 - gap, 0.0)
        + 2.0 * np.maximum(0.91 - facing, 0.0)
        + 1.25 * seen
        + 0.8 * np.abs(cone)
        + 0.32 * norm(n0, [-0.79, -0.49, 0.35], [0.66, 0.75, 0.74])
    )
    loss += (
        1.4 * (1 - red)
        + 1.6 * (1 - black)
        + 1.0 * (1 - support)
        + 0.28 * portion[:, 1]
        + 0.24 * np.log1p(np.linalg.norm(z[:, -1, 59:62], axis=1) * 4.0)
        + 0.20 * np.log1p(np.linalg.norm(z[:, -1, 65:68], axis=1) * 4.0)
    )
    return np.column_stack(
        [
            loss,
            speed,
            overlap,
            between,
            drift,
            gap,
            behind,
            facing,
            cone,
            plane,
            middle,
            back,
            n0,
            nb,
            contact,
            power,
            portion,
        ]
    )


def train(args):
    import cma

    tic = monotonic()
    opt, z = expand(args.parent)
    m, q, v, R, c = world(opt)
    factor = round(0.002 / opt.dt)
    prefix = np.vstack(
        [np.tile(v, (PRE // 2, 1)), shape(z["p"][[args.row]], v, opt.length)[0]]
    )[: (PRE + args.at) // 2]
    opt.depth = args.depth
    ds = [mj.MjData(m) for _ in range(args.jobs)]
    goal = np.array([args.a, args.b, 1.0])
    with Rollout(nthread=args.jobs) as lab:
        start, r = lab.rollout(
            m, ds, np.r_[0.0, q, np.zeros(m.nv)], prefix.repeat(factor, axis=0)
        )
        state = start[0, -1].copy()
        print(
            "reset",
            args.parent,
            args.at,
            *[v.round(1) for v in split(state, R, c)],
            r[0, -1, 1:19:3].round(2),
            flush=True,
        )
        mean = np.zeros(27)
        mean[[9, 22]] = [0.6, 1.0]
        mean[[10, 23]] = [-0.36, -0.73]
        es = cma.CMAEvolutionStrategy(
            mean, args.sigma, {"seed": args.seed, "popsize": args.pop, "verbose": -9}
        )
        library = []
        best = np.inf
        for k in range(args.rounds):
            population = np.array(es.ask())
            u = moves(population, prefix[-1], args.length)
            s, r = lab.rollout(m, ds, state, u.repeat(factor, axis=1))
            stats = score(s, r, R, c, opt, goal)
            loss = stats[:, 0] + 0.021 * (population**2).mean(1)
            es.tell(population, loss)
            ids = loss.argsort()
            for j in ids[:2]:
                library.append((loss[j], population[j], stats[j]))
            if loss[ids[0]] < best:
                best = loss[ids[0]]
                print(
                    k,
                    round(monotonic() - tic, 2),
                    stats[ids[0], :22].round(2),
                    stats[ids[0], -6:].round(2),
                    flush=True,
                )
            if k % 15 == 14 or k == args.rounds - 1:
                library.sort(key=lambda item: item[0])
                short = library[:100]
                np.savez_compressed(
                    CACHE / f"fold{args.seed}.npz",
                    q=q,
                    v=v,
                    R=R,
                    c=c,
                    p=[row[1] for row in short],
                    stats=[row[2] for row in short],
                    prefix=prefix,
                    ctrl=np.vstack(
                        [prefix, moves(short[0][1][None], prefix[-1], args.length)[0]]
                    ),
                    **vars(args),
                )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k, v in {
        "seed": 211,
        "rounds": 155,
        "pop": 24,
        "jobs": 7,
        "parent": 115,
        "row": 0,
        "at": 126,
        "length": 234,
        "sigma": 0.9,
        "depth": -21.0,
        "a": 0.40,
        "b": 0.46,
    }.items():
        ap.add_argument("--" + k, type=type(v), default=v)
    train(ap.parse_args())
