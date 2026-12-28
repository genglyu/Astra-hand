"""Search for a contact sequence using a fixed wrist and motor targets only."""

import argparse
from time import monotonic

import numpy as np
from mujoco.rollout import Rollout
from scipy.spatial.transform import Rotation
from snap import CACHE, mj, model, pose
from snap_grip import Pads, preload
from spin import HIGH, LOW, SPEED, axis

PRE = 280


def world(opt):
    size = (opt.width, opt.height, opt.thick)
    m = model(
        size,
        mass=opt.mass,
        dt=opt.dt,
        friction=opt.friction,
        grip=opt.grip,
        torsion=opt.torsion,
        roll=opt.roll,
        audit=True,
    )
    u, R, c, _res = Pads(m).grasp(
        opt.angle,
        opt.slant,
        opt.yaw,
        th=size[2],
        x=opt.x,
        mid=opt.mid,
        ty=opt.ty,
        iy=opt.iy,
        tx=opt.tx,
        ix=opt.ix,
    )
    q = pose(u, R, c, size, 0.03)
    v = preload(m, q, R, opt.force)
    return m, q, v, R, c


def shape(p, v, ms):
    t = np.arange(0, ms, 2)[None, :, None]
    u = np.tile(v, (len(p), len(t[0]), 1))
    p = p[:, None, :]
    delay = p[:, :, 0:1] * 7.0
    rise = np.clip((t + 4) / 12.0, 0.0, 1.0)
    retract = np.clip((t - 27.0 - p[:, :, 1:2] * 10.0) / 24.0, 0.0, 1.0)
    late = np.clip((t - 65.0 - p[:, :, 2:3] * 11.0) / 29.0, 0.0, 1.0)
    index = np.clip((t - delay + 3.0) / 9.0, 0.0, 1.0) * np.clip(
        (70.0 + p[:, :, 3:4] * 21.0 - t) / 23.0, 0.0, 1.0
    )
    catch = np.clip((t - 59.0 - p[:, :, 3:4] * 21.0) / 18.0, 0.0, 1.0)
    u[:, :, :5] += rise * (
        [0.0, -0.016, 0.015, 0.0, 0.0]
        + p[:, :, 4:9] * [0.018, 0.032, 0.05, 0.032, 0.059]
    ) + late * p[:, :, 9:14] * [0.026, 0.036, 0.075, 0.042, 0.083]
    u[:, :, 5:9] += index * (
        [-0.115, 0.0, 0.085, 0.14] + p[:, :, 14:18] * [0.072, 0.043, 0.15, 0.27]
    ) + catch * ([0.035, 0.0, 0.0, 0.0] + p[:, :, 18:22] * [0.082, 0.06, 0.155, 0.22])
    slide = rise * (
        [-0.045, 0.0, 0.245, 0.39] + p[:, :, 22:26] * [0.10, 0.05, 0.15, 0.22]
    )
    turn = [0.52, 0.02, 0.215, 0.41] + p[:, :, 26:30] * [0.24, 0.090, 0.18, 0.23]
    u[:, :, 9:13] += (
        slide * (1 - retract)
        + retract * turn
        + late * p[:, :, 30:34] * [0.18, 0.065, 0.14, 0.22]
    )
    return np.clip(u, LOW, HIGH)


def split(s, R, c):
    a, b = s[..., 26:30], s[..., 33:37]
    xyz = (s[..., 23:26] * 1000 - c) @ R
    rear = (s[..., 30:33] * 1000 - c) @ R
    na = axis(a) @ R
    nb = axis(b) @ R
    return xyz, na, rear, nb


def quality(s, r, R, c, opt):
    t = round(0.002 / opt.dt)
    b = s[:, t - 1 :: t]
    x, n, y, v = split(b, R, c)
    z = b[:, -1]
    w, h = opt.width * 0.5, opt.height * 0.5
    p = x[:, -1]
    a = n[:, -1]
    q = y[:, -1]
    d = v[:, -1]
    turn = np.degrees(np.arccos(np.clip((a * d).sum(1), -1.0, 1.0)))
    speed = (np.abs(s[:, :, 37:59]).max(1) / SPEED).max(1)
    overlap = -r[:, :, 0].min(1) * 1000.0
    between = -r[:, :, -1].min(1) * 1000.0
    signal = r[:, :, 1:19:3]
    contact = signal[:, -int(0.018 / opt.dt) :].mean(1)
    red = contact[:, 2]
    black = contact[:, 4]
    support = contact[:, 3]
    power = signal.max((1, 2))
    proj = Rotation.from_quat(z[:, 26:30], scalar_first=True).as_matrix()
    upp = np.einsum("ijk,j->ik", proj, R[:, 1])[:, 1]
    upb = np.einsum(
        "ijk,j->ik",
        Rotation.from_quat(z[:, 33:37], scalar_first=True).as_matrix(),
        R[:, 1],
    )[:, 1]

    def dist(A, B, norm):
        return np.log1p(np.sum(((A - B) / norm) ** 2, axis=-1))

    # The two faces must separate around their left edges. Avoid treating a dropped card as concealed.
    bend = 1.0 - (n * v).sum(2)
    margin = np.maximum(0.05 - bend[:, int(0.4 * b.shape[1]) :].mean(1), 0.0)
    control = (
        4.3 * np.maximum(speed - 0.95, 0.0)
        + 3.0 * np.maximum(between - 0.28, 0.0)
        + 1.6 * np.maximum(overlap - 0.65, 0.0)
        + 0.023 * np.maximum(power - 13.0, 0.0)
    )
    target = opt.depth
    goal = [-6.0, h - 4.0, target]
    loss = (
        1.6 * dist(p, goal, [13.0, 20.0, 16.0])
        + 1.15 * dist(q, [w, h, -1.0], [14.0, 17.0, 15.0])
        + 1.35 * dist(a, [-0.965, 0.0, 0.25], [0.38, 0.36, 0.47])
        + 0.90 * dist(d, [0.12, 0.0, 1.0], [0.4, 0.38, 0.5])
        + 1.0 * np.maximum(0, 1.0 - bend[:, -1])
        + 0.56 * (2.0 - upp - upb)
        + 1.5 * margin
        + control
        + 0.36 * dist(y, [w, h, 0.0], [14.0, 15.0, 15.0]).mean(1)
        + 0.73 * np.exp(-3.0 * red)
        + 0.8 * np.exp(-3.0 * black)
        + 0.55 * np.exp(-3.0 * support)
        + 0.50 * np.log1p(contact[:, 1])
        + 0.17 * np.log1p(np.linalg.norm(z[:, 59:62], axis=1) * 2.0)
        + 0.34 * np.log1p(np.linalg.norm(z[:, 65:68], axis=1) * 4.0)
    )
    return np.column_stack(
        [loss, turn, speed, overlap, between, p, q, a, d, contact, power]
    )


def train(opt, quality=quality, shape=shape):
    import cma

    tic = monotonic()
    m, q, v, R, c = world(opt)
    nstep = round(0.002 / opt.dt)
    ds = [mj.MjData(m) for j in range(opt.jobs)]
    prefix = np.tile(v, (PRE // 2, 1))
    with Rollout(nthread=opt.jobs) as lab:
        start, log = lab.rollout(
            m, ds, np.r_[0.0, q, np.zeros(m.nv)], prefix.repeat(nstep, axis=0)
        )
        state = start[0, -1].copy()
        print(
            "initial",
            *[a.round(2) for a in split(state, R, c)],
            log[0, -1, 1:19:3].round(2),
            -log[0, 0, 0] * 1000,
            flush=True,
        )
        es = cma.CMAEvolutionStrategy(
            np.zeros(34),
            opt.sigma,
            {"seed": opt.seed, "popsize": opt.pop, "verbose": -9},
        )
        library = []
        best = np.inf
        for k in range(opt.rounds):
            population = np.array(es.ask())
            ctrl = shape(population, v, opt.length)
            s, r = lab.rollout(m, ds, state, ctrl.repeat(nstep, axis=1))
            scores = quality(s, r, R, c, opt)
            loss = scores[:, 0] + 0.024 * (population**2).mean(1)
            es.tell(population, loss)
            ids = loss.argsort()
            for j in ids[:3]:
                library.append((loss[j], population[j], scores[j]))
            if loss[ids[0]] < best:
                best = loss[ids[0]]
                print(
                    k, round(monotonic() - tic, 2), scores[ids[0]].round(2), flush=True
                )
            if k % 10 == 9 or k == opt.rounds - 1:
                library.sort(key=lambda item: item[0])
                short = library[:100]
                np.savez_compressed(
                    CACHE / f"trial{opt.seed}.npz",
                    q=q,
                    v=v,
                    R=R,
                    c=c,
                    p=[row[1] for row in short],
                    stats=[row[2] for row in short],
                    ctrl=np.vstack(
                        [prefix, shape(short[0][1][None], v, opt.length)[0]]
                    ),
                    **vars(opt),
                )


def parser():
    ap = argparse.ArgumentParser()
    for key, val in {
        "seed": 100,
        "rounds": 180,
        "jobs": 6,
        "pop": 30,
        "length": 110,
        "angle": 0.72,
        "slant": 0.0,
        "yaw": 0.0,
        "dt": 0.0005,
        "friction": 0.16,
        "grip": 1.05,
        "torsion": 0.003,
        "roll": 0.00045,
        "width": 63.0,
        "height": 88.0,
        "thick": 1.0,
        "mass": 4.0,
        "force": 1.55,
        "mid": 5.0,
        "x": 6.0,
        "iy": 19.0,
        "ty": 9.0,
        "tx": 0.0,
        "ix": 0.0,
        "sigma": 0.86,
        "depth": 3.0,
    }.items():
        ap.add_argument("--" + key, type=type(val), default=val)
    return ap


if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True, parents=True)
    train(parser().parse_args())
