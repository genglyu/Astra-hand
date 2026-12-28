"""Landscape Snap Change. One long edge level, index over middle, thumb behind both cards."""

import argparse

import numpy as np
from hand import ROOT
from scipy.spatial.transform import Rotation
from snap import PADS, mj, model, pose, verts
from snap_grip import Pads, preload
from snap_search import PRE, split
from spin import HIGH, LOW, SPEED

CACHE = ROOT / ".cache/poker"
W, H = 88.9, 63.5
OUT = ROOT / "outputs/v3/poker"


class Tips(Pads):
    def __init__(self, m):
        super().__init__(m)
        for i, j in enumerate(PADS):
            a = j - 1
            assert m.geom_bodyid[a] == m.geom_bodyid[j]
            cloud = (
                Rotation.from_quat(m.geom_quat[a], scalar_first=True).apply(verts(m, a))
                + m.geom_pos[a] * 1e3
            )
            self.patches[i] = np.vstack([self.patches[i], cloud])


def world(o):
    size = (W, H, o.thick)
    m = model(
        size=size,
        mass=o.mass,
        dt=o.dt,
        friction=o.friction,
        grip=o.grip,
        torsion=o.torsion,
        roll=o.roll,
        audit=True,
    )
    p = Tips(m)
    u, R, c, _ = p.grasp(
        o.angle,
        o.slant,
        o.yaw,
        th=o.thick,
        x=o.x,
        mid=o.mid,
        ty=o.ty,
        iy=o.iy,
        tx=o.tx,
        ix=o.ix,
    )
    q = pose(u, R, c, size, 0.03)
    ctrl = preload(m, q, R, o.force)
    return m, q, ctrl, R, c


def parser():
    p = argparse.ArgumentParser()
    for k, v in {
        "seed": 601,
        "rounds": 185,
        "jobs": 6,
        "pop": 28,
        "length": 142,
        "angle": 0.70,
        "slant": 0.0,
        "yaw": -0.165,
        "dt": 0.00025,
        "friction": 0.12,
        "grip": 1.27,
        "torsion": 0.003,
        "roll": 0.00045,
        "thick": 0.32,
        "mass": 1.83,
        "force": 1.10,
        "mid": 9.0,
        "x": 19.0,
        "iy": 19.0,
        "ty": 11.0,
        "tx": -3.0,
        "ix": -6.0,
        "sigma": 0.77,
        "style": 0,
    }.items():
        p.add_argument("--" + k, type=type(v), default=v)
    return p


def orient(q, R):
    rs = Rotation.from_quat(q.reshape(-1, 4), scalar_first=True).as_matrix()
    return (rs.transpose(0, 2, 1) @ R).reshape(*q.shape[:-1], 3, 3)


def quality(s, r, R, c, o):
    t = round(0.002 / o.dt)
    z = s[:, t - 1 :: t]
    x, n, y, v = split(z, R, c)
    xa = orient(z[:, -1, 26:30], R)
    ya = orient(z[:, -1, 33:37], R)
    speed = (np.abs(s[:, :, 37:59]).max(1) / SPEED).max(1)
    overlap = -r[:, :, 0].min(1) * 1000.0
    between = -r[:, :, -1].min(1) * 1000.0
    signal = r[:, :, 1:19:3]
    power = signal.max((1, 2))
    portion = (signal[:, -14 * t :, :] > 0.012).mean(1)
    contact = signal[:, -14 * t :, :].mean(1)
    thumb, red, black, support = (
        portion[:, 0],
        portion[:, 2],
        portion[:, 4],
        portion[:, 3],
    )

    def norm(v, w, den):
        return np.log1p(np.sum(((v - w) / den) ** 2, axis=-1))

    behind = ((y - x) * v).sum(2)
    turn = np.degrees(np.arccos(np.clip((n[:, -1] * v[:, -1]).sum(1), -1.0, 1.0)))
    ctrl = (
        6.0 * np.maximum(speed - 0.93, 0.0)
        + 3.1 * np.maximum(overlap - 0.34, 0.0)
        + 5.0 * np.maximum(between - 0.13, 0.0)
    )
    ctrl += 0.03 * np.maximum(power - 12.0, 0.0) + 0.09 * np.maximum(
        contact.max(1) - 4.0, 0.0
    )
    nx = xa[:, 0]
    ny = xa[:, 1]
    tilt = 1.0 - np.sum(n[:, -1] * v[:, -1], axis=1)
    angle = np.maximum(0.0, 0.68 - tilt)
    loss = (
        ctrl
        + 1.15 * norm(x[:, -1], [30.0, 8.0, -26.0], [27.0, 22.0, 27.0])
        + 0.98 * norm(y[:, -1], [44.0, 32.0, 0.0], [16.0, 16.0, 18.0])
    )
    loss += (
        1.15 * norm(n[:, -1], [0.0, -1.0, 0.09], [0.64, 0.54, 0.50])
        + 0.7 * norm(ny, [1.0, 0.05, 0.14], [0.6, 0.65, 0.6])
        + 0.72 * norm(nx, [0.11, -0.14, -1.0], [0.59, 0.7, 0.61])
    )
    loss += 0.76 * norm(v[:, -1], [0.05, 0.0, 0.98], [0.64, 0.60, 0.48]) + 0.5 * norm(
        ya[:, 1], [0.0, 1.0, 0.0], [0.64, 0.6, 0.63]
    )
    loss += (
        0.23 * norm(y, [44.5, 31.7, 0.0], [14.0, 16.0, 17.0]).mean(1)
        + 0.018 * np.maximum(8.0 - behind[:, -1], 0.0)
        + 1.1 * angle
    )
    loss += (
        1.26 * (1 - red)
        + 1.3 * (1 - black)
        + 1.01 * (1 - support)
        + 0.26 * (1 - thumb)
        + 0.27 * portion[:, 1]
        + 0.15 * portion[:, 5]
    )
    loss += 0.10 * np.log1p(
        np.linalg.norm(z[:, -1, 59:62], axis=1) * 3.0
    ) + 0.12 * np.log1p(np.linalg.norm(z[:, -1, 65:68], axis=1) * 3.0)
    return np.column_stack(
        [
            loss,
            turn,
            speed,
            overlap,
            between,
            x[:, -1],
            y[:, -1],
            n[:, -1],
            v[:, -1],
            nx,
            ny,
            contact,
            power,
            portion,
        ]
    )


def shape(p, v, o):
    from snap_regrip import shape as pull

    u = pull(p, v, o.length)
    if o.style == 0:
        return u
    t = np.arange(0, o.length, 2)[None, :, None]
    # Bias the first tangential stroke downward; the index should stay close to the new card.
    if o.style == 1:
        u[:, :, 6] += 0.045 * np.clip(t[:, :, 0] / 30.0, 0, 1)
        u[:, :, 10] += 0.108 * np.clip(t[:, :, 0] / 20.0, 0, 1)
        u[:, :, 9] -= 0.18 * np.clip(t[:, :, 0] / 70.0, 0, 1)
    if o.style == 2:
        with np.load(ROOT / "controls/snap.npz") as z:
            moves = z["cmd"][PRE // 2 : PRE // 2 + len(u[0])] - z["cmd"][PRE // 2 - 1]
        u += moves[None] - pull(np.zeros((1, 34)), v, o.length) + v
    return np.clip(u, LOW, HIGH)


def train(o):
    from time import monotonic

    import cma
    from mujoco.rollout import Rollout

    t = monotonic()
    m, q, v, R, c = world(o)
    nstep = round(0.002 / o.dt)
    ds = [mj.MjData(m) for _ in range(o.jobs)]
    prefix = np.tile(v, (PRE // 2, 1))
    CACHE.mkdir(exist_ok=True, parents=True)
    with Rollout(nthread=o.jobs) as lab:
        s, r = lab.rollout(
            m, ds, np.r_[0.0, q, np.zeros(m.nv)], prefix.repeat(nstep, axis=0)
        )
        state = s[0, -1].copy()
        print(
            "start",
            *[x.round(2) for x in split(state, R, c)],
            r[0, -1, 1:19:3].round(2),
            r[0, 0, 0] * 1000,
            flush=True,
        )
        if r[0, 0, 0] < -1.0e-7:
            raise ValueError("initial overlap")
        es = cma.CMAEvolutionStrategy(
            np.zeros(34), o.sigma, {"seed": o.seed, "popsize": o.pop, "verbose": -9}
        )
        library = []
        best = np.inf
        for k in range(o.rounds):
            p = np.array(es.ask())
            commands = shape(p, v, o)
            s, r = lab.rollout(m, ds, state, commands.repeat(nstep, axis=1))
            sc = quality(s, r, R, c, o)
            loss = sc[:, 0] + 0.022 * (p * p).mean(1)
            es.tell(p, loss)
            ids = loss.argsort()
            for j in ids[:3]:
                library.append((loss[j], p[j], sc[j]))
            if loss[ids[0]] < best:
                best = loss[ids[0]]
                print(
                    k,
                    round(monotonic() - t, 1),
                    sc[ids[0], :17].round(2),
                    sc[ids[0], -6:].round(2),
                    flush=True,
                )
            if k % 20 == 19 or k + 1 == o.rounds:
                cap = sorted(library, key=lambda item: item[0])[:95]
                moves = shape(np.stack([v1 for _, v1, _ in cap]), v, o)
                np.savez_compressed(
                    CACHE / f"pull{o.seed}.npz",
                    ctrl=np.vstack([prefix, moves[0]]),
                    items=moves,
                    q=q,
                    prefix=prefix,
                    R=R,
                    c=c,
                    stats=[s1 for _, _, s1 in cap],
                    **vars(o),
                )


if __name__ == "__main__":
    train(parser().parse_args())
