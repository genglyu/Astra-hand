"""Fingertip IK for a low, opposed grasp of a shaft on a horizontal surface.

A shape specifies *geometry*, not a pose sequence. No object mass, solver
contact, trajectory outcome or rollout is involved in fitting these shapes.
The local C coordinate points away from the wrist in the tabletop plane,
Y is the Wave's index side, Z points up. Reflect Y for the left hand.
"""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np
from hand import ROOT
from pen_lab import plant
from scipy.optimize import least_squares
from spin import SOFT

FIRMWARE = np.array([SOFT["HAND_SOFT_LIMIT_" + a] for a in ("LOWER", "UPPER")])

SHAPES = ROOT / "models/table_grips.npz"
ARMOR = np.array(
    [
        0.036,
        0.020,
        0.036,
        0.022,
        0.014,
        0.036,
        0.023,
        0.022,
        0.018,
        0.036,
        0.021,
        0.022,
        0.018,
    ]
)
MIDLINE = np.array([0.0, 17.0, -17.0])
SIGN = np.array([-1.0, 1.0, 1.0])
TIP = ("thumb", "index", "middle")
TAIL = np.array([0.26, 0.20, 0.4, 0.28, 0.04, 0.26, 0.225, 0.36, 0.28])
INITIAL = np.array(
    [
        1.417,
        -0.185,
        0.766,
        0.018,
        0.02,
        0.919,
        -0.019,
        0.413,
        0.065,
        0.979,
        0.121,
        0.377,
        0.025,
        120.603,
        16.0,
        100.492,
    ]
)


def frame(tilt):
    a = np.deg2rad(tilt)
    c, s = np.cos(a), np.sin(a)
    return np.array([[-c, 0, s], [0, 1, 0], [-s, 0, -c]])


def yaw(deg):
    c, s = np.cos(np.deg2rad(deg)), np.sin(np.deg2rad(deg))
    return np.array([[c, -s, 0], [s, c, 0], [0.0, 0.0, 1.0]])


def finger_mesh(m, d, k):
    a = m.geom_dataid[k]
    start = m.mesh_vertadr[a]
    return (
        m.mesh_vert[start : start + m.mesh_vertnum[a]] @ d.geom_xmat[k].reshape(3, 3).T
        + d.geom_xpos[k]
    )


@dataclass
class Shape:
    yaw: float
    tilt: float
    xyz: np.ndarray
    pre: np.ndarray
    close: np.ndarray
    load: np.ndarray
    sag: np.ndarray
    line: np.ndarray

    def pose(self, left=False):
        k = -1 if left else 1
        return self.xyz * np.array([1, k, 1]), frame(self.tilt), yaw(self.yaw * k)

    def neutral(self, f=0.0):
        return self.close + self.sag + self.load * f


class SiteFit:
    def __init__(self, tilt=88.0):
        self.tilt = tilt
        m = self.m = plant()
        d = self.d = mj.MjData(m)
        d.qpos[:22] = np.r_[INITIAL[:13], TAIL]
        mj.mj_forward(m, d)
        self.bodies = [m.body("right_" + s + "_DP").id for s in TIP]
        self.tips = []
        for b in self.bodies:
            ids = np.nonzero(m.geom_bodyid == b)[0]
            verts = np.vstack([finger_mesh(m, d, i) for i in ids])
            self.tips.append((verts - d.xpos[b]) @ d.xmat[b].reshape(3, 3) * 1000)
        self.lo, self.hi = FIRMWARE[:, :13]
        self.normal = frame(tilt)

    def surfaces(self, x):
        d = self.d
        d.qpos[:13] = x[:13]
        mj.mj_kinematics(self.m, d)
        R = self.normal
        return [
            (p @ d.xmat[i].reshape(3, 3).T + 1000 * d.xpos[i]) @ R.T
            for p, i in zip(self.tips, self.bodies)
        ]

    def fit(self, angle, seed=INITIAL, gap=0.0, spread=17.0, report=False):
        n, u, _ = yaw(angle).T
        center = seed[-3:]
        wanted = MIDLINE * (spread / 17)

        def residual(x, detail=False):
            scores = []
            for v, s, t in zip(self.surfaces(x), SIGN, wanted):
                v = v - x[-3:] * [1.0, 1.0, -1.0]
                X = s * (v @ n) - gap
                Z = v[:, 2]
                # Supporting line of the local parabola tangent to the shaft.
                dist = X + (Z - 6.0) ** 2 / 12.0
                near = dist.min()
                w = np.exp((near - dist) / 0.35)
                w /= w.sum()
                y = w @ (v @ u)
                z = w @ Z
                scores.extend(
                    [
                        3.0 * (near - 6.2),
                        2.0 * (Z.min() - 0.25),
                        1.0 * (z - 5.6),
                        0.19 * (y - t),
                        0.09 * (np.mean(X) - 13.0),
                    ]
                )
                if detail:
                    print(np.round([near, Z.min(), z, y], 3), end=" ")
            return np.r_[
                scores,
                (x[:13] - seed[:13]) * (1.6 if gap else 1.0),
                (x[-3:] - center) * (20.0 if gap else 0.013),
            ]

        lo = np.r_[self.lo + ARMOR, 55, -18, 72]
        hi = np.r_[self.hi - ARMOR, 155, 54, 160]
        scale = np.r_[np.ones(13), np.full(3, 55.0)]
        opt = least_squares(
            residual,
            np.clip(seed, lo + 0.00001, hi - 0.00001),
            bounds=(lo, hi),
            max_nfev=120,
            x_scale=scale,
            ftol=1e-6,
            diff_step=1e-5,
        )
        if report:
            print(f"{angle:+5.1f} {gap:4.1f} cost {opt.cost:6.2f} ", end="")
            residual(opt.x, True)
            print(opt.x[-3:].round(1))
        return opt.x

    def template(self, angle, seed=INITIAL, aperture=5.5, spread=17.0, report=False):
        b = self.fit(angle, seed, spread=spread, report=report)
        a = self.fit(angle, b, aperture, spread=spread, report=report)
        m, d = self.m, self.d
        d.qpos[:22] = np.r_[b[:13], TAIL]
        mj.mj_forward(m, d)
        R = self.normal
        C, H = b[-3:].copy(), b[-1]
        C[2] = 6 - H
        n, u, _ = yaw(angle).T
        J = np.empty((3, m.nv))
        push = np.zeros(22)
        line = MIDLINE * spread / 17
        for bid, s, t in zip(self.bodies, SIGN, line):
            p = R.T @ (C + t * u + 6 * s * n) * 0.001
            mj.mj_jac(m, d, J, None, p, bid)
            push += np.array(R.T @ n) * (2 if s < 0 else -1) @ J[:, :22]
        K = m.actuator_gainprm[:22, 0]
        return Shape(
            angle,
            self.tilt,
            b[-3:].copy(),
            np.r_[a[:13], TAIL],
            d.qpos[:22].copy(),
            push / K,
            d.qfrc_bias[:22] / K,
            line,
        ), b


def family(angles=(15, 30, 45, 60), report=False, tilt=88.0):
    model = SiteFit(tilt)
    base, b = model.template(0, report=report)
    out = {0: base}
    for sign in (1, -1):
        seed = b
        for a in angles:
            if sign > 0 and a > 45:
                continue
            out[sign * a], seed = model.template(sign * a, seed, report=report)
    # If the free optimum puts a fingertip below the plane, parameterize
    # it from the more oblique neighbouring posture. This is a geometry
    # check on the collision mesh, with no simulated action selection.
    for angle, shape in list(out.items()):
        params = np.r_[shape.close[:13], shape.xyz]
        gap = min(v[:, 2].min() + shape.xyz[2] for v in model.surfaces(params))
        neighbour = angle + 15 * np.sign(angle)
        if gap < 0.0 and neighbour in out:
            other = out[neighbour]
            out[angle], _ = model.template(
                angle, np.r_[other.close[:13], other.xyz], report=report
            )
    return out


def save(path, table):
    rows = [table[a] for a in sorted(table)]
    np.savez_compressed(
        path,
        **{
            k: np.stack([getattr(row, k) for row in rows])
            for k in Shape.__annotations__
        },
    )


@lru_cache(maxsize=4)
def load(path=SHAPES):
    with np.load(path) as db:
        return {
            float(a): Shape(**{k: db[k][i] for k in db.files})
            for i, a in enumerate(db["yaw"])
        }


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser()
    cli.add_argument("--save", type=Path, default=SHAPES)
    cli.add_argument("--report", action="store_true")
    args = cli.parse_args()
    save(args.save, family(report=args.report))
