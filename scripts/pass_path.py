"""Bimanual kinematics for feeding a free pen to the fixed-wrist skill.

Both wrists are optimized together. No measurements from the physical pen
enter the IK. All distances are in metres except the axial pickup offset.
"""

from dataclasses import dataclass

import mujoco as mj
import numpy as np
from dual_trial import SIGNS
from pen_lab import Q0, U0
from pick_reach import RATE, UP, smooth
from pick_shape import frame, yaw
from pick_world import parked
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from t800_dual import AL, AR, LH, NQ, PALMS, RH

ARMS2 = np.r_[AL, AR]
REGULAR = np.r_[
    -0.69,
    0.35,
    -0.55,
    -1.5,
    -1.42,
    0.15,
    -0.33,
    -0.19,
    -0.32,
    1.0,
    -1.9,
    -1.9,
    0.14,
    0.74,
]
CENTER = np.array([0.013, -0.0265, 0.146])
# Compensation for the load on the unsupported end during transport.
NORMAL = np.array([np.sqrt(1.0 - 0.135**2), 0.0, -0.135])
GRIPS = (0, -15)
OFFSET = -34.0
OPEN = Q0[:22].copy()
OPEN[[14, 19]] = [-0.029, 0.28]
FOLD = OPEN.copy()
FOLD[13:17] = [0.78, 0.0, 1.1, 0.65]
FOLD[17:22] = [0.04, 0.77, 0.12, 1.1, 0.65]
FIRM = U0.copy()
FIRM[[14, 19]] += [0.052, -0.052]
RATES = np.tile(RATE[1:], 2)


def held(g, off):
    R = frame(g.tilt)
    area = np.r_[g.xyz[0], -g.xyz[1], 6 - g.xyz[2]] * 0.001
    n = R.T @ np.diag([1.0, -1.0, 1.0]) @ yaw(g.yaw)[:, 1]
    return R.T @ area - off * 0.001 * n, n


def pose(d, left):
    b = d.body(PALMS["left" if left else "right"])
    return b.xpos.copy(), b.xmat.reshape(3, 3).copy()


def align(m, d, c, n, x, a, seed):
    lo, hi = m.jnt_range[ARMS2].T.copy()
    hi[8] = 0.201
    lo[1] = -0.201
    l0 = np.array([0.30, 0.06, 1.61])
    R0 = np.array([[0.31, 0.51, 0.8], [-0.05, 0.819, -0.584], [-0.95, 0.17, 0.30]])

    def err(v):
        d.qpos[ARMS2] = v
        mj.mj_kinematics(m, d)
        l, L = pose(d, 1)
        r, R = pose(d, 0)
        p = l + L @ c
        t = r + R @ x
        return np.r_[
            1000 * (t - p),
            164 * (R @ a - L @ n),
            130.0 * (R[:, 2] - UP),
            (v - REGULAR) * np.tile([0.7, 0.97, 0.85, 0.74, 0.78, 2.1, 2.2], 2),
            22 * (l - l0),
            1.5 * (L - R0).ravel(),
        ]

    opt = least_squares(
        err,
        np.clip(seed, lo + 0.035, hi - 0.035),
        bounds=(lo + 0.03, hi - 0.03),
        max_nfev=50,
        ftol=0.00001,
    )
    return opt.x, np.linalg.norm(opt.fun[:6])


def timed_spline(q, rates, floor, margin=1.15):
    spl = CubicSpline(np.linspace(0.0, 1.0, len(q)), q)
    t = np.linspace(0.0, 1.0, 1001)
    amp = (
        abs(spl(smooth(t), 1)) * np.expand_dims(30 * t**2 * (1 - t) ** 2, 1) / rates
    ).max()
    n = max(floor, round(1.0e3 * amp * margin))
    return spl(smooth(np.arange(n + 1) / n))


def leave(m, d, g, c, n):
    """Separate across the gap before retracting along the free end."""
    l, L = pose(d, 1)
    dz = L @ frame(g.tilt).T @ UP
    seq = [d.qpos[AL]]
    lo, hi = m.jnt_range[AL].T.copy()
    lo += 0.025
    hi -= 0.025
    for s in np.linspace(0, 1, 17)[1:]:
        target = l + s * 0.09 * dz - 0.053 * s**2 * (L @ n)

        def fun(q, target=target):
            d.qpos[AL] = q
            mj.mj_kinematics(m, d)
            p, B = pose(d, 1)
            return np.r_[
                1e3 * (p + B @ c - target - L @ c),
                34 * (B - L).ravel(),
                (q - seq[-1]) * [1, 1, 1, 1, 1, 7, 6],
            ]

        r = least_squares(fun, seq[-1], bounds=(lo, hi), max_nfev=40)
        seq.append(r.x)
    return timed_spline(seq, RATE[1:], 398, 1.07)


@dataclass
class Route:
    insert: np.ndarray
    depart: np.ndarray
    residual: float
    clearance_mm: float
    center: np.ndarray
    normal: np.ndarray


class Routes:
    def __init__(self, model, center=CENTER, normal=NORMAL):
        self.m = model
        self.cache = {}
        self.center = center
        self.normal = normal

    def solve(self, g, off):
        m = self.m
        d = mj.MjData(m)
        d.qpos[:NQ] = parked()
        d.qpos[LH] = g.close
        d.qpos[RH] = OPEN
        d.qpos[NQ : NQ + 3] = [0.0, 0.0, 2.0]
        c, n = held(g, off)
        q, error = align(m, d, c, n, self.center, self.normal, REGULAR)
        res = []
        clearance = 0.0
        for t in np.linspace(0, 1, 15):
            y = self.center + np.array([0, -0.003 * t, 0.078 * t])
            q, err = align(m, d, c, n, y, self.normal, q)
            error = max(error, err)
            d.qpos[ARMS2] = q
            mj.mj_fwdPosition(m, d)
            for contact in d.contact:
                clearance = min(clearance, contact.dist * 1000.0)
            res.append(q)
        insert = timed_spline(res, RATES, 820)[::-1].copy()
        d.qpos[ARMS2] = res[0]
        mj.mj_kinematics(m, d)
        depart = leave(m, d, g, c, n)
        return Route(insert, depart, error, clearance, self.center, self.normal)

    def get(self, g, off, side):
        key = (g.yaw, off)
        if key not in self.cache:
            self.cache[key] = self.solve(g, off)
        route = self.cache[key]
        if side:
            return route
        return Route(
            route.insert * np.tile(SIGNS, 2),
            route.depart * SIGNS,
            route.residual,
            route.clearance_mm,
            route.center,
            route.normal,
        )
