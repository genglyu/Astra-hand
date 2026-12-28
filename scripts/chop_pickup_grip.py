"""Solve the parallel grip, approach clearance and two-finger contact geometry.

The optimization uses the unmounted right Wave's convex collision meshes. Lengths
are in mm in this file and in metres in the arm planner. Poses are targets for
the joint servos, never constraints or prescribed states of the sticks.
"""

import mujoco as mj
import numpy as np
from chop_design import TAIL_GRIP, Fit, bounds, derive, target
from scipy.optimize import least_squares as lq
from scipy.spatial.transform import Rotation as Rot


def unit(v):
    return v / np.linalg.norm(v)


def flat(x, s):
    s.measure(x)
    delta = x[28:31] - x[22:25]
    a = unit(s.axes.mean(0))
    up = unit(np.cross(a, delta))
    return np.array([a, np.cross(up, a), up])


def yaw(deg):
    return Rot.from_euler("z", deg, degrees=True).as_matrix()


def parallel(s, gap, extra):
    with np.load(TAIL_GRIP) as grip:
        x0 = grip["x"]
    F = flat(x0, s)
    u = F[0]
    p = (x0[22:25] + x0[28:31]) * 0.5 + u * extra
    y0 = np.r_[x0[:22], p, 0.0, 0.0, 0.0]
    delta = gap / 2
    yr = np.r_[np.ones(22) * 0.17, np.ones(3) * 6, [0.065, 0.065, 0.085]]
    yr[[0, 1, 3, 4, 6, 10, 14, 19]] = [0.12, 0.085, 0.065, 0.15, 0.07, 0.07, 0.07, 0.07]
    yr[17:22] = 0.03

    def convert(y):
        B = F @ Rot.from_rotvec(y[25:28]).as_matrix().T
        return np.r_[
            y[:22],
            y[22:25] - delta * B[1],
            unit(B[0]),
            y[22:25] + delta * B[1],
            unit(B[0]),
        ]

    Y = np.eye(28)
    jac = np.zeros((34, 28))
    jac[:22, :22] = np.eye(22)
    jac[22:25, 22:25] = jac[28:31, 22:25] = np.eye(3)
    sol = []

    def fun(y, pen):
        x = convert(y)
        for j in range(25, 28):
            yp = y.copy()
            yp[j] += 1e-6
            jac[:, j] = (convert(yp) - x) / 1e-6
        b, J = s.measure(x)
        b[:7] -= 0.045
        scale = np.r_[np.full(7, pen), np.full(26, pen * 3.0)]
        sol.clear()
        sol.append(np.vstack((Y / yr[:, None], (J @ jac) * scale[:, None])))
        return np.r_[(y - y0) / yr, b * scale]

    lo, hi = bounds(s.m, x0, 0.10)
    a = y0
    for pen in [1.2, 10.0, 26.0]:
        r = lq(
            lambda z, pen=pen: fun(z, pen),
            a,
            bounds=(
                np.r_[lo, p - 16, -0.35, -0.35, -0.35],
                np.r_[hi, p + 16, 0.35, 0.35, 0.35],
            ),
            x_scale=yr,
            jac=lambda z: sol[0],
            max_nfev=80,
        )
        a = r.x
    x = convert(a)
    F = flat(x, s)
    return x, F


def relax(s, x, F, distance):
    m, d = s.m, s.d
    Q, D = x[:22], F.T[:, 1:]
    W = x.copy()
    identity = np.eye(24)
    sigma = np.array(
        [
            0.22,
            0.14,
            0.22,
            0.14,
            0.25,
            0.23,
            0.15,
            0.34,
            0.29,
            0.2,
            0.15,
            0.27,
            0.26,
            0.15,
            0.1,
            0.32,
            0.23,
            0.07,
            0.14,
            0.1,
            0.13,
            0.12,
            5.0,
            3.0,
        ]
    )
    lo, hi = bounds(m, Q, pad=0.2)
    low = np.r_[lo, -6.0, 0.0]
    high = np.r_[hi, 6.0, 8.0]
    ip = np.array(
        [
            i
            for i in range(5, min(s.ids))
            if m.geom_contype[i] + m.geom_conaffinity[i] > 0
        ]
    )
    s.measure(x)
    near = [
        (g, k)
        for g in s.ids
        for k in ip
        if mj.mj_geomDistance(m, d, g, k, 0.05, None) < 0.03
    ]
    n = len(near)
    save = []
    target = np.r_[Q, 0.0, distance]

    def f(y, scale):
        W[:22] = y[:22]
        dx = D @ y[22:]
        W[22:25] = x[22:25] - dx
        W[28:31] = x[28:31] - dx
        s.update(W)
        b = np.zeros(n + 26)
        J = np.zeros((n + 26, 24))
        for i, (g, k) in enumerate(near):
            di = mj.mj_geomDistance(m, d, g, k, 0.001 * distance * 1.1, s.ft)
            if di * 1e3 < distance:
                normal = unit((s.ft[3:] - s.ft[:3]) / di)
                J[i, :22] = s.diff(g, k, (s.ft[3:] + s.ft[:3]) * 0.5, normal)[:22]
                J[i, 22:] = normal @ D
                b[i] = di * 1e3 - distance
        for c in d.contact:
            if max(c.geom) >= min(s.ids):
                continue
            k = n + min(s.g[c.geom])
            if c.dist * 1e3 < b[k]:
                b[k] = c.dist * 1e3
                J[k, :22] = s.diff(c.geom1, c.geom2, c.pos, c.frame[:3])[:22]
        b[n:] *= 4
        J[n:] *= 4
        save.clear()
        save.append(np.vstack((identity / sigma[:, None], J * scale)))
        return np.r_[(y - target) / sigma, b * scale]

    y = target.clip(low, high)
    for w in (1.0, 5.0, 20.0):
        r = lq(
            lambda y, w=w: f(y, w),
            y,
            jac=lambda x: save[0],
            bounds=(low, high),
            x_scale=sigma,
            ftol=1e-8,
            max_nfev=100,
        )
        y = r.x
    return y[:22], np.r_[0.0, y[22:]]


def posture(gap=42.0, extra=3.0, height=4.0):
    s = Fit()
    x, F = parallel(s, gap, extra)
    with np.load(TAIL_GRIP) as grip:
        f = derive(s, x, tilt=0.75, alignment=grip["Z"])
    mid = 0.5 * (x[22:25] + x[28:31])
    q, offset = relax(s, x, F, height)
    s.measure(x)
    flat, _ = target(s, x, F[2], 1.0, 1.0, 0.8)
    return s, x, F, f, mid, q, offset, flat


class PalmPads:
    def __init__(self):
        self.fit = Fit()
        s = self.fit
        self.m, self.d = s.m, s.d
        self.geoms = {}
        for j in [39, 40, 57, 58, 75, 76, 93, 94, 116, 117]:
            mesh = s.m.mesh(s.m.geom(j).dataid[0])
            self.geoms[j] = s.m.mesh_vert[
                int(mesh.vertadr[0]) : int(mesh.vertadr[0] + mesh.vertnum[0])
            ].astype(float)

    def pose(self, q, R):
        self.d.qpos[:22] = q
        mj.mj_fwdPosition(self.m, self.d)
        pts = {}
        for j, v in self.geoms.items():
            pos = (
                (v @ self.d.geom_xmat[j].reshape(3, 3).T + self.d.geom_xpos[j])
                @ R.T
                * 1e3
            )
            pts[j] = pos[pos[:, 2].argmin()]
        return np.array(
            [
                min((pts[j], pts[j + 1]), key=lambda x: x[2])
                for j in [39, 57, 75, 93, 116]
            ]
        )

    def design(self, gap, az=37.0, down=0.15, roll=0.0, flex=0.37):
        q0 = np.r_[
            0.24,
            -0.05,
            0.19,
            0.04,
            0.16,
            flex,
            -0.025,
            0.27,
            0.23,
            0.04,
            0.015,
            0.09,
            0.11,
            flex,
            0.047,
            0.29,
            0.23,
            0.05,
            0.08,
            0.065,
            0.2,
            0.15,
        ]
        R = yaw(az) @ Rot.from_euler("yx", [np.pi / 2 + down, roll]).as_matrix()
        # Downward relative motion in world z; projected y gap across two pads.
        active = [5, 6, 7, 8, 13, 14, 15, 16]
        scale = np.array([0.12, 0.15, 0.15, 0.165] * 2)
        lo, hi = bounds(self.m, q0, 0.14)
        q = q0.copy()

        def fun(a):
            q[active] = a
            pts = self.pose(q, R)
            delta = pts[1] - pts[3]
            return np.r_[
                (a - q0[active]) / scale, (delta - [0, gap, 0]) * [0.021, 6.0, 8.0]
            ]

        for _ in range(3):
            x = lq(fun, q[active], bounds=(lo[active] + 0.018, hi[active] - 0.018))
            q[active] = x.x
        pts = self.pose(q, R)
        mid = 0.5 * (pts[1] + pts[3])
        self.m.opt.gravity[:] = -9.81 * R[2]
        mj.mj_forward(self.m, self.d)
        u = q + self.d.qfrc_bias[:22] / self.m.actuator_gainprm[:22, 0]
        return q, R, mid, u


def contact_target(pads, q, R):
    """Map the desired tangential and vertical forces to finger angle offsets."""
    m, d = pads.m, pads.d
    pts = pads.pose(q, R)
    mj.mj_comPos(m, d)
    J = np.empty((3, m.nv))
    out = np.zeros((3, 22))
    for j, k in zip([1, 3], [57, 93]):
        point = R.T @ pts[j] * 0.001
        mj.mj_jac(m, d, J, None, point, m.geom_bodyid[k])
        out -= (R @ J[:, :22]) / m.actuator_gainprm[:, 0][None, :]
    return out
