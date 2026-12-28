"""Plan thumb travel along the back card and distribute preload over the four fingers."""

import mujoco as mj
import numpy as np
from chop_design import bounds
from chop_pickup_plan import Solver
from magic_model import Hand, euler
from magic_rise_model import DEFAULT, assembly, dimensions
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot
from scipy.special import softmax
from t800_plan import defaults, smooth
from t800_trial import AR

R0 = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def initq():
    return np.r_[
        1.65,
        -0.18,
        1.0,
        -0.14,
        0.7,
        0.4,
        0.015,
        1.0,
        0.82,
        0.43,
        0.016,
        1.0,
        0.84,
        0.36,
        0.025,
        1.0,
        0.74,
        0.054,
        0.41,
        0.075,
        1.0,
        0.55,
    ]


def hpose(t):
    # object to hand
    return Rot.from_euler("xyz", t[3:], degrees=True).as_matrix()


def packpose(t, y=-0.42, x=0.0, z=0.44):
    R = hpose(t)
    quat = Rot.from_matrix(R).as_quat(scalar_first=True)
    return np.r_[t[:3] * 0.001, quat, (t[:3] + R @ np.r_[x, y, z]) * 0.001, quat]


class CardFit(Hand):
    def __init__(self, stock=DEFAULT):
        super().__init__(assembly(simple=True, stock=stock))
        self.id = self.m.geom("faces").id
        self.ids = [k for k in self.keys if k < 118]
        self.ff = np.zeros(6)
        self.fg = (39, 57, 75, 93, 116)

    def place(self, q, t):
        self.d.qpos[22:29] = packpose(t)[:7]
        self.d.qpos[:22] = q
        mj.mj_fwdPosition(self.m, self.d)

    def closest(self, i, t, R):
        dis = mj.mj_geomDistance(self.m, self.d, i, self.id, 0.04, self.ff) * 1000
        p = (self.ff[:3] * 1000 - t[:3]) @ R
        return np.r_[dis, p]


class Design(CardFit):
    def __init__(self, stock=DEFAULT):
        super().__init__(stock)
        self.i0 = [
            j for j in self.ids if j not in [39, 40, 57, 58, 75, 76, 93, 94, 116, 117]
        ]
        self.indices = [j for j in self.i0 if j >= 25 and j not in [25, 28, 30]]
        self.q = initq()
        self.lo, self.hi = bounds(self.m, self.q, 0.14)
        self.lo += 0.012
        self.hi -= 0.012
        self.lo[1], self.hi[1] = -0.29, 0.24
        self.lo[3], self.hi[3] = -0.27, 0.27
        self.scale = np.r_[
            0.25,
            0.18,
            0.22,
            0.19,
            0.32,
            np.tile([0.19, 0.11, 0.27, 0.32], 3),
            0.105,
            0.15,
            0.11,
            0.22,
            0.26,
        ]

    def tips(self, t, ids=None, soft=0.2):
        pts = []
        if ids is None:
            ids = self.fg
        R = hpose(t)
        for j in ids:
            x = (np.vstack([self.pts(j), self.pts(j + 1)]) - t[:3]) @ R
            z = x[:, 2] * (1 if j == 39 else -1.0)
            p = softmax(z / soft) @ x if soft else x[np.argmax(z)]
            p[2] = z.max() * (1 if j == 39 else -1.0)
            pts.append(p)
        return np.array(pts)

    def thumb(self, t, marks, q0=None, z=0.28, prefer=0.0):
        q0 = self.q if q0 is None else q0
        self.place(q0, t)
        base = q0[:5]
        prev = base
        lim = (self.lo[:5], self.hi[:5])
        d, m = self.d, self.m
        scale = self.scale[:5]
        goal = np.r_[prefer, 0.0, z]

        def fun(u, w):
            d.qpos[:5] = u
            mj.mj_kinematics(m, d)
            mj.mj_camlight(m, d)
            mj.mj_fwdPosition(m, d)
            tip = self.tips(t, [39], soft=0.25)[0]
            regs = (
                np.array(
                    [
                        mj.mj_geomDistance(m, d, k, self.id, 0.02, None)
                        for k in (30, 34, 35)
                    ]
                )
                * 1e3
            )
            return np.r_[
                (tip - goal) * [0.42, 0.62, w],
                np.minimum(regs - 1.2, 0.0) * 2.0,
                (u - base) / scale * 0.32,
                (u - prev) / scale * 0.69,
            ]

        rows = []
        for v in marks:
            goal[1] = v
            u = prev
            for w in [3.0, 24.0]:
                r = least_squares(
                    lambda x, w=w: fun(x, w),
                    np.clip(u, *lim),
                    bounds=lim,
                    x_scale=scale,
                    max_nfev=32,
                    ftol=1e-6,
                )
                u = r.x
            fun(u, 24.0)
            tip = self.tips(t, [39], soft=0.25)[0]
            rows.append(np.r_[u, tip])
            prev = u
        return np.array(rows)

    def fingers(
        self,
        t,
        q0=None,
        x=(1.0, -3.0, 3.0, -4.0),
        y=(30.0, 10.0, -10.0, -30.0),
        z=18.86,
    ):
        q0 = (self.q if q0 is None else q0).copy()
        q = q0.copy()
        wanted = np.stack((x, y, np.ones(4) * z), 1)
        idx = np.arange(5, 22)
        d, m = self.d, self.m

        def fun(u, w):
            q[5:] = u
            self.place(q, t)
            k = self.tips(t, self.fg[1:], soft=0.25)
            penalty = (
                np.array(
                    [
                        mj.mj_geomDistance(m, d, j, self.id, 0.006, None)
                        for j in self.indices
                        if j >= 43
                    ]
                )
                * 1000
            )
            over = np.zeros(4)
            for c in d.contact:
                j = max(c.geom)
                if j < 118:
                    over[np.searchsorted([58, 76, 94], j)] = min(
                        over[np.searchsorted([58, 76, 94], j)], c.dist * 1000
                    )
            return np.r_[
                (k - wanted).ravel() * np.tile([0.18, 0.23, w], 4),
                np.minimum(penalty - 0.8, 0.0) * max(w * 0.7, 3.0),
                (q - q0) / self.scale * 0.63,
                over * 7.0,
            ]

        u = q0[idx]
        lim = self.lo[idx], self.hi[idx]
        for w in [1.0, 5.0, 20.0]:
            u = least_squares(
                lambda a, w=w: fun(a, w),
                np.clip(u, *lim),
                bounds=lim,
                x_scale=self.scale[5:],
                max_nfev=45,
                ftol=1e-6,
            ).x
        fun(u, w)
        return q


def plan(c, t, marks, q, path, goal=2.35, wy=0.0, arm=0.0, pad=0.65):
    R = hpose(t)
    m, d = c.m, c.d
    J = np.zeros((3, m.nv))
    cmds = []
    for z, r in zip(marks, path):
        q0 = q.copy()
        q0[:5] = r[:5]
        m.opt.gravity[:] = -9.81 * R[:, 1]
        c.place(q0, t)
        mj.mj_forward(m, d)
        tips = c.tips(t, soft=0.12)
        # axial offsets from effective servo stiffness
        filt = np.exp(-0.5 * ((tips[1:, 1] - z) / 17.0) ** 2)
        filt /= filt.sum()
        gain = np.r_[1.0, -filt]
        u = q0 + d.qfrc_bias[:22] / m.actuator_gainprm[:22, 0]
        for i, k in enumerate(c.fg):
            xyz = R @ tips[i] + t[:3]
            mj.mj_jac(m, d, J, None, xyz * 0.001, m.geom_bodyid[k])
            f = gain[i] * goal * R[:, 2] + (wy if i == 0 else (arm / 4)) * R[:, 1]
            u += (J[:, :22].T @ f) / m.actuator_gainprm[:22, 0]
        cmds.append(u)
    return np.array(cmds)


def setup(
    stock=DEFAULT,
    t=np.r_[62.0, 2.0, 111.0, 0.0, 0.0, 0.0],
    marks=None,
    x=0.0,
    f=(1.0, -3.0, 3.0, -4.0),
    z=0.27,
):
    if marks is None:
        marks = np.arange(-17.0, 27.0, 3.0)
    c = Design(stock)
    q = c.fingers(t, x=f, z=dimensions(stock)[1] + 0.06)
    p = c.thumb(t, marks, q, z=z, prefer=x)
    q[:5] = p[0, :5]
    return c, t, marks, q, p


def position(m, at=np.r_[0.375, -0.195, 1.25], az=16.0, el=0.0, roll=0.0):
    R = euler("z", az) @ euler("y", -el) @ R0 @ euler("z", roll)
    s = Solver(m)
    q, err = s.solve(at, R, reg=0.15)
    q, err = s.solve(at, R, q, reg=0.01)
    p, U = s.fk(q)
    target = defaults(m, 1)
    target[:, AR] = q
    target[:, 56:58] = s.p.point(p + U @ np.r_[0.062, 0.022, 0.12])
    if err > 0.01:
        raise ValueError(f"Unreachable rise pose {err}")
    return target[0], R


def commands(
    design,
    dt=0.000125,
    goal=2.2,
    arm=0.52,
    sub=2.8,
    start=620,
    ramp=1120,
    end=2530,
    dur=4270,
    peak=22.0,
    correction=0.0,
    after=3340,
):
    c, _t, marks, _q, _path = design
    samples = plan(*design, goal, 0.0, arm)
    tick = np.arange(0, dur, 2)
    y = (
        smooth((tick - start) / ramp) * (peak + 17)
        - smooth((tick - end) / ramp) * (peak + 17 + sub)
    ) - 17
    if correction:
        y -= correction * smooth((tick - after) / 505.0)
    u = CubicSpline(marks, samples)(y)
    return u.clip(c.lo, c.hi).repeat(round(0.002 / dt), axis=0)
