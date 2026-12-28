"""Generate a reachable hand path with seven arm joints and point the head cameras."""

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from t800_model import HEAD, PALM, coords
from tricks import UP

UPWARD = {"poker": [0, 1, 0], "pen": [0, 0, 1], "walk": UP}
HOME = {
    "toss": [-0.65, -0.15, -0.2, -1.1, -1.7, 0.0, 0.16],
    "poker": [-1.10, -0.78, 1.04, -1.20, -1.28, 0.09, 0.1],
    "pen": [-0.37, -0.18, -0.6, -2.05, -1.85, 0.13, 0.34],
    "walk": [-0.48, -0.11, -0.03, -1.26, 1.49, 0.0, 0.05],
}
START = {
    "toss": [0.456, -0.306, 1.097],
    "apple": [0.460, -0.322, 1.105],
    "ball": [0.460, -0.322, 1.105],
    "walk": [0.44, -0.25, 1.28],
    "poker": [0.46, -0.235, 1.355],
    "pen": [0.193, -0.371, 1.49],
}


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x**3 * (10.0 - 15.0 * x + 6.0 * x**2)


class Planner:
    def __init__(self, m, task):
        self.m = m
        self.d = mj.MjData(m)
        self.k = m.body(PALM).id
        self.cam = m.body("LINK_O2S_LEFT_RGB").id
        self.a = coords(m)
        self.head = np.array([m.joint(n).qposadr[0] for n in HEAD])
        self.lo, self.hi = m.jnt_range[self.a].T.copy()
        self.lo += 0.023
        self.hi -= 0.023
        self.hi[1] = -0.065
        self.lo[-2:] = [-0.10, -0.022]
        self.hi[-2:] = [0.14, 0.37]
        self.task = task
        self.alias = "toss" if task in ("apple", "ball") else task
        self.up = np.asarray(UPWARD.get(task, [1.0, 0.0, 0.0]))
        self.center = np.asarray(START[task])
        self.home = np.array(HOME[self.alias])

    def fk(self, q):
        d = self.d
        d.qpos[self.a] = q
        mj.mj_kinematics(self.m, d)
        return d.xpos[self.k].copy(), d.xmat[self.k].reshape(3, 3).copy()

    def point(self, p):
        def residual(q):
            d = self.d
            d.qpos[self.head] = q
            mj.mj_kinematics(self.m, d)
            v = p - d.xpos[self.cam]
            return d.xmat[self.cam].reshape(3, 3)[:, 2] - v / np.linalg.norm(v)

        lo, hi = self.m.jnt_range[self.head].T
        return least_squares(residual, [0.17, -0.32], bounds=(lo + 0.025, hi - 0.025)).x

    def fit(self, target=None, initial=None):
        if initial is None:
            initial = self.home
        if target is None:
            target = self.center

        def residual(q):
            p, R = self.fk(q)
            return np.r_[
                4000 * (R[2] - self.up),
                50 * (p - target),
                np.array([0.24, 0.39, 0.31, 0.25, 0.26, 2.0, 1.5]) * (q - initial),
            ]

        q = least_squares(residual, initial, bounds=(self.lo, self.hi), max_nfev=460).x
        return q

    def path(self, times, shift=None, q0=None, yaw=None):
        q0 = self.fit() if q0 is None else np.array(q0)
        p0, R0 = self.fk(q0)
        u = np.tile(q0, (len(times), 1))
        focus = np.zeros((len(times), 3))
        last = q0
        for i, _t in enumerate(times):
            delta = 0.0 if shift is None else shift[i]
            turn = 0.0 if yaw is None else yaw[i]
            preferred = Rotation.from_rotvec([0.0, 0.0, turn]).as_matrix() @ R0

            def residual(q, delta=delta, preferred=preferred, last=last):
                p, R = self.fk(q)
                return np.r_[
                    60 * (p - p0 - delta),
                    2400 * (R[2] - self.up),
                    2.1 * (R - preferred).ravel(),
                    0.27 * (q - q0),
                    np.array([0.24, 0.24, 0.18, 0.22, 0.22, 3.6, 3.6]) * (q - last),
                    2.1 * (q[-2:] - q0[-2:]),
                ]

            if shift is not None and i:
                u[i] = least_squares(
                    residual, last, bounds=(self.lo, self.hi), max_nfev=40
                ).x
            last = u[i]
            pt, mat = self.fk(last)
            focus[i] = pt + mat @ (
                [0.056, 0.0, 0.09]
                if self.task in ("apple", "ball")
                else [0.014, 0, 0.166]
            )
        return u, focus


def defaults(m, n):
    knots = np.zeros((n, 58))
    knots[:, 13:20] = [-0.06, 0.14, 0.06, -0.27, 0.05, 0.02, -0.05]
    knots[:, 20:27] = [-0.18, 0.23, 0.32, -0.37, -0.43, -0.37, -0.43]
    assert np.all(knots[:, 20:27] >= m.jnt_range[20:27, 0]) and np.all(
        knots[:, 20:27] <= m.jnt_range[20:27, 1]
    )
    return knots


def toss_plan(m, planner, duration, scale, initial):
    q0 = planner.fit() if initial is None else np.asarray(initial)
    p0, R = planner.fk(q0)
    q1 = planner.fit(p0 + np.array([-0.0204, 0.012, 0.084]) * 0.8811 * scale, q0)
    t = np.arange(duration + 1) * 0.001
    u = defaults(m, len(t))
    u[:, planner.a] = q0 + smooth((t - 0.0318) / 0.8771)[:, None] * (q1 - q0)
    u[:, 56:] = planner.point(p0 + R @ [0.006, 0.018, 0.181] + [0, 0, 0.05])
    v = np.gradient(u, 0.001, axis=0)
    return np.stack([u, v, np.gradient(v, 0.001, axis=0)])


def sample_plan(m, task, duration, scale=1.0, initial=None):
    planner = Planner(m, task)
    if task == "toss":
        return toss_plan(m, planner, duration, scale, initial)
    ticks = np.linspace(0, duration, round(duration / 50) + 1)
    goal = None
    if task in ("apple", "ball"):
        travel = smooth((ticks - 320) / (duration * 0.50))
        back = smooth((ticks - duration * 0.56) / (duration * 0.37))
        goal = travel[:, None] * [-0.044, 0.156, 0.092] + back[:, None] * [
            0.025,
            -0.229,
            -0.049,
        ]
    if task == "walk":
        goal = smooth((ticks - 440.0) / (duration - 920))[:, None] * [0.0, 0.094, 0.078]
    if task == "pen":
        goal = smooth((ticks - 720.0) / max(1400, duration - 1500))[:, None] * [
            0.034,
            0.103,
            0.09,
        ]
    if task == "poker":
        goal = smooth((ticks - 790.0) / 980)[:, None] * [0.015, 0.059, 0.073]
    if goal is not None:
        goal *= scale
    if not scale:
        goal = None
    arm, focus = planner.path(ticks, goal, q0=initial)
    neck = np.array([planner.point(p) for p in focus])
    knots = defaults(m, len(ticks))
    knots[:, planner.a] = arm
    knots[:, planner.head] = neck
    spline = CubicSpline(ticks * 0.001, knots, bc_type="clamped")
    t = np.arange(duration + 1) * 0.001
    return np.stack([spline(t, i) for i in range(3)])


if __name__ == "__main__":
    from t800_model import build

    m = build("empty", False, dual=False)
    for k, t in zip(
        ["toss", "walk", "poker", "pen", "apple"], [1510, 4400, 1880, 5200, 5660]
    ):
        p = Planner(m, k)
        x = sample_plan(m, k, t)
        u = x[0][:, p.a]
        print(
            k,
            u[0].round(3),
            p.fk(u[0])[0].round(3),
            p.fk(u[-1])[0].round(3),
            "axis",
            p.fk(u[0])[1][:, 2].round(3),
            "peak rad/s",
            np.max(abs(x[1][:, p.a]), axis=0).round(2),
            "head",
            x[0, 0, 56:].round(2),
            flush=True,
        )
