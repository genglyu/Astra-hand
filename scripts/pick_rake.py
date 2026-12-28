"""Tabletop fallback for a shaft whose ends just exceed the pinch workspace.

Optimize the location of an extended fingertip. Leave wrist attitude redundant
instead of requiring the palm to be parallel to a specific grasp frame.
"""

from functools import lru_cache
from types import SimpleNamespace

import mujoco as mj
import numpy as np
from pick_reach import JOINTS, SEED, SIGMA, UP
from pick_shape import finger_mesh, frame, yaw
from pick_world import MOTORS
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from table_vision import DECK

POINT = np.array(
    [
        0.105,
        -0.15,
        0.15,
        0.0,
        0.08,
        -0.086,
        -0.07,
        0.06,
        0.05,
        0.171,
        0.015,
        0.12,
        0.06,
        -0.078,
        0.07,
        0.07,
        0.06,
        0.06,
        -0.079,
        0.12,
        0.09,
        0.12,
    ]
)


@lru_cache(maxsize=2)
def fingertip(far=False):
    from pen_lab import plant

    m = plant()
    d = mj.MjData(m)
    d.qpos[:22] = POINT
    if far:
        d.qpos[9:13] = [0.002, -0.058, 0.003, 0.147]
    mj.mj_forward(m, d)
    ids = np.flatnonzero(m.geom_bodyid == m.body("right_middle_DP").id)
    return np.vstack([finger_mesh(m, d, k) for k in ids])


def solve(ik, target, nominal, seed, local, first=False):
    r = np.clip(seed, ik.lo + 0.0001, ik.hi - 0.0001)
    weight = np.array([1.5, 1.0, 1.0, 1.0, 1.0, 1.0, 1.4, 1.2]) * (
        0.38 if first else 1.4
    )

    def error(q, derivative=False):
        p, R = ik.pose(q)
        contact = p + R @ local
        phi = Rotation.from_matrix(R @ nominal.T).as_rotvec()
        if derivative:
            mj.mj_comPos(ik.m, ik.d)
            mj.mj_jac(ik.m, ik.d, ik.jp, ik.jw, contact, ik.palm.id)
            a, b, c = phi
            cross = np.array([[0, c, -b], [-c, 0, a], [b, -a, 0.0]])
            return np.vstack(
                [
                    ik.jp[:, ik.joints] * 1e3,
                    6.0
                    * (np.eye(3) + 0.5 * cross + (cross @ cross) / 12.0)
                    @ ik.jw[:, ik.joints],
                    np.diag(weight),
                ]
            )
        return np.r_[1e3 * (contact - target), 6.0 * phi, (q - r) * weight]

    sol = least_squares(
        error,
        r,
        jac=lambda x: error(x, True),
        bounds=(ik.lo, ik.hi),
        ftol=3.0e-5,
        max_nfev=42 if first else 22,
    )
    err = np.linalg.norm(sol.fun[:3])
    return sol.x, err


def extend(ik, sight, report=None, *, previous=None):
    def no(why, err=0.0):
        if report is not None:
            report.append((why, round(float(err), 3)))

    side = int(sight.y > 0)
    s = 1 - 2 * side
    p = sight.center() * [1.0, s, 1.0]
    radial = p.copy()
    radial[2] = 0.0
    radial /= np.linalg.norm(radial)
    shaft = np.array([np.cos(sight.heading), s * np.sin(sight.heading), 0.0])
    if radial @ shaft < 0.0:
        shaft = -shaft
    normal = np.r_[-shaft[1], shaft[0], 0.0]
    if normal @ radial < 0:
        normal = -normal
    # Use the near third of the shaft. Limit the off-centre rolling moment
    # when a nearly transverse pen is already close to the edge.
    if p[0] < 0.29:
        normal = -normal
    axial = 0.056 * np.tanh(5.5 * (shaft @ radial))
    near = p - axial * shaft
    contact = near + 0.016 * normal + UP * 0.0022
    outward = near - np.array([0.0, -0.203, DECK])
    bearing = np.rad2deg(np.arctan2(outward[1], outward[0]))
    if p[0] < 0.29:
        bearing = 98.0
    attitude = yaw(bearing) @ frame(58.0)
    points = fingertip()
    pol = points @ attitude[2]
    local = points[np.argmin(pol)]
    seed = SEED.copy()
    seed[:5] = [0.78, -0.24, -0.88, -1.0, -0.4]
    if p[0] < 0.35:
        seed[:5] = [0.24, 0.5, -0.3, 0.36, -1.95]
    base, e = solve(ik, contact, attitude, seed, local, True)
    method = "rake"
    fingers = POINT.copy()
    _, R = ik.pose(base)
    local = points[np.argmin(points @ R[2])]
    B = R.copy()
    base, e = solve(ik, contact, B, base, local)
    if e > 0.25:
        # Fit a reachable tangent of the round shaft near its end. The
        # available angle is determined by residual reach, not trial outcomes.
        method = "tip_roll"
        fingers[9:13] = [0.002, -0.058, 0.003, 0.147]
        points = fingertip(True)
        q = np.array(
            [
                1.68 + np.arctan2(p[1], p[0]),
                0.09,
                -0.98,
                -1.20,
                0.086,
                1.20,
                0.106,
                0.04,
            ]
        )
        if previous is not None:
            q = previous * (SIGMA if side else 1.0)
        B = ik.pose(q)[1].copy()
        angle = 0.0
        endcap = p - 0.065 * shaft
        aim = endcap * [1.0, 1.0, 0.0]
        aim /= np.linalg.norm(aim)
        for k in range(12):
            pad = UP * np.cos(angle) - aim * np.sin(angle)
            contact = endcap + 0.006 * UP + 0.0043 * pad
            local = points[np.argmin(points @ (B.T @ pad))]
            base, e = solve(ik, contact, B, q, local, k == 0)
            B = ik.pose(base)[1].copy()
            q = base
            if report is not None:
                report.append((round(angle, 3), round(e, 3)))
            if e < 0.20 and k > 0:
                break
            if k > 0:
                angle = np.clip(angle + e / 14.0, 0.0, 0.72)
        if e > 0.26:
            return no("reach", e)
    swap = SIGMA if side else np.ones(8)
    shift = -normal * (0.048 if method == "tip_roll" else 0.110)
    high = UP * (0.044 if method == "tip_roll" else 0.060)
    sample = ik.rest.copy()
    sample[MOTORS[side]] = fingers

    def path(p, delta, q):
        u = np.linspace(0.0, 1.0, 23)
        qs = [q]
        for t in u[1:]:
            q, e = solve(ik, p + delta * t, B, q, local)
            if e > 0.36:
                return no("path", e)
            qs.append(q)
        curve = CubicSpline(u, np.asarray(qs) * swap)
        for step, q in zip(u, qs):
            sample[JOINTS[side]] = q * swap
            if not ik.clear(sample):
                return no("collision", step)
        return curve

    down = path(contact, high, base)
    if down is None:
        return
    draw = path(contact, shift, base)
    if draw is None:
        return
    up = path(contact + shift, high, draw(1.0) * swap)
    if up is None:
        return
    hand = SimpleNamespace(pre=fingers, sag=np.zeros(22))
    entry = ik.approach(side, hand, down(1.0) * swap, 0.0)
    exit_path = ik.approach(side, hand, up(1.0) * swap, 0.0)
    if entry is None or exit_path is None:
        return no("entry")
    return (method, side, entry, down, draw, up, exit_path[::-1], fingers, fingers)
