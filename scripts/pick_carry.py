"""Smooth geometric transport for arm configurations on different IK branches.

A fixed pair of endpoint configurations, free intermediate joints, soft
pen level and elevation costs, second differences in normalized joint space.
No control, predicted physics, or object parameters are used in this planner.
"""

import mujoco as mj
import numpy as np
from pass_path import timed_spline
from pick_reach import JOINTS, RATE, SIGMA
from pick_shape import yaw
from pick_world import MOTORS
from scipy.optimize import least_squares
from table_vision import DECK


def bridge(ik, g, side, a, b, start, end):
    n = 15
    alpha = np.arange(1, n + 1)[:, None] / (n + 1)
    guide = a + alpha * (b - a)
    guide[:, 2] += 0.042 * 4 * alpha[:, 0] * (1 - alpha[:, 0])
    reference = start + alpha * (end - start)
    R = g.pose()[1]
    axis = R.T @ yaw(g.yaw)[:, 1]
    lever = R.T @ (g.xyz * np.array([1.0, 1.0, -1.0]) * 0.001)
    swap = SIGMA if side else 1.0
    # The straight joint interpolation has zero second difference.
    # The term on its deviation regularizes curvature including both ends.
    weights = np.diag(np.array([1.7, 1.0, 1.0, 1.0, 1.0, 1.0, 1.45, 1.25]))
    D = np.diff(np.eye(n + 2), n=2, axis=0)[:, 1:-1]
    regular = np.vstack([np.kron(np.eye(n), weights * 1.9), np.kron(D, weights * 54.0)])
    gain = np.array([15.0, 15.0, 182.0])
    tilt = 24.0
    size = 8 * n

    def residual(y, *, compute=False):
        rows = y.reshape(n, 8)
        if compute:
            A = np.zeros((n * 4, size))
        else:
            values = np.empty((n, 4))
        for j, q in enumerate(rows):
            p, B = ik.pose(q)
            z = p + B @ lever
            direction = B @ axis
            if compute:
                mj.mj_comPos(ik.m, ik.d)
                mj.mj_jac(ik.m, ik.d, ik.jp, ik.jw, z, ik.palm.id)
                A[j * 4 : j * 4 + 3, j * 8 : j * 8 + 8] = (
                    gain[:, None] * ik.jp[:, ik.joints]
                )
                A[j * 4 + 3, j * 8 : j * 8 + 8] = tilt * (
                    direction[1] * ik.jw[0, ik.joints]
                    - direction[0] * ik.jw[1, ik.joints]
                )
            else:
                values[j, :3] = (z - guide[j]) * gain
                values[j, 3] = direction[2] * tilt
        if compute:
            return np.vstack([A, regular])
        return np.r_[values.ravel(), regular @ (y - reference.ravel())]

    fit = least_squares(
        residual,
        reference.ravel(),
        jac=lambda y: residual(y, compute=True),
        bounds=(np.tile(ik.lo, n), np.tile(ik.hi, n)),
        ftol=1.0e-5,
        max_nfev=29,
    )
    knots = np.vstack([start, fit.x.reshape(n, 8), end])
    curve = timed_spline(knots, RATE, 1450, margin=1.30)
    if (
        len(curve) > 5400
        or (curve < ik.lo - 0.002).any()
        or (curve > ik.hi + 0.002).any()
    ):
        return
    q0 = ik.rest.copy()
    q0[MOTORS[side]] = g.close
    for q in curve[::13]:
        p, B = ik.pose(q)
        z = p + B @ lever
        if abs((B @ axis)[2]) > 0.19 or z[2] < DECK + 0.047:
            return
        q0[JOINTS[side]] = q * swap
        if not ik.clear(q0):
            return
    return curve * swap
