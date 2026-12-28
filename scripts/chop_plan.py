"""Inverse-kinematic transport over a work surface with a fixed grasp frame."""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from t800_model import PALM
from t800_plan import Planner, defaults, smooth
from t800_trial import AR

BASE = np.array([0.395, -0.397, 1.149])
DELTA = np.array([0.015, 0.134, 0.0])
DURATION = 4420
HIGH = 0.078
LAY = 0.00084


def path(t, travel=DELTA, rise=HIGH, lay=LAY):
    z = (
        0.063 * (1.0 - smooth((t - 180) / 650))
        + rise * smooth((t - 1300) / 690)
        - (rise - lay) * smooth((t - 2730) / 720)
        + (0.059 - lay) * smooth((t - 3760) / 620)
    )
    return (
        BASE
        + smooth((t - 1820) / 1100)[..., None] * travel
        + z[..., None] * [0.0, 0.0, 1.0]
    )


def angles(
    m,
    orientation=(0.0, 0.142, -0.039),
    travel=DELTA,
    rise=HIGH,
    lay=LAY,
    verbose=False,
    origin=BASE,
    approach=None,
):
    P = Planner(m, "walk")
    lo = P.lo.copy()
    hi = P.hi.copy()
    lo[-2:] = [-0.355, -0.50]
    hi[-2:] = [0.355, 0.845]
    # Hold the selected inclination throughout approach, transfer and landing.
    a, b, c = orientation
    R = Rotation.from_euler("ZYX", [a, np.pi / 2 + b, c]).as_matrix()
    times = np.arange(0, DURATION + 1, 20)
    positions = path(times, travel, rise, lay) + (origin - BASE)
    if approach is not None:
        # Begin outside the camera ray so the hand doesn't hide the food.
        positions += (1.0 - smooth((times - 80.0) / 700.0))[:, None] * approach
    q0 = np.array([-0.41, -0.34, 0.18, -1.04, 1.27, 0.0, 0.0])
    saved = {}

    def solve(p):
        key = tuple(p)
        if key in saved:
            return saved[key]

        def cost(q):
            x, U = P.fk(q)
            return np.r_[
                65.0 * (p - x),
                9.0 * (U - R).ravel(),
                0.042 * (q - q0),
                q[-2:] * [0.116, 0.02],
            ]

        q = least_squares(
            cost, q0, bounds=(lo, hi), gtol=5.0e-10, ftol=1.0e-9, max_nfev=100
        ).x
        saved[key] = q
        return q

    knots = defaults(m, len(times))
    neck = {}
    focus = BASE + R @ [0.16, 0.0, 0.16]
    for i, p in enumerate(positions):
        knots[i, AR] = solve(p)
        end = tuple(focus + travel * smooth((times[i] - 1580) / 1380))
        if end not in neck:
            neck[end] = P.point(end)
        knots[i, P.head] = neck[end]
    spline = CubicSpline(times * 0.001, knots, bc_type="clamped")
    h = np.arange(DURATION + 1) * 0.001
    plan = np.stack([spline(h, i) for i in range(3)])
    if verbose:
        print(
            "range",
            np.array([plan[0][:, AR].min(0), plan[0][:, AR].max(0)]).round(3),
            "speed",
            abs(plan[1][:, AR]).max(0).round(3),
            "acc",
            abs(plan[2][:, AR]).max(0).round(3),
        )
        v = [P.fk(x) for x in knots[:, AR]]
        print(
            "fk mm err",
            np.max(abs(np.array([a[0] for a in v]) - positions)) * 1000,
            "axis err",
            np.max(abs(np.array([a[1] for a in v]) - R)),
            "neck",
            plan[0, 0, -2:],
        )
    return plan, R


def retarget(
    m,
    plan,
    shift,
    drop=(0.00496, -0.00104),
    lower=0.0,
    elevation=0.0,
    yaw=0.0,
    pickup=None,
    block_shift=None,
    travel=DELTA,
    release_yaw=None,
):
    """Update the Cartesian path by a small planar correction from one camera."""
    import mujoco as mj

    d = mj.MjData(m)
    h = m.body(PALM).id
    jac = np.zeros((6, m.nv))
    ticks = np.arange(0, DURATION + 1, 20)
    from_camera = smooth((ticks - 80.0) / 715) * (1.0 - smooth((ticks - 1810) / 1130))
    to_goal = smooth((ticks - 1810) / 1130)
    delta = from_camera[:, None] * np.asarray(shift) + to_goal[:, None] * np.asarray(
        drop
    )
    descent = (
        -lower
        * smooth((ticks - 2730.0) / 720.0)
        * (1.0 - smooth((ticks - 3760.0) / 620.0))
    )
    if elevation:
        descent += (
            elevation
            * smooth((ticks - 180.0) / 650.0)
            * (1.0 - smooth((ticks - 3760.0) / 620.0))
        )
    corr = np.zeros((len(ticks), 7))
    weights = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.28, 0.24])
    turn = bool(yaw or release_yaw)
    if turn:
        # Rotate the complete grasp around the **estimated** block center. A
        # rotation about the wrist alone translates the long tips by cm.
        pivot = (
            pickup
            + from_camera[:, None] * np.r_[block_shift, 0.0]
            + to_goal[:, None] * travel
        )
        azimuth = yaw * smooth((ticks - 80.0) / 715.0)
        if release_yaw is not None:
            azimuth += (release_yaw - yaw) * to_goal
        rotation = Rotation.from_euler("z", azimuth[:, None], degrees=True).as_matrix()
    for i, t in enumerate(ticks):
        if np.any(delta[i]) or descent[i] or turn:
            d.qpos[:58] = plan[0, t]
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            start = d.xpos[h].copy()
            mj.mj_jacBody(m, d, jac[:3], jac[3:], h)
            a = jac[:, AR] * weights
            dx = np.r_[delta[i], descent[i]]
            if turn:
                goal = pivot[i] + rotation[i] @ (start + dx - pivot[i])
                goal_R = rotation[i] @ d.xmat[h].reshape(3, 3)
                for _ in range(4):
                    dr = Rotation.from_matrix(
                        goal_R @ d.xmat[h].reshape(3, 3).T
                    ).as_rotvec()
                    residual = goal - d.xpos[h]
                    if max(np.linalg.norm(dr), np.linalg.norm(residual)) < 1.0e-10:
                        break
                    dq = (
                        weights * np.linalg.lstsq(a, np.r_[residual, dr], rcond=None)[0]
                    )
                    corr[i] += dq
                    d.qpos[AR] += dq
                    mj.mj_kinematics(m, d)
                    mj.mj_comPos(m, d)
                    mj.mj_jacBody(m, d, jac[:3], jac[3:], h)
                    a = jac[:, AR] * weights
                continue
            corr[i] = (
                weights * np.linalg.lstsq(a, np.r_[dx, np.zeros(3)], rcond=None)[0]
            )
            # Correct the small second-order translation and rotation errors.
            old = d.xmat[h].reshape(3, 3).copy()
            d.qpos[AR] += corr[i]
            mj.mj_kinematics(m, d)
            dr = Rotation.from_matrix(old @ d.xmat[h].reshape(3, 3).T).as_rotvec()
            residual = dx + start - d.xpos[h]
            corr[i] += weights * np.linalg.lstsq(a, np.r_[residual, dr], rcond=None)[0]
    spline = CubicSpline(ticks * 0.001, corr, bc_type="clamped")
    p = plan.copy()
    for j in range(3):
        p[j][:, AR] += spline(np.arange(DURATION + 1) * 0.001, j)
    return p
