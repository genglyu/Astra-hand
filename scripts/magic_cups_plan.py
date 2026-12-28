"""Grasp the top cup, nest, release, descend, and lift the pair by the lower rim."""

from functools import lru_cache
from itertools import pairwise

import mujoco as mj
import numpy as np
from chop_design import bounds
from chop_pickup_plan import Solver
from chop_pickup_plan import path as splinepath
from magic_cups_model import FAR, HT, NEAR, ORIGIN, PITCH, RAD, UP, G, X, quat
from magic_model import Hand, euler
from scipy.optimize import least_squares
from t800_plan import smooth
from t800_trial import HAND

# Simultaneous facet fit on thumb, index and middle distal elastomers.
# q in radians, translation in mm, rotation from cup coordinates to palm.
DUR = 6660
PATCH = (40, 58, 76)
COUNT = 3
GRIP = np.array(
    [
        1.3606084491772437,
        -0.1939289213154197,
        0.5022159040338677,
        -0.09277605356229193,
        0.35304361133855583,
        0.21643101249750504,
        -0.006925020417639605,
        0.9752370028808426,
        0.44419854658674196,
        0.23774180590668853,
        0.02765537630877832,
        1.0061037422318013,
        0.42253131478339545,
        0.19,
        0.13,
        0.78,
        0.3,
        0.055,
        0.13,
        0.18,
        0.62,
        0.43,
    ]
)
POINT = np.array([88.21804681597948, 19.317658740163704, 136.67848692858118])
AXES = np.array(
    [
        [-0.6109379685671376, -0.03712257845665494, -0.7908076332027839],
        [-0.00781608400110879, 0.9991341602466021, -0.040863659395665615],
        [0.791639884918608, -0.018784142169576384, -0.610699147378647],
    ]
)
ANG = np.radians([180.0, 20.0, -20.0])
NORM = np.c_[np.cos(ANG), np.sin(ANG), np.zeros(COUNT)]


@lru_cache
def shape(gap=6.0):
    q, p, A = GRIP, POINT, AXES
    h = Hand()
    m, d = h.m, h.d
    h.m.opt.gravity[:] = -9.81 * A[:, 2]
    h.pose(q)
    pt = []
    local = []
    ids = []
    for j, n in zip(PATCH, NORM):
        pts = h.pts(j)
        b = m.geom_bodyid[j]
        ids.append(b)
        point = pts[np.argmin((pts - p) @ A @ (n + 0.1 * G))]
        pt.append(point)
        local.append(d.xmat[b].reshape(3, 3).T @ (point - d.xpos[b] * 1e3))
    local = np.array(local)
    pt = np.array(pt)
    target = pt + gap * NORM @ A.T
    lo, hi = bounds(m, q, 0.12)
    lo += 0.018
    hi -= 0.018
    sig = np.r_[
        0.33, 0.15, 0.36, 0.14, 0.41, 0.23, 0.11, 0.34, 0.28, 0.23, 0.11, 0.34, 0.28
    ]

    def error(x):
        d.qpos[:13] = x
        mj.mj_kinematics(m, d)
        patch = d.xpos[ids] * 1e3 + np.einsum(
            "ijk,ik->ij", d.xmat[ids].reshape(COUNT, 3, 3), local
        )
        return np.r_[(patch - target).ravel(), 0.9 * (x - q[:13]) / sig]

    ans = least_squares(error, q[:13], bounds=(lo[:13], hi[:13]), x_scale=sig)
    opened = q.copy()
    opened[:13] = ans.x
    kp = m.actuator_gainprm[:, 0]
    h.pose(opened)
    pre = opened + d.qfrc_bias / kp

    h.pose(q)
    hold = q + d.qfrc_bias / kp
    J = np.empty((3, m.nv))
    load = np.zeros((2, m.nv))
    for i, (b, v, n) in enumerate(zip(ids, pt, NORM)):
        mj.mj_jac(m, d, J, None, v * 0.001, b)
        coeff = 1.0 if i == 0 else 0.5 / np.cos(ANG[i])
        load[0] -= J.T @ (A @ n) * coeff / kp
        load[1] += J.T @ A[:, 2] * (0.5 if i == 0 else 0.25) / kp
    return opened, pre, hold, load, p, A


def travel(t, st, ed, start, end):
    return np.outer(smooth((t - st) / (ed - st)), end - start)


def plan(
    m,
    *,
    near=NEAR,
    far=FAR,
    pad=1.35,
    grip=1.44,
    gap=6.0,
    gravity=0.55,
    place=(1.60, 1.45),
):
    opened, release, hold, loads, p, A = shape(gap)
    z1 = 0.35
    z2, z3 = place
    w = 0.02035 * 9.81  # Fixed mass estimate, also for perturbed specimens
    first = hold + [pad, w * gravity] @ loads
    second = hold + [grip, 2 * w * gravity] @ loads
    t = np.arange(0, DUR, 2)
    u = (
        release
        + travel(t, 640, 920, release, first)
        + travel(t, 2710, 2910, first, release)
        + travel(t, 3330, 3600, release, second)
        + travel(t, 5450, 5740, second, release)
    )
    clock = np.arange(0, DUR + 1, 20)
    z, along = np.zeros_like(clock, dtype=float), np.zeros_like(clock, dtype=float)
    heights = [
        (0, 70.0),
        (110, 70.0),
        (610, z1),
        (955, z1),
        (1530, 101.0),
        (2110, 101.0),
        (2660, PITCH + z2),
        (2950, PITCH + z2),
        (3290, z1),
        (3650, z1),
        (4230, 97.0),
        (4920, 97.0),
        (5420, z3),
        (5800, z3),
        (6500, 110.0),
    ]
    z += heights[0][1]
    for (a, h), (b, k) in pairwise(heights):
        z += (k - h) * smooth((clock - a) / (b - a))
    along += (
        56.0
        - 112.0 * smooth((clock - 1530.0) / 580.0)
        + 112.0 * smooth((clock - 4320.0) / 600.0)
    )
    C = ORIGIN + 0.001 * (np.outer(along, X) + np.outer(z, G))
    # Camera offsets are introduced smoothly after an identical observation pose.
    # For the complete cover-and-regrip interval we hold one registered center.
    near_time = smooth((clock - 1530.0) / 580.0) - smooth((clock - 4320.0) / 600.0)
    C += np.outer(smooth((clock - 100.0) / 465.0), far - FAR) + np.outer(
        near_time, near - NEAR - (far - FAR)
    )
    B = UP @ A.T
    points = C - 0.001 * (B @ p)
    s = Solver(m)
    s.hi[1] = 0.31
    head = s.p.point(ORIGIN + [0.0, 0.0, 0.065])
    ar = splinepath(s, clock, points, np.broadcast_to(B, (len(points), 3, 3)), head)
    return ar, u.repeat(round(0.002 / m.opt.timestep), axis=0), opened


def start(
    m,
    plan,
    fingers,
    *,
    near=NEAR,
    far=FAR,
    r=RAD,
    spin=(0.0, 0.0),
    ball_shift=(0.0, 0.0),
):
    """Reset once. No simulated body is placed or changed during the trick."""
    d = mj.MjData(m)
    d.qpos[:58] = plan[0, 0]
    d.qpos[HAND] = fingers
    Q = quat(UP)
    disk = [quat(UP @ euler("z", yaw)) for yaw in spin]
    seen = near + UP @ np.r_[ball_shift, HT + r] * 0.001
    d.qpos[58:] = np.r_[near, disk[0], far, disk[1], seen, Q, near + G * 0.001 * r, Q]
    mj.mj_forward(m, d)
    return d
