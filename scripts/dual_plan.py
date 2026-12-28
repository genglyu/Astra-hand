"""Plan the two arms for an empty take and an actual palm catch.

Use a previously tested seven-joint reach as the geometric reference for
the coin hand. All joint accelerations, loads and body motion are then
recomputed in the coupled T800 with two Wave payloads. Mirror only the
targets, using the two distinct serial chains for dynamics and sensing.
"""

from functools import lru_cache

import mujoco as mj
import numpy as np
from catch_arm import advance
from dual_trial import MIRROR, SIGNS, motion, poses
from magic_coin import model as reference
from magic_drop_plan import CENTRE, DURATION, FOLD, GRIP, LEFT, SPREAD, change
from magic_model import euler
from palm_drop import trajectory
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from t800_dual import AL, AR, FROM_SINGLE, LEFT_PALM, LH, NATIVE, NQ, RH
from t800_model import mount
from wrist_profile import DISK, disk

# Coin in the covering hand's local frame (mm). This position was
# selected for edge visibility from the other wrist AND mutual clearance.
MEET = (70.0, 25.0, 180.0)


def fit(m, xyz, axes, offset, seed, *, wrist=0.15):
    """Fit the covering palm, leaving margin at both wrist joints."""
    d = mj.MjData(m)

    def residual(q):
        d.qpos[AL] = q
        mj.mj_kinematics(m, d)
        h = d.body(LEFT_PALM)
        A = h.xmat.reshape(3, 3)
        return np.r_[
            1000 * (h.xpos + A @ np.array(offset) * 0.001 - xyz),
            Rotation.from_matrix(A @ axes.T).as_rotvec() * 80,
            (q - seed) * [1, 2, 3, 2, 2, 25, 25],
        ]

    lo, hi = m.jnt_range[AL].T.copy()
    hi[-2:] = wrist
    lo[-2:] = -wrist
    best = least_squares(
        residual,
        seed.clip(lo + 0.05, hi - 0.05),
        bounds=(lo + 0.02, hi - 0.02),
        max_nfev=200,
    )
    return best.x


def targets(m, offset):
    A = euler("z", 38.0) @ LEFT @ euler("x", -9.0) @ euler("z", 20.0) @ mount(left=True)
    view = euler("z", -17.0) @ np.array(
        [[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]]
    )
    meet = fit(m, CENTRE, A, offset, np.r_[-1.34, 0.06, -1.02, -0.85, 0.22, 0.0, 0.0])
    start = fit(m, np.array([0.461, 0.131, 1.495]), A, [64, -21, 142], meet)
    show = fit(
        m,
        np.array([0.52, 0.155, 1.332]),
        view,
        [20, 0, 105],
        np.r_[-1.5, 0.4, -1.4, -1.57, -1.8, 0.0, 0.0],
    )
    return start, meet, show


def cover(waypoints):
    first, meet, show = waypoints
    t = np.arange(DURATION + 1)
    arm = (
        first
        + change(t, 200, 1120, first, meet)
        + change(t, 1430, 2210, meet, first)
        + change(t, 2100, 3500, first, show)
    )
    hand = (
        SPREAD
        + change(t, 1480, 2160, SPREAD, FOLD)
        + change(t, 2580, 3220, FOLD, SPREAD)
    )
    return arm, hand


@lru_cache(maxsize=2)
def blueprint(dt, preload):
    # Only joint references from the original motion synthesizer are used.
    # All original factory left finger channels are discarded.
    r = reference(wrist=True, low=True, dt=dt)
    u, p = trajectory(r, preload=preload)
    return u, advance(p)[0]


def plan(m, side, *, angle=9.0, preload=0.38, offset=MEET):
    u, p = blueprint(m.opt.timestep, preload)
    knots = targets(m, offset)
    arm, hand = cover(knots)
    base = np.zeros((DURATION + 1, NQ))
    base[:, NATIVE] = p[:, FROM_SINGLE]
    base[:, AL] = arm
    base[:, RH] = GRIP
    base[:, LH] = hand
    cmd = np.c_[u, hand[:-1:2].repeat(round(0.002 / m.opt.timestep), axis=0)]
    xyz = DISK * 0.001
    A = disk(angle)
    if side == "left":
        base[:, AL], base[:, AR] = base[:, AR] * SIGNS, base[:, AL] * SIGNS
        base[:, LH], base[:, RH] = base[:, RH].copy(), base[:, LH].copy()
        base[:, 72] *= -1.0
        cmd = cmd[:, np.r_[22:44, :22]]
        xyz = MIRROR @ xyz
        A = MIRROR @ A @ MIRROR
    elif side != "right":
        raise ValueError("Expected left or right")
    d = poses(m, base[0], side=side, xyz=xyz, basis=A)
    return d, motion(base), cmd
