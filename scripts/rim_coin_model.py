"""Bare Wave pads. Slide to the edge, release, and regrasp across the thickness."""

from functools import lru_cache

import mujoco as mj
import numpy as np
from chop_design import bounds
from chop_pickup_plan import Solver, quat
from chop_pickup_plan import path as splinepath
from magic_coin import THICKNESS
from magic_model import Hand, euler
from nail_coin_model import HEAD, scene
from nails import attach
from scipy.optimize import least_squares
from t800_model import assemble
from t800_plan import smooth
from t800_trial import AR, HAND
from wrist_sensor import attach as rig

EDGE = np.r_[0.412, -0.341, 1.041]
W = euler("z", 18.0)
BEGIN = 20.0
SHIFT = 17.35
LAND = 4.15
SIDE = -48.0
DURATION = 5000
# Coin-centered pad fit. +X inward on the table, +Z up.
GRIP = np.array(
    [
        1.1717572553588889,
        0.07643587694252515,
        0.13111640463271687,
        -0.07459086613958926,
        0.17877724442372064,
        0.6345162759623184,
        -0.08963507324359336,
        1.0777892650967404,
        0.21316283205789863,
        0.44,
        0.085,
        0.9,
        0.68,
        0.55,
        0.115,
        1.11,
        0.68,
        0.07,
        0.72,
        0.11,
        1.23,
        0.88,
    ]
)
ROT = np.array(
    [
        [0.6279700366503724, 0.27856977921603154, 0.7266722171494321],
        [0.5983528778553963, -0.769878800373859, -0.22194698983557526],
        [0.49762181084785895, 0.5741824717304094, -0.6501438475645721],
    ]
)
P = np.array([-163.50024665243726, 7.303508337596902, 13.675458929415793])
PATCH = np.array(
    [
        [-10.73336527159077, 0.3264191925609703, 2.1025002034330136],
        [-10.96663472840919, -0.3264191925609703, -0.0025002034330139367],
    ]
)


def model(
    visual=False,
    *,
    table=0.32,
    dt=0.00025,
    friction=0.70,
    nail=False,
    compliance=0.6,
    time_constant=0.0012,
    low=False,
    **kwargs,
):
    root = assemble("empty", visual, dual=False)
    rig(root, low=low)
    if nail:
        attach(root)
    m = scene(root, EDGE + 0.185 * W[:, 0], W, table=table, dt=dt, **kwargs)
    # Bare pad compression and surface compliance are approximations.
    # Use the same contact parameters throughout the slide and regrasp.
    coin = m.geom("token").id
    plate = m.geom("surface").id
    m.geom_priority[coin] = 1
    m.geom_friction[coin, 0] = friction
    m.geom_solref[[coin, plate]] = [time_constant, 1.0]
    m.geom_solimp[[coin, plate], :3] = [
        compliance,
        min(0.997, 1.0 - (1.0 - compliance) * 0.2),
        0.00024,
    ]
    return m


@lru_cache
def design(gap=1.1, preload=0.68, force=0.81, peek=6.0):
    h = Hand()
    m, d = h.m, h.d
    m.opt.gravity[:] = -9.81 * ROT[2]
    h.pose(GRIP)
    b = m.geom_bodyid[[40, 58]]
    kp = m.actuator_gainprm[:, 0]
    points = (PATCH - P) @ ROT
    local = np.einsum(
        "kji,kj->ki", d.xmat[b].reshape(2, 3, 3), points - d.xpos[b] * 1.0e3
    )
    hold = GRIP + d.qfrc_bias / kp
    J = np.zeros((3, m.nv))
    for i, k in enumerate(b):
        mj.mj_jac(m, d, J, None, points[i] * 0.001, k)
        hold += J.T @ ROT[2] * (preload * (2 * i - 1) + 0.041) / kp
    lo, hi = bounds(m, GRIP, 0.18)
    lo[1] = -0.264
    hi[1] = 0.25
    lo[6] = -0.26
    hi[6] = 0.12
    sig = np.r_[0.33, 0.15, 0.36, 0.14, 0.41, 0.23, 0.11, 0.34, 0.28]

    def move(height):
        tar = points + np.outer([height, -height], ROT[2])

        def err(x):
            d.qpos[:9] = x
            mj.mj_kinematics(m, d)
            pts = d.xpos[b] * 1e3 + np.einsum(
                "ijk,ik->ij", d.xmat[b].reshape(2, 3, 3), local
            )
            return np.r_[(pts - tar).ravel(), 0.66 * (x - GRIP[:9]) / sig]

        ans = least_squares(err, GRIP[:9], bounds=(lo[:9], hi[:9]), x_scale=sig)
        q = GRIP.copy()
        q[:9] = ans.x
        return q

    opened = move(gap)
    h.pose(opened)
    pre = opened + d.qfrc_bias / kp
    # Under the tabletop, point the index down. This is also the
    # posture used to look at the coin between pressing and pinching.
    loose = move(peek)
    loose[5:] = GRIP[5:]
    loose[5] -= 0.574
    loose[9] -= 0.215
    loose[13] -= 0.14
    h.pose(loose)
    free = loose + d.qfrc_bias / kp
    press = loose.copy()
    press[:5] = GRIP[:5]
    h.pose(press)
    mj.mj_jac(m, d, J, None, points[0] * 0.001, b[0])
    tap = press + d.qfrc_bias / kp - J.T @ ROT[2] * force / kp
    return loose, free, tap, pre, hold


def transition(t, a, b):
    return smooth((t - a) / (b - a))


def action(m, **kwargs):
    opened, free, tap, pre, hold = design(**kwargs)
    t = np.arange(0, DURATION, 2)
    u = free + np.outer(
        transition(t, 510.0, 770.0) - transition(t, 1250.0, 1470.0), tap - free
    )
    u += np.outer(transition(t, 1580.0, 2000.0), pre - free) + np.outer(
        transition(t, 2170.0, 2450.0), hold - pre
    )
    u += np.outer(transition(t, 4390.0, 4610.0), pre - hold)
    return u.repeat(round(0.002 / m.opt.timestep), axis=0), opened


def path(m, *, aim=3.0, along=0.0, slide=SHIFT):
    s = Solver(m)
    s.hi[1] = 0.31
    t = np.arange(0, DURATION + 1, 20)
    ready = BEGIN + 11.75
    x = (
        ready
        - (ready + 32.0) * (1.0 - transition(t, 50.0, 480.0))
        - slide * transition(t, 870.0, 1210.0)
    )
    x += (-29.0 - ready + slide) * transition(t, 1490.0, 1850.0) + (
        29.0 + aim
    ) * transition(t, 1850.0, 2150.0)
    y = along * transition(t, 1830.0, 2150.0) + (SIDE - along) * transition(
        t, 3100.0, 3610.0
    )
    z = 55.0 * transition(t, 2520.0, 3100.0) - 55.0 * transition(t, 3930.0, 4380.0)
    x -= 29.0 * transition(t, 2500.0, 3080.0)
    x += (29.0 + LAND - aim) * transition(t, 3550.0, 3960.0) - 29.0 * transition(
        t, 4630.0, 4990.0
    )
    pos = EDGE + 0.001 * ((P + np.c_[x, y, z]) @ W.T)
    return splinepath(s, t, pos, np.broadcast_to(W @ ROT, (len(t), 3, 3)), HEAD)


def initial(m, ar, opened, offset=(0.0, 0.0), spin=0.0):
    d = mj.MjData(m)
    d.qpos[:58] = ar[0, 0]
    d.qpos[HAND] = opened
    xyz = EDGE + 0.001 * W @ np.r_[BEGIN + offset[0], offset[1], THICKNESS / 2]
    d.qpos[58:] = np.r_[xyz, quat(W @ euler("z", spin))]
    mj.mj_forward(m, d)
    return d


def refine(m, base, xy):
    """Blend trajectories and both time derivatives after the observation."""
    revised = path(m, aim=xy[0], along=xy[1])
    sample = np.arange(DURATION + 1)
    t = np.clip((sample - 1690.0) / 140.0, 0.0, 1.0)
    r = smooth(t)[:, None]
    d1 = (30.0 * t**2 * (1.0 - t) ** 2 / 0.14)[:, None]
    d2 = (60.0 * t * (1.0 - t) * (1.0 - 2.0 * t) / 0.14**2)[:, None]
    new = base.copy()
    diff = (revised - base)[:, :, AR]
    new[0][:, AR] += r * diff[0]
    new[1][:, AR] += r * diff[1] + d1 * diff[0]
    new[2][:, AR] += r * diff[2] + 2.0 * d1 * diff[1] + d2 * diff[0]
    return new
