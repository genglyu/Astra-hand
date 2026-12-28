"""Antipodal nail tips on a free coin. Millimetres for hand design, SI in MJCF."""

from functools import lru_cache
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from chop_design import bounds
from chop_pickup_plan import Solver, quat
from chop_pickup_plan import path as splinepath
from magic_coin import MASS, THICKNESS, token
from magic_model import Hand, base_xml, compile_xml, euler
from nails import attach
from scipy.optimize import least_squares
from t800_model import assemble, text
from t800_plan import smooth
from t800_trial import HAND
from wrist_sensor import attach as rig

O = np.r_[0.41, -0.32, 1.055]
TARGET = O + [0.0, 0.086, 0.0]
SHIFT = np.r_[-3.0, 4.0]
W = euler("z", 180.0)
DURATION = 3100
HEAD = np.r_[-0.04, 0.46]
HEIGHT = 70.0
# Fit both leading edges to the vertical land of the beveled rim with
# 3 micrometres of initial clearance. The rest of the hand stays clear.
GRIP = np.array(
    [
        1.1366779462896228,
        -0.0509506353724199,
        -0.39943576376877643,
        -0.28198851616353554,
        1.1604508330674461,
        1.0367249313225837,
        -0.08116685763854417,
        0.351235289859997,
        0.5101585643779445,
        0.69,
        0.04,
        0.86,
        0.47,
        0.7,
        0.12,
        0.8,
        0.6,
        0.1,
        0.65,
        0.19,
        0.76,
        0.65,
    ]
)
POS = np.array([27.840389673963102, 27.006368804194388, 158.04417329752383])
ROT = np.array(
    [
        [0.4025763221873171, 0.41942614994726685, -0.813642433477106],
        [0.4048838630469611, -0.8787653276941949, -0.25266688799026377],
        [-0.8209758597293245, -0.22771298509950552, -0.5235889935424246],
    ]
)
PATCH = np.array(
    [
        [-14.003, 0.0, 1.039999999999992],
        [14.003000653296937, -0.009087460032635164, 1.0430265314257952],
    ]
)
TIPS = ("nail_index", "nail_thumb")


def scene(root, origin, axes=None, *, table=0.56, bevel=0.48, dt=0.00025, mass=MASS):
    if axes is None:
        axes = np.eye(3)
    root.find("option").attrib.update(
        timestep=str(dt), integrator="implicit", impratio="14", iterations="50"
    )
    ET.SubElement(
        root.find("worldbody"),
        "geom",
        name="surface",
        size=".185 .176 .014",
        pos=text(origin - [0.0, 0.0, 0.014]),
        type="box",
        quat=text(quat(axes)),
        rgba=".16 .25 .31 1",
        priority="2",
        condim="4",
        friction=text([table, 0.0005, 0.0001]),
        solref=".001 1.1",
        solimp=".97 .997 .0002",
    )
    token(root, bevel=bevel, mass=mass)
    m = compile_xml(root)
    assert m.nu == 58 and m.nq == 65
    return m


def model(
    visual=False, *, nail=True, mu=0.38, ext=1.6, surface_mm=0.0, low=False, **kwargs
):
    root = assemble("empty", visual, dual=False)
    rig(root, low=low)
    if nail:
        attach(root, extension=ext, friction=mu)
    return scene(root, O + [0.0, 0.0, surface_mm * 0.001], **kwargs)


@lru_cache
def design(gap=1.25):
    root = base_xml()
    attach(root)
    h = Hand(root)
    m, d = h.m, h.d
    m.opt.gravity[:] = -9.81 * ROT[2]
    h.pose(GRIP)
    kp = m.actuator_gainprm[:, 0]
    b = [m.geom_bodyid[m.geom(k).id] for k in TIPS]
    points = (PATCH - POS) @ ROT
    local = np.einsum(
        "kji,kj->ki", d.xmat[b].reshape(2, 3, 3), points - d.xpos[b] * 1.0e3
    )
    hold = GRIP + d.qfrc_bias / kp
    J = np.zeros((3, m.nv))
    loads = np.zeros((2, m.nv))
    for i, k in enumerate(b):
        mj.mj_jac(m, d, J, None, points[i] * 0.001, k)
        loads[0] += J.T @ (ROT.T @ [(1 - 2 * i), 0.0, 0.0]) / kp
        loads[1] += J.T @ ROT[2] / kp
    # Solve an opening which moves both material points horizontally
    # without scraping the surface during the subsequent approach.
    tar = points + np.outer([-gap, gap], ROT[0])
    lo, hi = bounds(m, GRIP, 0.16)
    sig = np.r_[0.33, 0.15, 0.36, 0.14, 0.41, 0.23, 0.11, 0.34, 0.28]

    def err(x):
        d.qpos[:9] = x
        mj.mj_kinematics(m, d)
        pts = d.xpos[b] * 1e3 + np.einsum(
            "ijk,ik->ij", d.xmat[b].reshape(2, 3, 3), local
        )
        return np.r_[(pts - tar).ravel(), 0.7 * (x - GRIP[:9]) / sig]

    ans = least_squares(err, GRIP[:9], bounds=(lo[:9], hi[:9]), x_scale=sig)
    opened = GRIP.copy()
    opened[:9] = ans.x
    h.pose(opened)
    pre = opened + d.qfrc_bias / kp
    return opened, pre, hold, loads


def motion(
    m,
    estimated=O,
    *,
    pad=0.43,
    z0=-0.215,
    gap=1.25,
    dz=0.29,
    start=O,
    target=TARGET,
    scan=0,
    span=52.0,
):
    """One arm registration from the initial wrist view, then a fixed target."""
    opened, pre, hold, loads = design(gap)
    s = Solver(m)
    s.hi[1] = 0.31
    closed = hold + [pad, 0.035] @ loads
    t = np.arange(-scan, DURATION, 2)
    clock = np.arange(-scan, DURATION + 1, 20)
    z = (
        z0
        + HEIGHT * (1.0 - smooth((clock - 80.0) / 360.0))
        + HEIGHT * smooth((clock - 780.0) / 420.0)
    )
    z -= (HEIGHT + z0 - dz) * smooth((clock - 1855.0) / 415.0) - HEIGHT * smooth(
        (clock - 2570.0) / 485.0
    )
    side = smooth((clock - 1310.0) / 540.0)
    grip = smooth((t - 460.0) / 250.0) - smooth((t - 2280.0) / 270.0)
    pos = start + 0.001 * (W @ POS + np.outer(z, [0.0, 0.0, 1.0]))
    if scan:
        offset = smooth((-clock - 40.0) / (scan - 100.0))
        pos += np.outer(offset, [-span, span, 0.0]) * 0.001
    pos += np.outer(
        smooth((clock - 80.0) / 360.0) - side, estimated - start
    ) + np.outer(side, target - start)
    ar = splinepath(
        s, clock + scan, pos, np.broadcast_to(W @ ROT, (len(clock), 3, 3)), HEAD
    )
    u = (pre + np.outer(grip, closed - pre)).repeat(
        round(0.002 / m.opt.timestep), axis=0
    )
    return ar, u, opened


def initial(m, ar, opened, shift=SHIFT, spin=0.0, height_mm=0.0):
    d = mj.MjData(m)
    d.qpos[:58] = ar[0, 0]
    d.qpos[HAND] = opened
    d.qpos[58:] = np.r_[
        O + 0.001 * np.r_[shift, THICKNESS / 2 + height_mm], quat(W @ euler("z", spin))
    ]
    mj.mj_forward(m, d)
    return d
