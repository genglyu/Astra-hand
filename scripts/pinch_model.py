"""Wave 01, fixed at the wrist, with two completely free flexible cards.

Measurements are in metres in MJCF, millimetres in the contact fit. +Y in
the card frame is downhill. +Z goes from thumb to index finger. Each sheet
has its own central free joint and a separate set of passive bends.
"""

from functools import lru_cache
from itertools import product
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from chop_design import bounds
from elastic_card import Stock
from magic_model import Hand, base_xml, compile_xml, euler
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from t800_model import text
from t800_plan import smooth

SHEET = Stock()
DT = 0.0000625
MU = 0.32
PAD = 0.96
TORSION = 0.0014
OPENING = np.array(
    [
        1.28116180590037,
        0.10769591517681,
        0.16043297723194,
        -0.07987875407034,
        0.09500000000013,
        0.64574836254477,
        0.00210533125131,
        1.05317152274205,
        0.01510000000327,
        0.21,
        0.14,
        0.6,
        0.37,
        0.27,
        0.175,
        0.7,
        0.68,
        0.035,
        0.32,
        0.16,
        0.73,
        0.6,
    ]
)
# Selected centre of the thumb elastomer edge and the opposed index facet.
# Local DP coordinates, calculated from the two vendor collision hulls.
PATCH = np.array(
    [
        [22.52093697739291, 3.96849403369992, -3.15499800147411],
        [23.84483509542203, 3.21790409265744, 2.26873595512874],
    ]
)
AXIS = np.array([-0.48090747588988, -0.44982303562972, 0.75258702902063])
CENTER = np.array([83.76706541850184, 32.5089149138985, 122.67564984356389])
OFFSET = np.array([5.0, 3.0, 0.0])
NAMES = ("a", "b")
LINKS = ("right_thumb_DP", "right_index_DP")
DURATION = 2400


def axes(angle=31.0):
    z = AXIS / np.linalg.norm(AXIS)
    x = np.cross([0.0, 1.0, 0.0], z)
    x /= np.linalg.norm(x)
    return np.c_[x, np.cross(z, x), z] @ euler("z", angle)


def xml(stock=SHEET, mu=MU, dt=DT, pad=PAD, angle=31.0, *, optical=False):
    root = base_xml()
    rot = axes(angle)
    root.find("option").attrib.update(
        timestep=str(dt), impratio="12", iterations="60", gravity=text(rot[:, 1] * 9.81)
    )
    world = root.find("worldbody")
    pairs = root.find("contact")
    if pairs is None:
        pairs = ET.SubElement(root, "contact")
    a, b = [stock.add(world, key) for key in NAMES]
    for shape in world.findall(".//geom"):
        if shape.get("name") in a + b:
            shape.set("friction", text([pad, TORSION, 0.0001]))
    for left, right in product(a, b):
        ET.SubElement(
            pairs,
            "pair",
            geom1=left,
            geom2=right,
            condim="3",
            friction=text([mu, mu, 0.000001, 0.000001, 0.000001]),
            solref=".00052 1",
            solimp=".985 .999 .00012",
        )
    if optical:
        from pinch_vision import optics

        optics(root, stock, rot)
    return root


def build(*args, **kwargs):
    return compile_xml(xml(*args, **kwargs))


def positions(m):
    return [m.jnt_qposadr[m.joint(k + "_free").id] for k in NAMES]


def initial(m, rot, offset=OFFSET):
    d = mj.MjData(m)
    d.qpos[:22] = OPENING
    for i, addr in enumerate(positions(m)):
        v = offset * 0.5 - np.r_[0.0, 0.0, 0.1005]
        d.qpos[addr : addr + 3] = (CENTER + (-1) ** i * (rot @ v)) * 0.001
        d.qpos[addr + 3 : addr + 7] = Rotation.from_matrix(rot).as_quat(
            scalar_first=True
        )
    mj.mj_forward(m, d)
    if d.ncon:
        raise ValueError("Initial intersections in the two-sheet grip")
    return d


def geometry(angle=31.0):
    rot = axes(angle)
    return {
        "a_tip_mm": PATCH[0].tolist(),
        "b_tip_mm": PATCH[1].tolist(),
        "compression_a": rot[:, 2].tolist(),
        "tangent": rot[:, 1].tolist(),
    }


def thumb_path(h, rot):
    q = OPENING
    h.pose(q)
    link = h.m.body(LINKS[0]).id
    init = q[:5]
    lo, hi = bounds(h.m, q, 0.1)
    scale = np.r_[0.32, 0.18, 0.20, 0.19, 0.25]
    rest = h.d.xmat[link].reshape(3, 3).copy()

    def residual(u, y):
        h.d.qpos[:5] = u
        mj.mj_kinematics(h.m, h.d)
        R = h.d.xmat[link].reshape(3, 3)
        point = h.d.xpos[link] * 1000 + R @ PATCH[0]
        return np.r_[
            (point - CENTER + 0.201 * rot[:, 2] - rot[:, 1] * y) * 10.0,
            (R - rest).ravel() * 2.2,
            (u - init) / scale,
        ]

    knots = np.linspace(-8.0, 8.0, 13)
    samples = []
    for y in knots:
        result = least_squares(
            lambda x, y=y: residual(x, y),
            init,
            bounds=(lo[:5] + 0.016, hi[:5] - 0.016),
            max_nfev=16,
        )
        samples.append(result.x)
    return CubicSpline(knots, samples)


@lru_cache(maxsize=12)
def control(goal=0.76, tangent=0.1, travel=5.0, angle=31.0):
    """Open-loop Wave position set points, encoder feedback in its 22 servos.

    Neither tactile readings nor the friction coefficient enter this routine.
    Load is a target used to compute compliance offsets, not an observed force.
    """
    h = Hand()
    rot = axes(angle)
    h.m.opt.gravity[:] = rot[:, 1] * 9.81
    path = thumb_path(h, rot)
    tick = np.arange(0, DURATION, 2)
    x = np.clip((tick - 650.0) / 1480.0, 0.0, 1.0)
    ramp = (
        np.where(
            x < 0.12,
            x * x / 0.24,
            np.where(x > 0.88, 0.88 - (1.0 - x) ** 2 / 0.24, x - 0.06),
        )
        / 0.88
    )
    normal = (0.16 + 0.84 * smooth(tick / 120.0)) * goal
    assist = tangent * smooth((tick - 650.0) / 125.0)
    cmds = []
    J = np.zeros((3, h.m.nv))
    kp = h.m.actuator_gainprm[:, 0]
    bodies = [h.m.body(k).id for k in LINKS]
    for u, n, f in zip(path(ramp * travel), normal, assist, strict=True):
        q = OPENING.copy()
        q[:5] = u
        h.pose(q)
        ctrl = q + h.d.qfrc_bias / kp
        for i, j in enumerate(bodies):
            point = h.d.xpos[j] + h.d.xmat[j].reshape(3, 3) @ PATCH[i] * 0.001
            mj.mj_jac(h.m, h.d, J, None, point, j)
            force = (-1) ** i * (rot[:, 2] * n + rot[:, 1] * f) - 0.01122 * rot[:, 1]
            ctrl += (J.T @ force) / kp
        cmds.append(ctrl)
    return np.stack(cmds)
