"""Free pen in normal gravity. 22-channel periodic drive and three starting placements."""

from xml.etree import ElementTree as ET

import numpy as np
from demo import CONE, constants
from edge import LIMIT
from fruit import FINGER_DOF
from hand import ROOT, URDF, WAVE, axis, model
from scipy.spatial.transform import Rotation

DIR = ROOT / "outputs/v3/spin"
CACHE = ROOT / ".cache/spin"
PLACEMENTS = ("upper", "center", "lower")
FE = np.array([5, 9, 13, 18])
FINGERS = tuple(FINGER_DOF)
GROUPS = tuple(FINGER_DOF.values())
SETTLE = 180
HOLD = 720
PERIOD = 480
FWD = np.array([np.sin(CONE), 0.0, np.cos(CONE)])
POLE = np.array([np.cos(CONE), 0.0, -np.sin(CONE)])
BALANCE = 0.014
SOFT = constants(WAVE / "W01_firmware_joint_limits/joint_soft_limits.py")
SPEED = np.array(
    [
        float(j.find("limit").get("velocity"))
        for j in ET.parse(URDF).findall("joint")
        if j.get("type") == "revolute"
    ]
)
LOW = np.array(SOFT["HAND_SOFT_LIMIT_LOWER"])
HIGH = np.array(SOFT["HAND_SOFT_LIMIT_UPPER"])
# A conservative inner box valid across the complete flexion range of the drives.
LOW[FE] = -0.170
LOW[[14, 19]] = -0.034
HIGH[6] = 0.118
HIGH[1] = 0.0
HIGH[17] = 0.255
SCALE = np.array(
    [
        0.09,
        0.04,
        0.09,
        0.04,
        0.14,
        *([0.09, 0.042, 0.15, 0.085] * 3),
        0.035,
        0.09,
        0.042,
        0.15,
        0.085,
    ]
)
T = 2 * np.pi * np.arange(0, PERIOD, 2) / PERIOD
BASIS = np.column_stack(
    [np.ones_like(T), np.sin(T), np.cos(T), np.sin(2 * T), np.cos(2 * T)]
)


def make():
    m = model(slug_mm=49)
    m.opt.gravity[:] = 0, 0, -9.81
    assert m.nsensor == m.neq == 0 and m.nq == 29 and m.nu == 22 and m.nv == 28
    assert np.array_equal(m.actuator_trnid[:, 0], np.arange(22))
    return m


def placement(g):
    """Open around an unrestrained pen, before gravity and closure, with clearance."""
    if g not in range(3):
        raise ValueError("Unknown initial gap")
    q = np.zeros(29)
    q[:5] = 0.32, 0, 0.22, 0, 0.32
    bias = (0.0, 0.0, 0.067)[g]
    for k, j in enumerate(FE):
        if k in [g, g + 1]:
            q[j : j + 4] = [0.18, bias + (0.1 if k > g else -0.1), 0.25, 0.18]
        else:
            q[j : j + 4] = [0.83, -0.135 if k < g else 0.135, 0.95, 0.65]
    origin = np.array(
        [
            [0.0005, 0.02015, 0.0974],
            [0.00075, -0.00015, 0.0959],
            [0.00225, -0.0207, 0.0899],
        ]
    )[g]
    q[25:] = Rotation.from_euler("y", np.pi / 2 + 0.18).as_quat(scalar_first=True)
    q[22:25] = (
        origin
        + 0.060 * np.array([np.sin(0.18), -np.sin(bias), np.cos(0.18)])
        - BALANCE * axis(q[25:])
    )
    u = q[:22].copy()
    u[FE[g : g + 2] + 1] = bias + np.array([-0.05, 0.05])
    return q, u


def initial(g, delta):
    q = np.tile(placement(g)[0], (len(delta), 1))
    q[:, 22:25] += delta[:, :3]
    rot = Rotation.from_rotvec(np.column_stack((np.zeros(len(q)), delta[:, 3:5])))
    q[:, 25:] = (rot * Rotation.from_quat(q[:, 25:], scalar_first=True)).as_quat(
        scalar_first=True
    )
    return np.column_stack([np.zeros(len(q)), q, np.zeros((len(q), 28))])


def cases(n, seed, nominal=False, amp=1.0):
    rng = np.random.default_rng(seed)
    items = np.column_stack(
        [
            rng.uniform(-1.0, 1.0, (n, 5)) * LIMIT * amp,
            rng.uniform(13.0, 15.0, n),
            rng.uniform(0.65, 0.75, n),
            rng.uniform(-np.pi, np.pi, n),
        ]
    )
    if nominal:
        items[0] = 0, 0, 0, 0, 0, 14.0, 0.70, 0.0
    return items


def cycle(p):
    """Constant plus first and second harmonics. The same basis covers every actuator."""
    return np.clip(BASIS @ p, LOW, HIGH).repeat(2, axis=-2)


def digits(u):
    return [
        k for k, sl in FINGER_DOF.items() if np.ptp(u[:, sl], axis=0).max() > 1.0e-8
    ]


def components(q):
    a = axis(q[..., 25:29])
    com = q[..., 22:25] + BALANCE * a
    phi = np.arctan2(-a[..., 1], a @ FWD)
    radius = np.hypot(a @ FWD, a[..., 1])
    return a, com, phi, radius


def end_ramp(u, b, duration=100):
    """Smooth synchronized command ramp into a static hold."""
    w = np.clip((np.arange(0, HOLD, 2) + 2) / duration, 0.0, 1.0)[:, None]
    return (u + (3.0 - 2.0 * w) * w**2 * (b - u)).repeat(2, axis=0)
