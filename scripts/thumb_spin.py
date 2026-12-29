"""Fixed-wrist, open-loop thumb-tip spin. This module never sets the pen's velocity."""

import json
from xml.etree import ElementTree as ET

import hand
import mujoco as mj
import numpy as np
from pen_lab import compact
from scipy.spatial.transform import Rotation

POLICY = hand.ROOT / "controls/thumb_spin.json"
START = np.array(
    [
        1.31,
        -0.02,
        0.72,
        0.005,
        0.36,
        1.18,
        -0.20,
        0.018,
        0.02,
        0.74,
        0.31,
        1.55,
        1.1,
        1.4,
        0.25,
        0.67,
        0.3,
        0.02,
        1.32,
        0.265,
        0.64,
        0.28,
    ]
)
LAUNCH = [
    "middle_on",
    "thumb_on",
    "index_off",
    "middle_width",
    "index_side",
    "middle_side",
    "index_fold_delay",
    "middle_fold_delay",
    "cmc_fe",
    "cmc_aa",
    "mcp_fe",
    "ip",
    "index_flex_offset",
    "middle_flex_offset",
]
CATCH = [
    "index_on",
    "middle_on",
    "index_duration",
    "middle_duration",
    "thumb_on",
    "thumb_duration",
    "index_fe",
    "middle_fe",
    "index_aa",
    "middle_aa",
    "index_pip",
    "middle_pip",
    "pinch_on",
    "pinch_duration",
    "pinch_index_fe",
    "pinch_middle_fe",
    "pinch_index_aa",
    "pinch_middle_aa",
    "cmc_fe",
    "mcp_fe",
]


def plant():
    root = compact(hand.model(audit=True, as_xml=True))
    root.find("option").set("gravity", "0 0 -9.81")
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    m.opt.density = 1.2
    m.opt.viscosity = 1.8e-5
    assert m.nq == 29 and m.nv == 28 and m.neq == 0 and m.nu == 22
    assert np.array_equal(m.actuator_trnid[:, 0], np.arange(22))
    return m


def initial():
    q = Rotation.from_euler("xz", [-np.pi / 2, -np.pi / 2]).as_quat(scalar_first=True)
    return np.r_[START, 0.070, 0.016, 0.13552, q]


def parameters(key="selected"):
    entry = json.loads(POLICY.read_text())
    pulse = entry["first" if key == "first" else "selected"]
    grip = entry["catch" if key == "selected" else key + "_catch"]
    return np.array([pulse[k] for k in LAUNCH]), np.array([grip[k] for k in CATCH])


def launch(p):
    """Batch candidate pulses. Columns are absolute joint targets, one row per ms."""
    t = np.arange(250)[None, :]
    u = np.tile(START, (len(p), 250, 1))
    i, j, w, v, ii, jj, b, c, dx, dy, dz, dw, bi, bj = p.T[:, :, None]
    for col, start, end, level, rest in [
        (6, 0, w, ii, -0.25),
        (10, i, i + v, jj, 0.24),
    ]:
        u[:, :, col] = np.where(t < start, u[:, :, col], np.where(t < end, level, rest))
    u[:, :, 5] = np.where(t < w + b, 1.18 + bi, 1.425)
    u[:, :, 7] = np.where(t < w + b, 0.018, 0.43)
    u[:, :, 9] = np.where(t < i + v + c, 0.74 + bj, 1.44)
    u[:, :, 11] = np.where(t < i + v + c, 1.55, 0.96)
    u[:, :, 12] = np.where(t < i + v + c, 1.1, 0.72)
    for k, x in zip([0, 1, 2, 4], [dx, dy, dz, dw]):
        u[:, :, k] += x * np.clip((t - j) / 20, 0, 1)
    return u


def catch(rest, p, n):
    t = np.arange(n)[None, :] + 250
    u = np.tile(rest, (len(p), n, 1))
    a, b, j, k, l, o, aa, bb, ia, ma, ip, mp, delta, dt, af, bf, ax, bx, ty, tx = p.T[
        :, :, None
    ]
    for ix, beg, dur, pos, final in [
        (5, a, j, [aa, ia, ip, 0.65], [af, ax, ip, 0.65]),
        (9, b, k, [bb, ma, mp, 0.08], [bf, bx, mp, 0.08]),
    ]:
        for i, x in enumerate(pos):
            u[:, :, ix + i] += (x - rest[ix + i]) * np.clip((t - beg) / dur, 0, 1) + (
                final[i] - x
            ) * np.clip((t - delta) / dt, 0, 1)
    for ix, x in [(0, ty), (2, tx)]:
        u[:, :, ix] += x * np.clip((t - l) / o, 0, 1)
    return u


def commands(key="selected", *, grip=None):
    pulse, default = parameters(key)
    if grip is None:
        grip = default
    first = launch(pulse[None])[0]
    return np.vstack(
        [np.tile(START, (110, 1)), first, catch(first[-1], grip[None], 790)[0]]
    )
