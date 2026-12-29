"""A reversible finger motion. Inverse dynamics generates references only."""

from functools import lru_cache

import mujoco as mj
import numpy as np
from thumb_reseat_data import motion
from thumb_spin import initial
from thumb_trials import template

DECIDE = 20
PHOTO = 170
RETURN = 120
GRIP = np.array(
    [
        -3.2728137472085796,
        1.4253674676147794,
        1.3611173779648422,
        -1.42657359996718,
        0.12334136193525061,
        -0.5826639503136704,
        -1.1749639155361038,
        0.7324747301641652,
        -1.4625337368749454,
        0.6450947107631624,
        -1.1591717940884787,
        2.670717552298082,
    ]
)
STRIKE = np.array(
    [
        0.16613572124302117,
        8.298954034264156,
        -11.794602248650289,
        17.242718069457723,
        -2.7654080088586537,
        1.2557493802807247,
        3.04534956217717,
        0.43488298023508576,
    ]
)
BASE = motion(0, 0)


@lru_cache
def reference():
    # Free hand gravity/friction compensation, with pen away in this planning model.
    m = template()
    d = mj.MjData(m)
    d.qpos[:] = initial()
    d.qpos[23] = -0.2
    dest = BASE[0].copy()
    dest[[5, 6, 9, 10]] = [0.76, 0.008319756629300467, 0.81, 0.20161672953825904]
    f = np.linspace(0, 1, RETURN + 1)[:, None]
    f = f**3 * (10 + f * (-15 + 6 * f))
    q = (
        BASE[0]
        + (dest - BASE[0]) * np.r_[np.zeros((DECIDE, 1)), f, np.ones((199, 1)), 1 - f]
    )
    v = np.diff(q, axis=0) * 1000
    us = []
    for y, b, a in zip(q, np.vstack([np.zeros(22), v]), v):
        d.qpos[:22] = y
        d.qvel[:22] = b
        d.qacc[:22] = (a - b) * 1000
        mj.mj_inverse(m, d)
        us.append(
            y
            + (d.qfrc_inverse[:22] - m.actuator_biasprm[:, 2] * b)
            / m.actuator_gainprm[:, 0]
        )
    return np.array(us)


def prepare(h, x=GRIP):
    a, b, c, e, f, g, j, k, l, p, r, w = x
    ref = reference()
    z = np.r_[ref[:140], np.tile(ref[200], (h, 1)), ref[340:]]
    z[100 : 140 + h, 6] += 0.016
    z[100 : 140 + h, 10] -= 0.016
    z[:, 10] = np.minimum(0.31, z[:, 10])
    z[88 : 140 + h, 6] += a * 0.005
    z[88 : 140 + h, 10] += b * 0.005
    z[88:140, 6] += c * 0.004
    z[88:140, 10] += e * 0.004
    z[78 : 140 + h, 5] += f * 0.012
    z[78 : 140 + h, 9] += g * 0.012
    z[20:, 1] += j * 0.002
    z[140 + h : 180 + h, 6] += k * 0.009
    z[140 + h : 180 + h, 10] += l * 0.009
    z[-75:, 5] += p * 0.006
    z[-75:, 6] += r * 0.004
    z[-75:, 10] += w * 0.014
    z[:, 10] = np.minimum(0.31, z[:, 10])
    return z


def plan(hold, delay, shift=0, strike=STRIKE):
    if not 10 <= delay <= 600:
        raise ValueError("reply outside experiment")
    tail = BASE[110:].copy()
    if hold:
        prefix = prepare(PHOTO + delay - 140)
        tail[:33, [5, 6, 9, 10]] += strike[:4] * 0.001
        tail[10:50, [0, 1, 2, 4]] += strike[4:] * 0.001
        tail[:17, 10] = 0.31415
        tail[17, 10] = 0.185
    else:
        prefix = np.tile(BASE[0], (max(110, DECIDE + delay), 1))
        prefix[:DECIDE] = reference()[:DECIDE]
    tail[:33, 6] += shift * 0.001
    return np.r_[prefix, tail]
