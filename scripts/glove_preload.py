"""Positive end-of-stroke bias as a virtual joint specification.

The higher preload is a *new* load case, not inferred from the 68-strip
CAD, and the fingers are never locked. Extra end torques are target spring
requirements; the old inertial overlay is held fixed for comparability.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from glove_bow import BASE
from glove_control import Glove
from glove_elastic import DIP, FE, PIP
from glove_profile import fixed_law

MCP = FE[1:]
MID = PIP[1:]
TIP = DIP[1:]
ASSISTED = np.array([0, 1, 2, 4, 9, 10, 11, 12, 13, 14, 15, 16, 18, 19, 20, 21])
FLEX = np.sort(np.r_[0, 2, 4, MCP, MID, TIP])
PRE = BASE / "preload"


@dataclass(frozen=True)
class Target:
    root: float = 0.145
    mid: float = 0.142
    tip: float = 0.062
    oppose: float = 0.135
    base: float = 0.205
    thumb: float = 0.175
    ip: float = 0.060
    retention: float = 0.70
    damping: float = 1.0
    taper: bool = False


DEFAULT = Target()
TAPER = Target(taper=True)


@lru_cache(maxsize=16)
def preload(target=DEFAULT):
    # Tail torque + a fraction of the original measured-in-simulation
    # stiffness profile. Extend the table to span thumb CMC flexion.
    law = fixed_law("free", "thumb_base")
    q = np.deg2rad(np.arange(-320, 1131) * 0.1)
    ref = law["q0"] + law["dq"] * np.arange(law["Nm"].shape[1])
    base = {
        j: np.interp(q, ref, y) for j, y in zip(law["joints"], law["Nm"], strict=True)
    }
    stiffness = {0: 0.07, **{int(j): 0.013 for j in TIP}}
    end = {
        0: 110.0,
        2: 80.0,
        4: 100.0,
        **{int(j): 90.0 for j in MCP},
        **{int(j): 100.0 for j in MID},
        **{int(j): 80.0 for j in TIP},
    }
    residual = {
        0: target.oppose,
        2: target.thumb,
        4: target.ip,
        **{int(j): target.root for j in MCP},
        **{int(j): target.mid for j in MID},
        **{int(j): target.tip for j in TIP},
    }
    drag = {
        0: 0.043,
        1: 0.045,
        2: 0.039,
        4: 0.018,
        **{int(j): 0.049 for j in MCP},
        **{int(j): 0.026 for j in MID},
        **{int(j): 0.011 for j in TIP},
    }
    curves = []
    damping = []
    for j in ASSISTED:
        if j in residual:
            lim = np.deg2rad(end[j])
            if j in stiffness:
                span = stiffness[j] * (lim - q)
            else:
                span = target.retention * (base[j] - np.interp(lim, q, base[j]))
            t = residual[j] + span
            if target.taper and (j in MID or j in TIP or j == 4):
                # Optional terminal compliance. The force remains positive at
                # every flexion angle. No state, time or contact trigger.
                floor = 0.120 if j in MID else (0.024 if j == 4 else 0.010)
                u = np.clip((np.rad2deg(q - lim) + 11.0) / 10.0, 0.0, 1.0)
                t = t - (residual[j] - floor) * u * u * (3.0 - 2.0 * u)
        elif j == 1:
            t = base[j] + target.base
        else:
            t = base[j]
        curves.append(t)
        damping.append(drag.get(j, 0.006) * target.damping)
    T = np.stack(curves)
    energy = np.c_[
        np.zeros(len(T)), -np.cumsum(0.5 * (T[:, 1:] + T[:, :-1]) * np.diff(q), axis=1)
    ]
    energy -= energy.min(1)[:, None]
    return {
        "joints": ASSISTED.copy(),
        "Nm": T,
        "J": energy,
        "q0": q[0],
        "dq": q[1] - q[0],
        "Ns": np.array(damping),
        "drag": np.zeros_like(T),
        "name": "terminal compliance"
        if target.taper
        else "constant residual plus elastic curve",
    }


def passive(target=DEFAULT, scale=1.0):
    return Glove(preload(target), elastic=scale, viscous=1.0)
