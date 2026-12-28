"""Independent preloaded joint springs, with optional separate damping.

The moving bodies use the vendor inertia. No extra linkage, shared tendon,
external mass, sensor, contact callback or joint coupling is needed.
"""

from functools import lru_cache

import numpy as np
from glove_preload import ASSISTED

# For each assisted axis specify stiffness, angle where residual is rated,
# residual torque and optional damping in N m/rad, degrees, N m, N m s/rad.
# The flexion entries match the end torque of the earlier virtual preload.
SPECS = {
    0: (0.070, 110.0, 0.135, 0.043),
    1: (1.330, 0.0, 0.205, 0.045),
    2: (0.047, 80.0, 0.175, 0.039),
    4: (0.019, 100.0, 0.060, 0.018),
}
for root in (9, 13, 18):
    SPECS[root] = (0.112, 90.0, 0.145, 0.049)
    SPECS[root + 1] = (0.36, 0.0, 0.0, 0.006)
    SPECS[root + 2] = (0.031, 100.0, 0.142, 0.026)
    SPECS[root + 3] = (0.013, 80.0, 0.062, 0.011)

K, ANGLE, TAU, D = np.asarray([SPECS[i] for i in ASSISTED]).T
REST = np.deg2rad(ANGLE) + TAU / K


def install(m, c, damper):
    """Native MuJoCo joint springs. No coupling between any two axes."""
    if m.neq or m.ntendon or np.any(m.jnt_stiffness[:22]):
        raise ValueError("Expected an unassisted Wave model")
    rng = np.random.default_rng(c.seed + 8473)
    factor = c.scale * rng.uniform(1.0 - c.scatter, 1.0 + c.scatter, len(ASSISTED))
    m.jnt_stiffness[ASSISTED] = K * factor
    m.qpos_spring[ASSISTED] = REST
    drag = np.zeros(22)
    drag[ASSISTED] = D * damper * (1.0 + c.damping)
    m.dof_damping[:22] += drag
    return drag


@lru_cache(maxsize=12)
def profile(damper=1.0):
    """The controller sees the nominal coefficients only."""
    q = np.deg2rad(np.arange(-32.0, 114.0, 1.0))
    distance = REST[:, None] - q
    return {
        "joints": ASSISTED.copy(),
        "q0": q[0],
        "dq": q[1] - q[0],
        "Nm": K[:, None] * distance,
        "J": 0.5 * K[:, None] * distance**2,
        "Ns": D * damper,
        "drag": np.zeros_like(distance),
    }
