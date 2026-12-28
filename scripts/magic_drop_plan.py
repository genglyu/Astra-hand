"""Right rim pinch, cover, release, false take, and open-palm reveal.

Angles are in radians. The coin and the two distal elastomer facets are
specified in their own local frames (mm). There is no object trajectory.
"""

from functools import lru_cache

import mujoco as mj
import numpy as np
from chop_design import bounds
from chop_pickup_plan import Solver
from magic_coin import DIAMETER, MASS
from magic_model import Hand, euler
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from t800_plan import defaults, smooth
from t800_trial import AR
from wrist_profile import DISK, LINE, disk, orient

AL = np.arange(13, 20)
L_OPEN = np.r_[-0.69, 0.74, 0.15, -0.245, -0.33, -0.245, -0.35]
L_CLOSE = np.r_[-1.04, 0.80, 0.60, -1.22, -1.45, -1.26, -1.50]
L_SHOW = np.r_[-0.43, 0.78, 0.08, -0.095, -0.16, -0.12, -0.16]
LEFT = np.array([[-1.0, 0, 0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
CENTRE = np.r_[0.46, -0.067, 1.355]
DURATION = 4500

# Matched antipodal finger facets with a 5 µm diametral clearance.
# No contact with the palm until after the free fall.
GRIP = np.r_[
    0.8752364578100682,
    -0.22495434136990733,
    0.8982338531136269,
    -0.22044000176230907,
    0.07000000000000002,
    0.4793438295185848,
    0.11999999999999998,
    1.236245196977666,
    0.015100000000000079,
    0.32,
    0.12,
    0.62,
    0.48,
    0.49,
    0.106,
    0.84,
    0.65,
    0.045,
    0.58,
    0.17,
    0.85,
    0.75,
]
EDGE = np.array(
    [
        [25.25585141815313, 1.1032231664197687, -4.9385104080685425],
        [22.90611437418304, 3.7539141419200464, 2.6790663011381235],
    ]
)
FOLD = np.r_[
    0.5352048,
    -0.0055664,
    0.504236,
    -0.1189851,
    0.4266882,
    1.2403005,
    0.0585227,
    1.4146316,
    1.2435187,
    1.3276462,
    0.0426185,
    1.3518545,
    1.0594049,
    1.267674,
    -0.0047698,
    1.4358883,
    1.1501637,
    0.0708229,
    1.1228289,
    0.1362281,
    1.2787256,
    1.2214819,
]
SPREAD = np.r_[
    0.38,
    -0.017,
    0.33,
    -0.08,
    0.29,
    0.26,
    -0.055,
    0.35,
    0.24,
    0.28,
    0.042,
    0.31,
    0.19,
    0.24,
    0.105,
    0.45,
    0.33,
    0.045,
    0.32,
    0.19,
    0.53,
    0.46,
]
TURN = np.r_[-2.05, 0.48, -2.4, -1.59, -2.29, -0.28, -0.48]


def initial(angle=9.0):
    return np.r_[
        GRIP, DISK * 0.001, Rotation.from_matrix(disk(angle)).as_quat(scalar_first=True)
    ]


@lru_cache
def grip_control(preload=0.38):
    h = Hand()
    m, d = h.m, h.d
    up = orient(25.0, 22.0, 20.0)[2]
    m.opt.gravity[:] = -9.81 * up
    h.pose(GRIP)
    ids = np.array([m.body("right_" + word + "_DP").id for word in ("thumb", "index")])
    J = np.zeros((3, m.nv))
    ctrl = GRIP + d.qfrc_bias / m.actuator_gainprm[:, 0]
    for i, b in enumerate(ids):
        pt = d.xpos[b] + d.xmat[b].reshape(3, 3) @ EDGE[i] * 0.001
        mj.mj_jac(m, d, J, None, pt, b)
        ctrl += (
            J.T
            @ ((1 - 2 * i) * LINE * preload + up * MASS * 9.81 / 2.0)
            / m.actuator_gainprm[:, 0]
        )
    targets = DISK + np.outer([-DIAMETER / 2 - 7.0, DIAMETER / 2 + 7.0], LINE)
    targets[0] += np.r_[0.0, 5.0, 2.0]
    lo, hi = bounds(m, GRIP, 0.12)
    lo += 0.006
    hi -= 0.006
    scale = np.r_[0.5, 0.38, 0.51, 0.4, 0.72, 0.43, 0.27, 0.55, 0.77]

    def residual(x):
        d.qpos[:9] = x
        mj.mj_kinematics(m, d)
        R = d.xmat[ids].reshape(2, 3, 3)
        p = d.xpos[ids] * 1.0e3 + np.einsum("ijk,ik->ij", R, EDGE)
        return np.r_[(p - targets).ravel(), (x - GRIP[:9]) / scale * 2.6]

    sol = least_squares(
        residual, GRIP[:9].clip(lo[:9], hi[:9]), bounds=(lo[:9], hi[:9]), max_nfev=18
    )
    opened = GRIP.copy()
    opened[:9] = sol.x
    h.pose(opened)
    loose = opened + d.qfrc_bias / m.actuator_gainprm[:, 0]
    return ctrl, loose.clip(lo, hi)


class LeftArm(Solver):
    """Native three-finger T800 wrist. Seven arm and seven finger joints."""

    def __init__(self, m):
        super().__init__(m)
        self.lo, self.hi = m.jnt_range[AL].T.copy()
        self.lo += 0.034
        self.hi -= 0.034
        self.init = np.r_[-0.56, 0.32, -0.38, -1.36, 1.58, 0.0, -0.03]
        self.p.k = m.body("LINK_WRIST_ROLL_L").id
        self.p.a = AL

    def solve(self, p, R, ref=None, reg=0.16):
        if ref is None:
            ref = self.init
        j = np.zeros((13, 7))
        j[6:] = np.diag(self.pen * reg)

        def residual(q):
            x, B = self.p.fk(q)
            mj.mj_comPos(self.m, self.p.d)
            mj.mj_jacBody(self.m, self.p.d, self.jac[:3], self.jac[3:], self.p.k)
            j[:6, :] = self.jac[:, AL]
            j[:3] *= 100
            j[3:6] *= 12
            return np.r_[
                100 * (x - p),
                12 * Rotation.from_matrix(B @ R.T).as_rotvec(),
                self.pen * reg * (q - ref),
            ]

        r = least_squares(
            residual,
            ref,
            jac=lambda x: j.copy(),
            bounds=(self.lo, self.hi),
            max_nfev=32,
            ftol=1.0e-7,
            gtol=1.0e-8,
        )
        return r.x, np.linalg.norm(r.fun[:6])

    def reach(self, pt, az, tilt, roll, offset, seed=None):
        B = euler("z", az) @ LEFT @ euler("x", tilt) @ euler("z", roll)
        v = pt - B @ np.array(offset) * 0.001
        x, _ = self.solve(v, B, seed)
        x, e = self.solve(v, B, x, 0.012)
        if e > 0.001:
            raise ValueError("Left wrist out of range")
        return x


def change(t, a, b, x, y):
    return np.outer(smooth((t - a) / (b - a)), y - x)


def level_arm(p):
    """A second feedforward policy. Turn the palm up as it follows the fall.

    It uses the same visual gate as the original. None of the arm
    corrections depend on the simulated friction setting or contact state.
    """
    t = np.arange(len(p))
    shift = np.r_[0.0615, 0.0, 0.0, 0.0615, -0.205, 0.0, -0.108]
    follow = np.r_[0.059, 0.0, 0.0, 0.027, -0.171, 0.0, -0.034]
    show = np.r_[0.044, 0.0, 0.0, 0.019, -0.12, 0.0, -0.037]
    p[:, AR] += np.outer(smooth((t - 1318.0) / 330.0), shift)
    p[:, AR] += np.outer(smooth((t - 1670.0) / 872.0), follow - shift)
    p[:, AR] += np.outer(smooth((t - 3010.0) / 1010.0), show - follow)


def plan(
    m,
    *,
    preload=0.38,
    release=1240,
    delay=237,
    gather=1316,
    fold_time=325,
    turn=TURN,
    level=False,
    offset=(52.994186, -43.727428, -125.983966),
    hold_up=0.129,
):
    """500 Hz hand references and joint feedback only after the visual gate."""
    left = LeftArm(m)
    right = Solver(m)
    right.hi[1] = 0.34

    def reach(p, angles, seed=None):
        R = orient(*angles)
        v = p - R @ (DISK * 0.001)
        x, _ = right.solve(v, R, seed, 0.09 if seed is not None else 0.2)
        x, e = right.solve(v, R, x, 0.01 if seed is not None else 0.012)
        if e > 0.001:
            raise ValueError("Right wrist out of range")
        return x

    ar = reach(CENTRE, (25.0, 22.0, 20.0))
    rh = reach(np.r_[0.43, -0.18, 1.29], (17.0, 12.0, 19.0), ar)
    rs = reach(np.r_[0.465, -0.18, 1.32], (10.0, 15.0, 15.0), rh)
    meet = left.reach(CENTRE, 37.807253, -9.577454, 21.797966, offset)
    la = left.reach([0.46, 0.14, 1.425], 46.0, -7.0, 20.0, (30.0, -25.0, -140.0), meet)
    lb = left.reach([0.45, 0.11, 1.455], 46.0, -6.0, 18.0, (30.0, -25.0, -140.0), meet)
    focus = right.p.point(CENTRE)
    gaze = right.p.point([0.46, 0.095, 1.39])
    reveal = right.p.point([0.40, -0.16, 1.29])
    t = np.arange(DURATION + 1)
    p = defaults(m, len(t))
    p[:, AL] = (
        la
        + change(t, 310, 1140, la, meet)
        + change(t, 1260 + delay, 2220 + delay, meet, lb)
        + change(t, 2060, 3070, lb, turn)
    )
    # Sweep over the distal knuckles from above on both passes.
    p[:, 13] -= 0.073 * (smooth((t - 410.0) / 470.0) - smooth((t - 865.0) / 305.0))
    p[:, 13] -= hold_up * (
        smooth((t - 1240.0 - delay) / 322.0) - smooth((t - 1575.0 - delay) / 635.0)
    )
    p[:, AR] = ar + change(t, 1630, 2470, ar, rh) + change(t, 3200, 4080, rh, rs)
    p[:, 20:27] = (
        L_OPEN
        + change(t, 1340 + delay, 1735 + delay, L_OPEN, L_CLOSE)
        + change(t, 2690, 3110, L_CLOSE, L_SHOW)
    )
    p[:, 56:58] = (
        focus + change(t, 1490, 2340, focus, gaze) + change(t, 3100, 3940, gaze, reveal)
    )
    if level:
        level_arm(p)
    vel = np.gradient(p, axis=0) * 1e3
    acc = np.gradient(vel, axis=0) * 1e3
    t = np.arange(0, DURATION, 2)
    grip, loose = grip_control(preload)
    cmd = grip + change(t, release, release + 165, grip, loose)
    cmd += change(t, gather, gather + fold_time, loose, FOLD)
    cmd += change(t, 3420, 3990, FOLD, SPREAD)
    return cmd.repeat(round(0.002 / m.opt.timestep), axis=0), np.stack([p, vel, acc])
