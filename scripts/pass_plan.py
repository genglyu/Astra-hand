"""A fingertip exchange with four independent contacts on the rim of one disk.

All coordinates below are reference *joint* positions, in radians. The
two prepared grips are at right angles on the rim. The object has no
weld, motor, command or state reset after initialization.
"""

import mujoco as mj
import numpy as np
from dual_trial import MIRROR, SIGNS, motion, poses
from magic_drop_plan import EDGE, GRIP, change, grip_control
from magic_model import Hand
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from t800_dual import AL, AR, LEFT_PALM, LH, NQ, PALM, RH
from t800_plan import smooth
from wrist_coin import unit
from wrist_profile import DISK, LINE, disk

DURATION = 4600
# Solution of a constrained two-arm IK fit. Both transforms map the
# prepared coin centers to the same point. The two normals oppose each
# other and the thumb-index lines are orthogonal.
MEETING = np.array(
    [
        -1.7384851476574052,
        0.6022320661293288,
        -1.6978239784234042,
        -1.2787366569567935,
        0.24342211423539373,
        -0.15499999923164928,
        -0.09642196915939522,
        -0.6593927564562607,
        -0.34370577414158654,
        0.8303058357520177,
        -1.181961076809112,
        -1.5119214744134828,
        0.0796088541983528,
        0.1549999992729875,
    ]
)
# Calibrated in the two fixed-palm simulation. The unloaded joint command
# follows a staged approach, preload and relaxation. No force sensor.
APPROACH_GAIN = 0.9261477991001978
HOLD_GAIN = 0.471045084475707
DIP_TRIM = 0.027227183818312895
STAGING_FRACTION = 0.08077859768426654
PRELOAD_FRACTION = 0.4550578308470359
THUMB_GAIN = 0.8252124273477759
RELAX = 0.2536927084338355


def controls(up, grip=0.38, weight=1.0):
    """Use a canonical hand frame for gravity and force-to-angle conversion."""
    h = Hand()
    m, d = h.m, h.d
    m.opt.gravity[:] = -9.81 * up
    h.pose(GRIP)
    kp = m.actuator_gainprm[:, 0]
    cmd = GRIP + d.qfrc_bias / kp
    J = np.zeros((3, 22))
    for i, name in enumerate(("thumb", "index")):
        b = d.body("right_" + name + "_DP")
        point = b.xpos + b.xmat.reshape(3, 3) @ EDGE[i] * 0.001
        mj.mj_jac(m, d, J, None, point, b.id)
        cmd += (
            J.T @ ((1 - 2 * i) * LINE * grip + up * (0.0075 * 9.81 * weight / 2.0))
        ) / kp
    opened = grip_control()[1].copy()
    h.pose(opened)
    return cmd, opened + d.qfrc_bias / kp, opened


def frames(m):
    d = mj.MjData(m)
    d.qpos[np.r_[AL, AR]] = MEETING
    mj.mj_kinematics(m, d)
    left, right = d.body(LEFT_PALM), d.body(PALM)
    L = left.xmat.reshape(3, 3).copy()
    R = right.xmat.reshape(3, 3).copy()
    a = left.xpos * 1000 + L @ MIRROR @ DISK
    b = right.xpos * 1000 + R @ DISK
    assert np.linalg.norm(a - b) < 0.001
    assert abs((L @ MIRROR @ LINE) @ (R @ LINE)) < 1e-5
    assert (L @ MIRROR @ disk()[:, 2]) @ (R @ disk()[:, 2]) < -0.99999
    return L, R


def retract(m, side, axes, direction, distance):
    """Fit an approach or withdrawal posture relative to the transfer point."""
    joint, h, B = (AR, PALM, np.eye(3)) if side == "right" else (AL, LEFT_PALM, MIRROR)
    base = MEETING[7:] if side == "right" else MEETING[:7]
    d = mj.MjData(m)
    d.qpos[joint] = base
    mj.mj_kinematics(m, d)
    start = d.body(h).xpos * 1e3 + axes @ B @ DISK

    def err(q):
        d.qpos[joint] = q
        mj.mj_kinematics(m, d)
        body = d.body(h)
        A = body.xmat.reshape(3, 3)
        tip = body.xpos * 1e3 + A @ B @ DISK
        return np.r_[
            tip - start - direction * distance,
            Rotation.from_matrix(A @ axes.T).as_rotvec() * 70.0,
            (q - base) * [7.0, 8.0, 10.0, 7.0, 7.0, 14.0, 14.0],
        ]

    lo, hi = m.jnt_range[joint].T.copy()
    hi[-2:] = 0.19
    lo[-2:] = -0.19
    ans = least_squares(err, base, bounds=(lo + 0.015, hi - 0.015), max_nfev=90)
    if np.linalg.norm(ans.fun[:3]) > 3.0:
        raise ValueError("Reach out of range")
    return ans.x


def receive(m, t, up, *, scale=1.0, balanced=False):
    hold, opened, start = controls(up)
    neutral = controls(up, grip=0.0, weight=0.0)[0]
    closure = (
        np.sign(GRIP - start) * m.dof_frictionloss[LH] / m.actuator_gainprm[22:44, 0]
    )
    closure[9:] = 0.0
    closure[8] = 0.0
    closure[:5] *= THUMB_GAIN
    closure *= scale
    near = neutral + (opened - neutral) * STAGING_FRACTION + APPROACH_GAIN * closure
    secure = neutral + (hold - neutral) * PRELOAD_FRACTION + HOLD_GAIN * closure
    secure[8] += DIP_TRIM
    ease = secure + (neutral - hold) * RELAX
    result = (
        opened
        + change(t, 1240, 1500, opened, near)
        + change(t, 1500, 1748, near, secure)
        + change(t, 1920, 2166, secure, ease)
    )
    if balanced:
        # Equalize arrival times, then remove the bias before the donor opens.
        # Map fingertip forces to setpoints through the same Jacobian as hold.
        direction = controls(up, grip=1.0, weight=0.0)[0] - neutral
        direction[:5] *= 0.05
        direction[5:9] *= -0.10
        bump = smooth((t - 1440) / 140) * (1.0 - smooth((t - 1700) / 150))
        result += np.outer(bump, direction)
    return result, start


def plan(
    m,
    receiver="left",
    *,
    angle=9.0,
    compensation=1.0,
    preload=0.38,
    arm_bias=None,
    balanced=False,
):
    """Move into a common workspace, transfer, separate, present the disk."""
    L, R = frames(m)
    axis = R @ disk()[:, 2]
    first = retract(m, "left", L, axis, 90.0)
    end = retract(m, "right", R, -axis, 90.0)
    show = retract(m, "left", L, unit(np.r_[0.14, 0.98, 0.16]), 93.0)
    clk = np.arange(DURATION + 1)
    q = np.zeros((DURATION + 1, NQ))
    q[:, AL] = (
        first
        + change(clk, 200, 1070, first, MEETING[:7])
        + change(clk, 2940, 3960, MEETING[:7], show)
    )
    q[:, AR] = MEETING[7:] + change(clk, 2350, 3210, MEETING[7:], end)
    if arm_bias is not None:
        q[:, AL] += np.array(arm_bias)
    q[:, 71:73] = (
        [0.16, 0.0]
        + change(clk, 200, 1130, np.r_[0.16, 0.0], np.r_[-0.14, -0.88])
        + change(clk, 3450, 4450, np.r_[-0.14, -0.88], np.r_[0.16, 0.22])
    )
    t = clk[:-1:2]
    receive_cmd, open_q = receive(
        m, t, L[2] @ MIRROR, scale=compensation, balanced=balanced
    )
    hold, opened, _ = controls(R[2], grip=preload)
    give = hold + change(t, 1890, 2190, hold, opened)
    q[:, RH] = GRIP
    q[:, LH] = open_q
    xyz = DISK * 0.001
    A = disk(angle)
    if receiver == "right":
        q[:, AL], q[:, AR] = q[:, AR] * SIGNS, q[:, AL] * SIGNS
        q[:, LH], q[:, RH] = q[:, RH].copy(), q[:, LH].copy()
        q[:, 72] *= -1.0
        xyz = MIRROR @ xyz
        A = MIRROR @ A @ MIRROR
        cmd = np.c_[receive_cmd, give]
    elif receiver == "left":
        cmd = np.c_[give, receive_cmd]
    else:
        raise ValueError("Expected left or right")
    d = poses(m, q[0], side="right" if receiver == "left" else "left", xyz=xyz, basis=A)
    return d, motion(q), cmd.repeat(round(0.002 / m.opt.timestep), axis=0)
