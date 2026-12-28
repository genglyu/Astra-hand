"""One right-to-left-to-right exchange with optional optical wrist correction."""

import mujoco as mj
import numpy as np
from dual_trial import MIRROR, NQ, motion
from magic_drop_plan import change
from pass_plan import DURATION, MEETING, controls, frames, receive
from pass_plan import plan as first
from t800_dual import AL, AR, PALM
from wrist_profile import DISK

END = 9000


def plan(m, *, angle=9.0, preload=0.38, arm_bias=None, return_bias=None):
    d, p, u = first(
        m, "left", balanced=True, angle=angle, preload=preload, arm_bias=arm_bias
    )
    L, R = frames(m)
    q = p[0]
    t = np.arange(END - DURATION + 1)
    back = np.repeat(q[-1:], len(t), axis=0)
    left = MEETING[:7] + (np.asarray(arm_bias) if arm_bias is not None else 0.0)
    back[:, AL] += change(t, 150, 1150, q[-1, AL], left) + change(
        t, 2800, 3760, left, q[0, AL]
    )
    back[:, AR] += change(t, 620, 1480, q[-1, AR], MEETING[7:])
    if return_bias is not None:
        # Perturb only the second approach. The estimator receives no
        # commanded offset or configuration metadata.
        back[:, AR] += change(t, 620, 1480, np.zeros(7), np.asarray(return_bias))
    look = np.r_[-0.14, -0.88]
    back[:, 71:73] += change(t, 100, 1260, q[-1, 71:73], look) + change(
        t, 3500, 4250, look, q[0, 71:73]
    )
    t = t[:-1:2] - 400
    grab, _ = receive(m, t, R[2], balanced=True)
    _, opened, _ = controls(L[2] @ MIRROR)
    hold = u[-1, 22:]
    give = hold + change(t, 1890, 2190, hold, opened)
    second = np.c_[grab, give].repeat(round(0.002 / m.opt.timestep), axis=0)
    np.testing.assert_allclose(second[0], u[-1], atol=1.0e-12)
    return d, motion(np.vstack([q, back[1:]])), np.vstack([u, second])


def aim(m, p, encoders, offset, *, final=False, unwind=False):
    if encoders.shape != (NQ,) or offset.shape != (3,) or np.linalg.norm(offset) > 1.5:
        raise ValueError("Require a small receiver correction and robot encoders")
    d = mj.MjData(m)
    d.qpos[:NQ] = encoders
    mj.mj_fwdPosition(m, d)
    b = d.body(PALM)
    A = b.xmat.reshape(3, 3)
    J = np.zeros((6, m.nv))
    mj.mj_jac(m, d, J[:3], J[3:], b.xpos + A @ DISK * 0.001, b.id)
    # Damped small-displacement IK, using the right palm at the encoder stamp.
    # Keep the current wrist orientation while centering the grasping slot.
    J[3:] *= 0.115
    h = np.vstack([J[:, AR], 0.014 * np.eye(7)])
    delta = np.linalg.lstsq(h, np.r_[A @ offset * 0.001, np.zeros(10)], rcond=None)[0]
    if max(abs(delta)) > 0.012:
        raise ValueError("Wrist correction outside the local IK range")
    q = p[0].copy()
    t = np.arange(END + 1)
    a, b = (7680, 8360) if final else (6225, 6560)
    q[:, AR] += change(t, a, b, np.zeros(7), delta)
    if unwind:
        q[:, AR] += change(t, 7680, 8360, delta, np.zeros(7))
    return motion(q), delta
