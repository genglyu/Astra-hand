"""From the right face pinch to the left rim pinch. Kinematics only, lengths in mm."""

from functools import lru_cache

import mujoco as mj
import numpy as np
from dual_trial import MIRROR
from pass_plan import MEETING, receive
from rim_coin_model import ROT, P, W
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from skill_drive import Block, Frame, Reply
from skill_plan import blend, mix, path
from t800_dual import AL, AR, FROM_SINGLE, HEAD, LEFT_PALM, LH, NATIVE, NQ, PALM, RH
from t800_model import build
from t800_trial import HAND
from wrist_profile import DISK, disk

# Right pinch contact patches are calibrated relative to the top of the desk.
RIGHT_CENTER = ROT.T @ (np.r_[0.0, 0.0, 1.05] - P)
LEFT_CENTER = MIRROR @ DISK
ARM = np.r_[AL, AR]
SHARED = np.r_[NATIVE, RH]
SINGLE = np.r_[FROM_SINGLE, HAND]


@lru_cache
def kinematic():
    return build("empty", False, dual=True, wrists=True)


def single(q):
    out = np.zeros(58)
    out[SINGLE] = q[SHARED]
    return out


def right_reply(reply):
    return Reply(
        reply.tick,
        tuple(Frame(f.t, single(f.q), f.rgb) for f in reply.frames),
        single(reply.q),
    )


def pose(data, side):
    b = data.body(LEFT_PALM if side == "left" else PALM)
    rot = b.xmat.reshape(3, 3).copy()
    center = b.xpos * 1e3 + rot @ (LEFT_CENTER if side == "left" else RIGHT_CENTER)
    return center, rot


@lru_cache
def meeting():
    """Solve a two-arm rendezvous for the fixed palm grasps, without a prop.

    Align the left thumb-index diameter to the unobstructed transverse axis
    of the disk. Prefer an upright disk normal and a near-central meeting.
    """
    model = kinematic()
    data = mj.MjData(model)
    base = np.r_[MEETING[:7], 0.514, -0.762, -0.13, -1.65, -1.63, 0.31, -0.46]
    relative = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
    lo, hi = model.jnt_range[ARM].T

    def error(q):
        data.qpos[ARM] = q
        mj.mj_kinematics(model, data)
        a, left = pose(data, "left")
        b, right = pose(data, "right")
        coin = right @ ROT.T
        mismatch = left @ MIRROR @ disk() @ relative.T @ coin.T
        return np.r_[
            a - b,
            95 * Rotation.from_matrix(mismatch).as_rotvec(),
            0.012 * (b - [422, -20, 1280]),
            1.3 * Rotation.from_matrix(coin @ W.T).as_rotvec(),
            0.16 * (q - base),
        ]

    result = least_squares(error, base, bounds=(lo + 0.054, hi - 0.054), max_nfev=150)
    assert np.linalg.norm(error(result.x)[:6]) < 0.01
    return result.x, pose(data, "left"), pose(data, "right")


def reach(side, goal, target, base):
    model = kinematic()
    data = mj.MjData(model)
    joint = AL if side == "left" else AR
    lo, hi = model.jnt_range[joint].T

    def error(q):
        data.qpos[joint] = q
        mj.mj_kinematics(model, data)
        p, axis = pose(data, side)
        return np.r_[
            p - goal,
            110 * Rotation.from_matrix(axis @ target.T).as_rotvec(),
            0.4 * (q - base),
        ]

    result = least_squares(error, base, bounds=(lo + 0.022, hi - 0.022), max_nfev=100)
    assert np.linalg.norm(result.fun[:6]) < 0.01
    return result.x


@lru_cache
def staging():
    joint, (a, left), (b, right) = meeting()
    waiting = reach("left", a + [0, 80, 65], left, joint[:7])
    away = reach("right", b - right @ ROT[0] * 85, right, joint[7:])
    clear = reach("right", b - right @ ROT[0] * 80 + [35, -60, -75], right, joint[7:])
    return waiting, away, clear


class Receiver:
    def __init__(self, robot):
        self.joint, (self.a, self.left), (self.b, self.right) = meeting()
        waiting, self.away, self.clear = staging()
        self.grab, open_q = receive(
            kinematic(), np.arange(0, 2300, 2), self.left[2] @ MIRROR, balanced=True
        )
        self.robot = np.zeros(NQ)
        self.robot[SHARED] = robot[SINGLE]
        self.robot[AL] = waiting
        self.robot[LH] = open_q
        self.last = self.robot.copy()

    def pickup(self, block):
        arm, hand = block.path
        reference = np.zeros((*arm.shape[:-1], NQ))
        reference[:, :, SHARED] = arm[:, :, SINGLE]
        reference[0, :, AL] = self.robot[AL, None]
        reference[0, :, LH] = self.robot[LH, None]
        self.last = reference[0, -1]
        paired = np.c_[hand, np.tile(self.grab[0], (len(hand), 1))]
        self.hands = paired[-1]
        return Block(
            block.stage,
            (reference, paired),
            block.photos,
            block.finger_target,
        )

    def move(
        self,
        stage,
        duration,
        hold,
        *,
        al=None,
        ar=None,
        head=None,
        right=None,
        left=None,
        look=False,
    ):
        total = duration + hold
        t = np.arange(0, total + 1, 20)
        q = np.tile(self.last, (len(t), 1))
        for joint, goal in ((AL, al), (AR, ar), (HEAD, head)):
            if goal is not None:
                q[:, joint] = blend(self.last[joint], goal, mix(t, 0, duration))
        self.last = q[-1]
        u = np.tile(self.hands, (total // 2, 1))
        for segment, cmd in ((slice(0, 22), right), (slice(22, 44), left)):
            if cmd is not None:
                u[:, segment] = (
                    blend(
                        self.hands[segment],
                        cmd,
                        mix(np.arange(0, total, 2), 0, duration),
                    )
                    if cmd.ndim == 1
                    else cmd
                )
        self.hands = u[-1]
        return Block(stage, (path(t, q), u), (100, 40) if look else ())


def receive_path(grab):
    # Leave both hands closed at t = 1880 ms of the established receiver
    # controller. The empty-hand test shows why the extra 160 ms matters.
    return np.vstack([grab[620:940], np.tile(grab[939], (80, 1))])


def empty(step_us=125):
    """Independent empty-hand calibration. Neither the disk nor the desk exists."""
    from copy import copy

    from dual_pass import aperture
    from dual_trial import simulate
    from skill_plan import pinch

    rec = Receiver(np.zeros(58))
    m = copy(kinematic())
    m.opt.timestep = step_us * 1e-6
    m.opt.iterations = 50
    m.opt.impratio = 14
    m.opt.integrator = mj.mjtIntegrator.mjINT_IMPLICIT
    n = round(0.001 / m.opt.timestep)
    opened = pinch(2.1, 2.5)
    rec.last[AR] = rec.clear
    rec.last[RH] = opened.q
    rec.hands = np.r_[opened.cmd, rec.grab[0]]
    d = mj.MjData(m)
    d.qpos[:] = rec.last
    mj.mj_forward(m, d)
    assert not d.ncon
    blocks = [
        rec.move("settle", 400, 100),
        rec.move("align_left", 1040, 200, al=rec.joint[:7]),
        rec.move("rim", 500, 300, left=receive_path(rec.grab)),
    ]
    arm = np.concatenate(
        [b.path[0][:, :-1] for b in blocks] + [blocks[-1].path[0][:, -1:]], axis=1
    )
    u = np.concatenate([b.path[1] for b in blocks]).repeat(2 * n, axis=0)
    result = simulate(m, d, arm, u, objects=[])
    assert not result["clip_count"] and not result["other_contacts"]
    return {
        "step_us": step_us,
        "gap_mm": {
            str(t): aperture(m, result["qpos"][(1740 + t) * n], "left")
            for t in (540, 600, 640, 700, 760, 798)
        },
    }
