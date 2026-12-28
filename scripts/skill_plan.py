"""A single pull and regrasp family in the desk frame, coordinates in mm."""

from dataclasses import dataclass
from functools import lru_cache

import mujoco as mj
import numpy as np
from chop_pickup_plan import Solver
from magic_model import Hand, euler
from rim_coin_model import GRIP, PATCH, ROT, P, W
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq, least_squares
from skill_world import world
from t800_model import build
from t800_plan import defaults, smooth
from t800_trial import AR, HAND

PULL = euler("z", -26.0) @ euler("y", 95.0)
FINGER = np.array(
    [
        0.31,
        -0.06,
        0.18,
        0.04,
        0.16,
        0.53,
        -0.025,
        0.42,
        0.23,
        0.19,
        0.03,
        0.19,
        0.13,
        0.21,
        0.07,
        0.29,
        0.18,
        0.06,
        0.25,
        0.09,
        0.35,
        0.22,
    ]
)
HEAD = [0.28, -0.5]
HOME = np.array([-76.0, 0.0, 64.0])
PAD_PAIR = (40, 58)


@dataclass
class Pose:
    q: np.ndarray
    cmd: np.ndarray
    load: np.ndarray
    tip: np.ndarray


@lru_cache
def pull():
    h = Hand()
    m, d = h.m, h.d
    m.opt.gravity[:] = -9.81 * PULL[2]
    h.pose(FINGER)
    p = h.pts(58) @ PULL.T
    tip = p[p[:, 2].argmin()]
    assert all(
        (h.pts(g) @ PULL.T)[:, 2].min() > tip[2] + 0.15 for g in h.keys if g != 58
    )
    J = np.zeros((3, m.nv))
    mj.mj_jac(m, d, J, None, PULL.T @ tip * 0.001, m.geom_bodyid[58])
    kp = m.actuator_gainprm[:, 0]
    return Pose(FINGER, FINGER + d.qfrc_bias / kp, PULL @ J / kp, tip)


@lru_cache
def pinch(thickness, gap):
    # Move both material points symmetrically from the beveled-coin reference.
    h = Hand()
    m, d = h.m, h.d
    m.opt.gravity[:] = -9.81 * ROT[2]
    h.pose(GRIP)
    ids = m.geom_bodyid[list(PAD_PAIR)]
    xy = np.mean(PATCH[:, :2], axis=0)
    target = np.array([np.r_[xy, 1.05 + s * (thickness * 0.5 + gap)] for s in (1, -1)])
    if thickness > 1:
        target[:, :2] = PATCH[:, :2]
    points = (PATCH - P) @ ROT
    local = np.einsum(
        "kji,kj->ki", d.xmat[ids].reshape(2, 3, 3), points - d.xpos[ids] * 1e3
    )
    scale = np.array([0.33, 0.15, 0.36, 0.14, 0.41, 0.23, 0.11, 0.34, 0.28])

    def err(x):
        d.qpos[:9] = x
        mj.mj_kinematics(m, d)
        pts = d.xpos[ids] * 1e3 + np.einsum(
            "ijk,ik->ij", d.xmat[ids].reshape(2, 3, 3), local
        )
        return np.r_[(pts @ ROT.T + P - target).ravel(), 0.35 * (x - GRIP[:9]) / scale]

    sol = least_squares(err, GRIP[:9], x_scale=scale)
    q = GRIP.copy()
    q[:9] = sol.x
    h.pose(q)
    load = np.zeros((2, m.nv))
    J = np.zeros((3, m.nv))
    kp = m.actuator_gainprm[:, 0]
    for i, b in enumerate(ids):
        pt = (target[i] - P) @ ROT * 0.001
        mj.mj_jac(m, d, J, None, pt, b)
        load[i] = ROT[2] @ J / kp
    return Pose(q, q + d.qfrc_bias / kp, load, np.r_[xy, 1.05] - P)


def mix(t, a, b):
    return smooth((t - a) / (b - a))[:, None]


def blend(a, b, x):
    return a + x * (np.asarray(b) - a)


def path(clock, knots):
    spline = CubicSpline(clock * 0.001, knots, bc_type="clamped")
    t = np.arange(clock[-1] + 1) * 0.001
    return np.stack([spline(t, j) for j in range(3)])


@lru_cache
def robot_model():
    return build("empty", False, dual=False)


class Unreachable(Exception):
    """No arm solution within the geometric tolerance."""


class Plan:
    def __init__(self):
        m = robot_model()
        self.ik = Solver(m)
        self.ik.hi[1] = 0.31
        self.height = 0.0
        self.robot = defaults(m, 1)[0]
        self.robot[56:58] = HEAD
        self.robot[HAND] = pull().q
        self.robot[AR] = self.arm(HOME, pull().tip, PULL)
        self.last = self.robot[AR]

    def arm(self, xyz, tip, rot, ref=None):
        pos = world(np.array(xyz) - tip)
        if ref is None:
            ref, _ = self.ik.solve(pos, W @ rot)
        q, err = self.ik.solve(pos, W @ rot, ref=ref, reg=0.015)
        if err > 0.01:
            raise Unreachable(f"unreachable grip {xyz}, residual {err:.4f}")
        return q

    def trace(self, p, tip, rot, ref):
        joints = []
        for i, xyz in enumerate(p):
            if i == 0 or not np.array_equal(xyz, p[i - 1]):
                ref = self.arm(xyz, tip, rot, ref)
            joints.append(ref)
        knots = np.broadcast_to(self.robot, (len(joints), 58)).copy()
        knots[:, AR] = joints
        self.last = ref
        return knots

    def idle(self):
        n = 140
        knots = np.tile(self.robot, (2, 1))
        return path(np.array([0, n]), knots), np.tile(pull().cmd, (n // 2, 1))

    def reach(self, xy, thickness):
        pad = pull()
        self.point = np.r_[xy, thickness + self.height]
        t = np.arange(0, 1621, 20)
        hover = self.point + [0, 0, 32.0]
        traj = blend(HOME, hover, mix(t, 0, 900))
        traj -= mix(t, 940, 1280) * [0, 0, 32.0]
        arm = path(t, self.trace(traj, pad.tip, PULL, self.last))
        t2 = np.arange(0, 1620, 2)
        self.push = 0.32 if thickness < 1 else 0.84
        self.press = pad.cmd - self.push * pad.load[2]
        hand = blend(pad.cmd, self.press, mix(t2, 1300, 1480))
        return arm, hand

    def stroke(self, goal):
        pad = pull()
        delta = np.r_[goal, self.point[2]] - self.point
        distance = np.linalg.norm(delta)
        # Bound peak Cartesian speed by 165 mm/s even on the longest pulls.
        duration = max(840, int(np.ceil(1.875 * distance / (0.165 * 20))) * 20)
        t = np.arange(0, duration + 1, 20)
        self.end = self.point + delta
        trajectory = self.point + mix(t, 0, duration) * delta
        arm = path(t, self.trace(trajectory, pad.tip, PULL, self.last))
        t2 = np.arange(0, duration, 2)
        shear = 0.31 * self.push * (mix(t2, 0, 150) - mix(t2, duration - 150, duration))
        hand = self.press + shear * (delta / distance @ pad.load)
        return arm, hand

    def probe_cut(self, duration):
        # The freshest frame is exposed when nominal travel reaches 4.2 mm.
        distance = np.linalg.norm(self.end - self.point)
        t = brentq(lambda t: distance * smooth(t) - 4.2, 0.0, 1.0)
        cut = 40 + 2 * int(np.ceil(t * duration / 2))
        return min(duration - 460, cut)

    def brake(self, arm, hand, start):
        """Brake on the existing path, then release with the usual withdrawal."""
        duration = 100
        t = np.arange(duration + 1) / duration
        # Time warp with zero acceleration at both ends. At rest it has
        # traversed another 50 ms of the original motion in 100 ms.
        stamp = start + duration * (t - 2.5 * t**4 + 3 * t**5 - t**6)
        i = stamp.astype(int)
        w = (stamp - i)[:, None]
        slowed = arm[:, i] * (1 - w) + arm[:, i + 1] * w
        speed = (1 - smooth(t))[:, None]
        accel = (-30 * t**2 * (1 - t) ** 2 * (1000 / duration))[:, None]
        slowed[2] = slowed[2] * speed**2 + slowed[1] * accel
        slowed[1] *= speed
        self.last = slowed[0, -1, AR].copy()
        self.end = blend(self.point, self.end, smooth(stamp[-1] / (2 * len(hand))))
        relax = blend(
            hand[start // 2], self.press, mix(np.arange(0, duration, 2), 0, duration)
        )
        return slowed, relax

    def displace(self, arm, start, correction):
        """Refit just the endpoint, then blend the new joint target with C2 continuity."""
        previous = arm[0, -1, AR]
        revised_end = self.end + np.r_[correction, 0.0]
        change = self.arm(revised_end, pull().tip, PULL, previous) - previous
        duration = arm.shape[1] - 1 - start
        t = (np.arange(duration + 1) / duration)[:, None]
        a = 1000 / duration
        s = [
            smooth(t),
            30 * t**2 * (1 - t) ** 2 * a,
            60 * t * (1 - t) * (1 - 2 * t) * a**2,
        ]
        revised = arm.copy()
        for k in range(3):
            revised[k, start:][:, AR] += s[k] * change
        self.last = revised[0, -1, AR]
        self.end[:2] += correction
        return revised

    def withdraw(self, *, early=False):
        pad = pull()
        # An early stop may still be at the far side of the reachable patch.
        end = 1480 if early else 1060
        t = np.arange(0, end + 1, 20)
        traj = self.end + mix(t, 220, 760) * [0, 0, 45.0]
        traj = blend(traj, HOME, mix(t, 400, end))
        knots = self.trace(traj, pad.tip, PULL, self.last)
        t2 = np.arange(0, end, 2)
        hand = blend(self.press, pad.cmd, mix(t2, 40, 210))
        return path(t, knots), hand

    def flip(self, thickness):
        pad = pinch(thickness, 2.5)
        t = np.arange(0, 721, 20)
        other = self.arm([-78, 0, 0], pad.tip, ROT)
        knots = np.tile(self.robot, (len(t), 1))
        knots[:, AR] = blend(self.last, other, mix(t, 0, 720))
        self.last = other
        t2 = np.arange(0, 720, 2)
        hand = blend(pull().cmd, pad.cmd, mix(t2, 0, 720))
        return path(t, knots), hand

    def close(self, xy, thickness):
        self.opened = pinch(thickness, 2.5)
        grip = pinch(thickness, 0)
        f = 0.40 if thickness < 1 else 0.68
        pre = 0.006 if thickness < 1 else 0.04
        self.hold = grip.cmd + np.r_[-f + pre, f + pre] @ grip.load
        t = np.arange(0, 1461, 20)
        self.where = np.r_[xy, thickness * 0.5 + self.height]
        traj = blend([-78, 0, 0], self.where, mix(t, 40, 620))
        arm = path(t, self.trace(traj, self.opened.tip, ROT, self.last))
        t2 = np.arange(0, 1460, 2)
        hand = blend(self.opened.cmd, self.hold, mix(t2, 680, 1000))
        return arm, hand

    def carry(self, shift, duration, settle):
        t = np.arange(0, duration + settle + 1, 20)
        trajectory = self.where + mix(t, 0, duration) * shift
        self.where = trajectory[-1]
        arm = path(t, self.trace(trajectory, self.opened.tip, ROT, self.last))
        return arm, np.tile(self.hold, ((duration + settle) // 2, 1))

    def contact_xy(self, q_robot):
        # Encoder FK only. This point may be slipping on the object.
        d = self.ik.p.d
        d.qpos[:58] = q_robot
        mj.mj_kinematics(self.ik.m, d)
        body = d.body("right_index_DP")
        pt = body.xpos + body.xmat.reshape(3, 3) @ index_local()
        d.qpos[:] = 0.0
        return ((pt - world([0, 0, 0])) @ W)[:2] * 1000


@lru_cache
def index_local():
    h = geometry()
    h.pose(FINGER)
    b = h.m.geom_bodyid[58]
    return h.d.xmat[b].reshape(3, 3).T @ (PULL.T @ pull().tip * 0.001 - h.d.xpos[b])


@lru_cache
def geometry():
    return Hand()


def gap(q):
    h = geometry()
    h.pose(q[HAND])
    return float(np.min(h.pts(40) @ ROT[2]) - np.max(h.pts(58) @ ROT[2]))
