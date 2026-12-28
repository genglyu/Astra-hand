"""S1 geometric planning for both arms, with a separate kinematic scratch state.

The IK sees calibrated geometry and a tabletop sighting. It has no active
simulation state, object parameters, rollouts, contact readings or rewards.
Only a pose feasible on the downward AND upward path is eligible.
"""

from collections import Counter
from dataclasses import dataclass

import mujoco as mj
import numpy as np
from dual_trial import SIGNS
from pick_shape import load, yaw
from pick_world import ARMS, MOTORS, NQ, X_BOUNDS, Y_BOUND, parked
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from t800_dual import PALMS

UP = np.array([0.0, 0.0, 1.0])
JOINTS = [np.r_[12, j] for j in ARMS]
SIGMA = np.r_[-1, SIGNS]
SEED = np.array([0.0, 0.24, -0.24, 0.0, -1.40, 1.34, 0.02, -0.13])
LEVELS = np.array([0, 12.5, 25, 45, 65, 85.0])
# Reference-tracking limits kept within both original wrist velocity bounds.
RATE = np.array([1.8, 2.45, 2.5, 2.65, 2.8, 2.75, 0.89, 0.89])
# Learned from the training domains only. These are not outcomes on the test set.
PREF = {
    0: 0,
    -15: 0.024,
    15: 0.027,
    30: 0.069,
    -30: 0.31,
    -45: 0.33,
    -60: 0.26,
    45: 0.41,
}


def prepose(g):
    return g.pre + g.sag


def wrap(x):
    return (x + 180) % 360 - 180


def smooth(t):
    a = np.clip(t, 0.0, 1.0)
    return a**3 * (10.0 + a * (6 * a - 15.0))


def duration(start, end, floor=700):
    return max(floor, int(np.ceil(1875 * np.max(abs(end - start) / RATE))))


def interpolate(start, end, n):
    return start + (end - start) * smooth(np.arange(n + 1)[:, None] / n)


@dataclass
class Plan:
    side: int
    shape: object
    angle: float
    sign: int
    offset: float
    transit: np.ndarray
    path: CubicSpline
    error: float
    tilt: float

    @property
    def hand(self):
        return "left" if self.side else "right"


class Solver:
    def __init__(self, m):
        self.m = m
        self.d = mj.MjData(m)
        self.palm = self.d.body(PALMS["right"])
        self.joints = JOINTS[0]
        self.lo, self.hi = m.jnt_range[self.joints].T.copy()
        self.lo += 0.025
        self.hi -= 0.025
        # Reserve shoulder/torso clearance for online optical corrections.
        self.hi[2] = min(0.20, self.hi[2])
        self.jp = np.empty((3, m.nv))
        self.jw = np.empty((3, m.nv))
        self.grips = load()
        self.rejected = Counter()
        self.solved = 0
        self.obj = m.geom("barrel").id
        self.table = m.geom("table").id
        self.rest = parked()
        assert np.allclose(
            m.jnt_range[JOINTS[1]],
            np.sort(m.jnt_range[JOINTS[0]] * SIGMA[:, None], axis=1),
        )

    def pose(self, q):
        self.d.qpos[self.joints] = q
        mj.mj_kinematics(self.m, self.d)
        return self.palm.xpos, self.palm.xmat.reshape(3, 3)

    def fit(self, target, R, seed, weight=1.0, reference=None, steps=42):
        m, d = self.m, self.d
        js = self.joints
        W = np.array([2.5, 1, 1, 1, 1, 1, 3.0, 2.0]) * weight
        if reference is None:
            reference = seed

        def err(x, jac=False):
            p, A = self.pose(x)
            v = Rotation.from_matrix(A @ R.T).as_rotvec()
            if jac:
                mj.mj_comPos(m, d)
                mj.mj_jacBody(m, d, self.jp, self.jw, self.palm.id)
                a, b, c = v
                M = np.array([[0, c, -b], [-c, 0, a], [b, -a, 0]])
                return np.vstack(
                    [
                        self.jp[:, js] * 1e3,
                        125 * (np.eye(3) + 0.5 * M + (M @ M) / 12) @ self.jw[:, js],
                        np.diag(W),
                    ]
                )
            return np.concatenate([(p - target) * 1e3, 125 * v, W * (x - reference)])

        opt = least_squares(
            err,
            np.clip(seed, self.lo + 0.005, self.hi - 0.005),
            jac=lambda x: err(x, True),
            bounds=(self.lo, self.hi),
            max_nfev=steps,
            ftol=2e-6,
        )
        self.solved += 1
        return opt.x, np.linalg.norm(opt.fun[:6])

    def candidates(self, sight, exclude=(), which=None, offset=0):
        items = []
        for side in range(2):
            if which is not None and which != side:
                continue
            reflect = 1 - 2 * side
            p = sight.center() * [1, reflect, 1]
            bearing = np.rad2deg(np.arctan2(p[1] + 0.23, p[0]))
            origin = reflect * (np.rad2deg(sight.heading) - 90.0)
            for key, g in self.grips.items():
                if (side, key) in exclude:
                    continue
                A = wrap(origin - key)
                for sign, theta in [(1, A), (-1, wrap(A + 180))]:
                    diff = abs(wrap(theta - bearing))
                    priority = (
                        diff / 85
                        + PREF[key]
                        + max(p[1], 0.0) * 0.96
                        + 0.004 * abs(theta)
                    )
                    if diff > 110:
                        priority += 2.3
                    items.append((priority, side, theta, key, sign, p, g))
        return sorted(items, key=lambda x: x[0])

    def clear(self, q):
        # The scratch data are never synchronized to the real episode.
        d = self.d
        d.qpos[:NQ] = q
        mj.mj_kinematics(self.m, d)
        mj.mj_comPos(self.m, d)
        mj.mj_fwdPosition(self.m, d)
        return all(self.obj in c.geom or c.dist >= -1.0e-5 for c in d.contact)

    def approach(self, side, g, top, at, start=None):
        if start is None:
            start = self.rest
        js = JOINTS[side]
        hand = MOTORS[side]
        rest = start[js]
        target = top.copy()
        if side:
            target *= SIGMA
        a = start.copy()
        a[hand] = prepose(g)
        total = duration(rest, target)
        trial = interpolate(rest, target, total)

        def allowed(points):
            for t in range(0, len(points), 25):
                a[js] = points[t]
                a[hand] = start[hand] + smooth(t / 600) * (prepose(g) - start[hand])
                if not self.clear(a):
                    return False
            return True

        if allowed(trial):
            return trial
        # Retract the shoulder before swinging across the body.
        transit = target.copy()
        transit[1] -= 0.42
        transit[3] = 0.6 * transit[3] + 0.4 * rest[3]
        midway = interpolate(rest, transit, duration(rest, transit))
        lower = interpolate(transit, target, duration(transit, target, 520))
        via = np.vstack([midway[:-1], lower])
        if allowed(via):
            return via
        return None

    def cartesian(self, target, R, q):
        # Damped differential IK resolves redundant motion continuously.
        # A bounded nonlinear solve is only needed near a joint limit.
        positions = []
        for height in LEVELS:
            p = target + UP * (height * 0.001)
            for _ in range(7):
                at, A = self.pose(q)
                error = np.r_[p - at, 0.16 * Rotation.from_matrix(R @ A.T).as_rotvec()]
                if np.linalg.norm(error) < 2.0e-6:
                    break
                mj.mj_comPos(self.m, self.d)
                mj.mj_jacBody(self.m, self.d, self.jp, self.jw, self.palm.id)
                J = np.vstack([self.jp[:, self.joints], 0.16 * self.jw[:, self.joints]])
                weights = np.array([0.7, 1, 1, 1, 1, 1, 0.32, 0.32])
                B = weights[:, None] * J.T
                q = np.clip(
                    q + B @ np.linalg.solve(J @ B + np.eye(6) * 1.0e-7, error),
                    self.lo,
                    self.hi,
                )
            if np.linalg.norm(error) > 0.00003:
                q, n = self.fit(p, R, q, weight=0.36, steps=21)
                if n > 0.085:
                    return None
            positions.append(q.copy())
        path = CubicSpline(LEVELS, positions)
        errs = []
        for h, q in zip(
            LEVELS[1:] - np.diff(LEVELS) / 2, path(LEVELS[1:] - np.diff(LEVELS) / 2)
        ):
            v, A = self.pose(q)
            err = np.linalg.norm(v - target - UP * (h * 0.001)) + 0.18 * np.linalg.norm(
                R - A
            )
            errs.append(1e3 * err)
        if max(errs) > 0.38:
            return None
        return path, max(errs)

    def plan(self, sight, exclude=(), which=None, offset=None, limit=None):
        self.rejected.clear()
        self.solved = 0
        if not X_BOUNDS[0] < sight.x < X_BOUNDS[1] or abs(sight.y) >= Y_BOUND:
            self.rejected["outside_table"] += 1
            return None
        poses = self.candidates(sight, exclude, which, offset)
        variants = [(0.0 if offset is None else offset, pose) for pose in poses]
        if offset is None:
            variants.extend([(None, pose) for pose in poses])
        for k, (distance, (_, side, theta, key, sign, p, g)) in enumerate(variants):
            if limit is not None and k >= limit:
                break
            # Work in the equivalent right-hand frame and then reflect all joints.
            B = yaw(theta)
            axis = B @ yaw(key)[:, 1]
            target = p + B @ (-g.xyz * np.array([1.0, 1.0, -1.0]) * 0.001)
            if distance is None:
                distance = float(
                    np.clip(-1.0e3 * axis @ (target - [0.0, -0.22, 1.4]), -38.0, 38.0)
                )
                if abs(distance) < 4:
                    continue
            target += axis * distance * 0.001
            R = B @ g.pose()[1]
            seed = SEED.copy()
            seed[0] = np.deg2rad(theta) * 0.47
            seed[3] = np.deg2rad(theta) * 0.37
            q, error = self.fit(target, R, seed, weight=0.55)
            if error > 0.3:
                self.rejected["pose"] += 1
                continue
            solved = self.cartesian(target, R, q)
            if solved is None:
                self.rejected["lift"] += 1
                continue
            curve, noise = solved
            sample = self.rest.copy()
            sample[MOTORS[side]] = prepose(g)

            def ok(v, sample=sample, side=side):
                sample[JOINTS[side]] = v * (SIGMA if side else 1)
                return self.clear(sample)

            if not all(ok(v) for v in curve(LEVELS)):
                self.rejected["clearance"] += 1
                continue
            transit = self.approach(side, g, curve(85.0), theta)
            if transit is None:
                self.rejected["transit"] += 1
                continue
            goal = CubicSpline(LEVELS, curve(LEVELS) * (SIGMA if side else 1))
            return Plan(
                side,
                g,
                (1 - 2 * side) * theta,
                sign,
                distance,
                transit,
                goal,
                error,
                noise,
            )
        return None
