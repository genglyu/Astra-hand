"""Short-horizon visual/encoder guidance for an ongoing T800 reach.

Re-estimate every exposure, resolve a small Cartesian correction at 125 Hz,
and consume only a millisecond of the rate- and acceleration-limited command.
"""

from collections import deque

import mujoco as mj
import numpy as np
from pick_reach import JOINTS
from scipy.spatial.transform import Rotation
from t800_dual import NATIVE, NQ, PALMS
from table_track import (
    DELAY,
    INTERVAL,
    LONG_CAP,
    LONG_LOOKAHEAD,
    LOOKAHEAD,
    MAX_EXTRAPOLATION,
    Track,
    region,
    wrap,
)

STEP = 8
V_LIMIT = np.array([1.98, 3.0, 3.0, 3.1, 3.1, 3.15, 0.965, 0.965])
RATE = np.array([0.72, 1.15, 1.35, 1.35, 1.35, 1.45, 0.57, 0.57])
ACC = np.array([12.0, 17.0, 21.0, 23.0, 22.0, 24.0, 8.0, 8.0])
RIDGE = np.array([0.4, 1.0, 1.0, 1.0, 1.0, 1.0, 0.21, 0.21])
ZERO = np.zeros(8)


class Guidance:
    def __init__(
        self,
        io,
        solver,
        plan,
        sight,
        *,
        predict=True,
        period=INTERVAL,
        delay=DELAY,
        long=False,
        loose=False,
    ):
        self.io = io
        self.m = m = solver.m
        self.d = mj.MjData(m)
        self.js = JOINTS[plan.side]
        self.sel = np.nonzero(np.isin(NATIVE, self.js))[0]
        np.testing.assert_array_equal(NATIVE[self.sel], self.js)
        self.lo, self.hi = m.jnt_range[self.js].T.copy()
        self.lo += 0.010
        self.hi -= 0.010
        if plan.side:
            self.lo[2] = max(self.lo[2], -0.218)
        else:
            self.hi[2] = min(self.hi[2], 0.218)
        self.elbow = m.geom("c_LINK_ELBOW_YAW_" + ("L" if plan.side else "R") + "_0").id
        self.torso = m.geom("c_LINK_WAIST_YAW_1").id
        self.wall_hits = 0
        self.witness = np.empty(6)
        self.palm = self.d.body(PALMS[plan.hand])
        self.d.qpos[:NQ] = io.feedback().q
        self.d.qpos[self.js] = plan.path(0.0)
        mj.mj_kinematics(m, self.d)
        self.local = self.palm.xmat.reshape(3, 3).T @ (
            sight.center() + [0.0, 0.0, 0.006] - self.palm.xpos
        )
        self.jp = np.empty((3, m.nv))
        self.jw = np.empty_like(self.jp)
        # The same offset must survive the final descent and the lift.
        arc = plan.path(np.linspace(0.0, 85.0, 64))
        self.shift_lo = np.minimum(self.lo - np.min(arc, axis=0), 0.0)
        self.shift_hi = np.maximum(self.hi - np.max(arc, axis=0), 0.0)
        self.track = Track(sight, predict=predict)
        self.gap = 160 if loose else STEP
        self.ahead = LONG_LOOKAHEAD if long else LOOKAHEAD
        self.cap = LONG_CAP if long else MAX_EXTRAPOLATION
        self.pause_ms = 0
        self.aborted = False
        self.waiting = deque()
        self.t0 = self.next = io.tick
        self.previous = io.current[self.js].copy()
        self.delay = delay
        self.period = period
        self.camera = True
        self.delta = np.zeros(3)
        self.goal = ZERO.copy()
        self.x = ZERO.copy()
        self.v = ZERO.copy()
        self.error = 0.0
        self.returning = False
        self.stale = False
        self.jac = np.zeros((6, 8))
        self.stop = None
        self.first_change = None
        self.max_shift = 0.0
        self.updates = 0
        self.peak_horizon = 0
        self.visual_state = 0

    def eyes(self, t):
        if t == self.next:
            where = self.track.extrapolate(t).pose
            self.waiting.append(self.io.observe(region(where)))
            self.next += self.period
        if self.waiting and t >= self.waiting[0][0] + self.delay:
            frame, px = self.waiting.popleft()
            self.visual_state = self.track.accept(frame, px, t)

    def fk(self, q):
        self.d.qpos[self.js] = q
        mj.mj_kinematics(self.m, self.d)
        A = self.palm.xmat.reshape(3, 3)
        return self.palm.xpos + A @ self.local, A.copy()

    def clearance(self, nominal, candidate, step):
        # A signed gap at the nearest point. Both bodies can move under
        # torso yaw. Account for this shared motion in the Jacobian.
        m, d = self.m, self.d
        mj.mj_fwdPosition(m, d)
        gap = mj.mj_geomDistance(m, d, self.elbow, self.torso, 0.045, self.witness)
        if gap >= 0.045 or abs(gap) < 1e-10:
            return None
        x, y = self.witness[:3], self.witness[3:]
        mj.mj_jac(m, d, self.jp, None, x, m.geom_bodyid[self.elbow])
        mj.mj_jac(m, d, self.jw, None, y, m.geom_bodyid[self.torso])
        normal = (x - y) / gap
        h = normal @ (self.jp - self.jw)[:, self.js]
        need = 0.0045 - gap + h @ (candidate - nominal)
        if h @ step >= need:
            return None
        self.wall_hits += 1
        return h, need

    def inverse(self, reference, actual):
        offset = self.delta
        if self.returning or np.linalg.norm(offset) < 1e-9:
            self.error = 0.0
            return ZERO.copy()
        p, R = self.fk(reference)
        p[:2] += offset[:2]
        c, s = np.cos(offset[2]), np.sin(offset[2])
        target = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ R
        at = actual.copy()
        # Regularize about the nominal solution, not the preceding error.
        for j in range(3):
            a, A = self.fk(at)
            residual = np.concatenate(
                [p - a, 0.15 * Rotation.from_matrix(target @ A.T).as_rotvec()]
            )
            mj.mj_comPos(self.m, self.d)
            mj.mj_jac(self.m, self.d, self.jp, self.jw, a, self.palm.id)
            J = self.jac
            J[:3] = self.jp[:, self.js]
            J[3:] = 0.15 * self.jw[:, self.js]
            b = residual + J @ (at - reference)
            B = J.T * RIDGE[:, None]
            step = B @ np.linalg.solve(J @ B + np.eye(6) * 0.000003, b)
            wall = self.clearance(reference, at, step)
            if wall is not None:
                h, need = wall
                J = np.vstack([J, h])
                b = np.r_[b, need]
                B = J.T * RIDGE[:, None]
                step = B @ np.linalg.solve(J @ B + np.eye(len(J)) * 0.000003, b)
            low = np.maximum(self.lo - reference, self.shift_lo)
            high = np.minimum(self.hi - reference, self.shift_hi)
            fixed = (step < low) | (step > high)
            if np.any(fixed):
                clipped = np.clip(step, low, high)
                A = J[:, ~fixed]
                T = RIDGE[~fixed, None] * A.T
                clipped[~fixed] = T @ np.linalg.solve(
                    A @ T + np.eye(len(J)) * 0.000003, b - J[:, fixed] @ clipped[fixed]
                )
                step = clipped
            at = reference + np.clip(step, low, high)
        a, A = self.fk(at)
        self.error = float(np.linalg.norm(p - a) + 0.16 * np.linalg.norm(target - A))
        return at - reference

    def refresh(self, t, nominal, actual):
        state = self.track.extrapolate(t, self.ahead, cap=self.cap)
        self.peak_horizon = max(self.peak_horizon, state.coast)
        if self.camera:
            offset = state.pose - self.track.origin
            offset[2] = wrap(offset[2])
            # Start a correction only after the measured centre departs
            # from the previous optical noise floor. Never infer motion
            # solely from extrapolating an isolated partial color patch.
            if np.linalg.norm(self.track.state[:2] - self.track.origin[:2]) < 0.00085:
                offset[:2] = 0.0
            if np.linalg.norm(offset[:2]) < 0.00023:
                offset[:2] = 0.0
            if abs(offset[2]) < 0.0028:
                offset[2] = 0.0
            # Never continue integrating a long motion after loss of sight.
            self.stale = not state.valid and (
                np.linalg.norm(state.velocity[:2]) > 0.012
                or abs(state.velocity[2]) > 0.12
            )
            if (
                state.valid
                and np.linalg.norm(offset[:2]) < 0.072
                and abs(offset[2]) < 0.21
            ):
                # In the sparse ablation the visual safety check still runs,
                # but the arm target is only replaced once every 160 ms.
                if (t - self.t0) % self.gap == 0:
                    self.delta = offset
            elif state.valid:
                self.stale = True
        self.goal = self.inverse(nominal, actual)
        self.max_shift = max(self.max_shift, float(np.linalg.norm(self.delta[:2])))
        if self.first_change is None and np.linalg.norm(self.delta[:2]) > 0.001:
            self.first_change = t
        self.updates += 1
        p, _ = self.fk(self.previous)
        a, _ = self.fk(actual)
        self.io.trace_servo(
            [
                t,
                self.track.last,
                state.age,
                state.coast,
                self.visual_state,
                *self.track.state,
                *self.track.v,
                *self.delta,
                self.error,
                *self.x,
                *(a - p),
            ]
        )

    def unsettled(self):
        mismatch = np.linalg.norm(self.jac @ (self.goal - self.x))
        return (
            self.stale
            or self.error > 0.0016
            or mismatch > 0.00115
            or np.linalg.norm(self.track.v[:2]) > 0.017
        )

    def lock(self):
        self.camera = False
        self.stop = self.io.tick

    def home(self):
        self.camera = False
        self.returning = True

    def update(self, q, dq, ddq):
        t = self.io.tick
        if self.camera:
            self.eyes(t)
        if (t - self.t0) % STEP == 0:
            self.refresh(t, q[self.js], self.io.feedback().q[self.js])
        self.previous = q[self.js]
        if not (np.any(self.x) or np.any(self.goal)):
            return q, dq, ddq
        # A damped joint correction sits inside the planned arm rate budget.
        # Fixed 1 ms integration. Nominal velocity always takes priority.
        vel = dq[self.sel]
        phase = np.clip((self.goal - self.x) * 39.0**2 - 78.0 * self.v, -ACC, ACC)
        proposed = np.clip(self.v + 0.001 * phase, -RATE, RATE)
        # Bound the braking distance before hitting a joint-position stop.
        brake = np.sqrt(
            1.65
            * ACC
            * np.maximum(
                0.0, np.stack([self.x - self.shift_lo, self.shift_hi - self.x])
            )
        )
        desired = np.clip(
            proposed,
            np.maximum(-V_LIMIT - vel, -brake[0]),
            np.minimum(V_LIMIT - vel, brake[1]),
        )
        inc = np.clip(desired - self.v, -ACC * 0.001, ACC * 0.001)
        self.v += inc
        self.x += 0.001 * self.v
        out = q.copy()
        out[self.js] += self.x
        v, a = dq.copy(), ddq.copy()
        v[self.sel] += self.v
        a[self.sel] += inc * 1.0e3
        return out, v, a

    def info(self):
        return {
            "samples": self.track.accepted,
            "target_period_ms": self.gap,
            "ahead_ms": self.ahead if self.track.predict else 0,
            "translated": self.track.partial,
            "skipped": self.track.rejected,
            "ticks": self.updates,
            "max_horizon_ms": self.peak_horizon,
            "max_shift_mm": self.max_shift * 1e3,
            "first_change": self.first_change,
            "lock_at": self.stop,
            "blocked": bool(self.stale),
            "clearance_constraints": self.wall_hits,
            "pause_ms": self.pause_ms,
            "abort_descent": self.aborted,
        }
