"""Close a loose right-hand rim pinch while following the fall.

The only observation is an array of 73 encoder angles. A nominal Wave with
no object predicts free finger motion over a 2 ms delay and a 2 ms action.
No contact force, future arm motion or measured coin state enters the loop.
"""

import mujoco as mj
import numpy as np
from handoff_control import read, robot, sense
from magic_drop_plan import EDGE, GRIP, change
from magic_model import Hand
from scipy.optimize import lsq_linear
from t800_dual import AR, PALMS, RH
from wrist_profile import DIAMETER

LAST = 52  # ms at which the last corrected reference is applied


class RimCatch:
    def __init__(self, enc):
        self.initial = enc.copy()
        self.q = enc[RH].copy()
        self.velocity = np.zeros(22)
        self.dv = np.zeros(22)
        self.force = 0.0
        self.log = []
        self.m = m = Hand().m
        assert m.nq == m.nv == m.nu == 22
        m.opt.timestep = 0.0005
        m.opt.integrator = mj.mjtIntegrator.mjINT_IMPLICIT
        m.opt.impratio = 14
        m.opt.gravity[:] = -9.81 * read(enc).body(PALMS["right"]).xmat.reshape(3, 3)[2]
        self.d = d = mj.MjData(m)
        d.qpos[:] = self.q
        mj.mj_forward(m, d)
        pts, jac = [], []
        for i, name in enumerate(("thumb", "index")):
            b = d.body("right_" + name + "_DP")
            pts.append(b.xpos + b.xmat.reshape(3, 3) @ EDGE[i] * 0.001)
            J = np.zeros((3, m.nv))
            mj.mj_jac(m, d, J, None, pts[i], b.id)
            jac.append(J)
        vec = pts[1] - pts[0]
        self.gap = float(np.linalg.norm(vec) * 1000 - DIAMETER)
        self.active = self.gap > 0.016
        # The negative derivative of fingertip separation, in metres/radian.
        self.g = (jac[0] - jac[1]).T @ (vec / np.linalg.norm(vec))
        self.direction = self.g / m.actuator_gainprm[:, 0]
        load = (jac[0] + jac[1]).T @ (m.opt.gravity * 0.00375)
        self.reference = (
            GRIP + (d.qfrc_bias + self.g * 0.38 - load) / m.actuator_gainprm[:, 0]
        )

    def follow(self, ms):
        """Follow gravity at the pinch center, allowing a small change of tilt."""
        if not self.active:
            return np.zeros((len(ms), 7))
        m = robot()
        d = read(self.initial)
        mj.mj_forward(m, d)
        x = sense(self.initial)["finger_center"] * 0.001
        J = np.zeros((6, m.nv))
        mj.mj_jac(m, d, J[:3], J[3:], x, d.body(PALMS["right"]).id)
        interval = int(np.clip(np.ceil(28.0 + 30 * self.gap), 30, 46))
        duration = interval * 0.001
        # Roll and pitch are each limited to 1 rad/s in the T800 URDF.
        # Reserve margin for tracking error and model mismatch.
        bound = np.r_[np.full(5, 70.0), np.full(2, 0.85 / duration)]
        w = np.r_[np.full(3, 1200.0), np.ones(3)]
        fit = lsq_linear(
            np.vstack([J[:, AR] * w[:, None], 0.05 * np.eye(7)]),
            np.r_[w * np.r_[0, 0, -9.81, 0, 0, 0], np.zeros(7)],
            bounds=(-bound, bound),
            method="bvls",
        )
        if not fit.success:
            raise RuntimeError("Wrist motion solve failed")
        accel = fit.x
        # Brake at half acceleration and smoothly return. A small lead
        # compensates for interpolation of the initial arm acceleration.
        t = ms * 0.001
        s = (
            0.5 * t * t
            - 0.75 * np.maximum(t - duration, 0) ** 2
            + 0.25 * np.maximum(t - 3 * duration, 0) ** 2
        )
        s[ms >= 3 * interval] = 1.5 * duration**2
        end = 1.5 * duration**2 * accel
        return 1.015 * (
            np.outer(s, accel) + change(ms, 3 * interval + 8, 330, end, 0 * end)
        )

    def offset(self, force):
        # Virtual normal force is an input to J.T / Kp, never applied to the coin.
        result = self.direction * force
        result[4] = max(result[4], -0.070)
        result[7] = min(result[7], 0.36)
        result[8] = max(result[8], -0.018)
        return result

    def forecast(self, q, v, force):
        d = self.d
        d.qpos[:] = q
        d.qvel[:] = v
        d.qacc_warmstart[:] = 0
        d.ctrl[:] = self.reference + self.offset(force)
        mj.mj_step(self.m, d, nstep=4)
        return d.qpos.copy(), d.qvel.copy()

    def command(self, t, enc):
        """Add to the next 2 ms of finger references. t is the application time.

        Sample zero is available before release. For t>=2 only samples up
        to t-2 have arrived. Distances are in mm and speeds in mm/ms.
        """
        if not self.active:
            return np.zeros(9)
        q = enc[RH]
        if t > 2:
            self.velocity = (q - self.q) * 500.0 + self.dv * 0.46
        self.q = q.copy()
        if t > 0:
            x, y = self.forecast(q, self.velocity, self.force)
            self.dv = y - self.velocity
        else:
            x, y = q, self.velocity.copy()
        gap = self.gap - (x - self.initial[RH]) @ self.g * 1000
        v = y @ self.g
        if gap < -0.38:
            self.active = False
            return np.zeros(9)
        # Brake in advance. Use a slow final approach even when encoder
        # bias or chamfer geometry makes the estimated clearance negative.
        crawl = 0.0085
        if t >= 18 and v > 0.001:
            crawl += min(0.0035, (t - 16) * 0.00025)
        rate = 0.18
        target = np.clip(
            (crawl + rate * (gap - 0.10 - v)) / (1 + rate * 1.55), crawl, 0.070
        )
        # Estimate local force-to-speed response on the unloaded nominal hand.
        free = self.forecast(x, y, 0)[1] @ self.g
        probe = -3.0 if target < free else 4.0
        trial = self.forecast(x, y, probe)[1] @ self.g
        drive = (target - free) * abs(probe) / max(1.0e-4, abs(trial - free))
        self.force = float(np.clip(drive, -5.5, 1.3 if gap < 0.01 else 8.0))
        self.log.append([t, float(gap), float(v), float(target), self.force])
        return self.offset(self.force)[:9]
