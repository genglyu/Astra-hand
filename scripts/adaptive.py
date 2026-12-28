"""Cross-entropy search over finger commands using the current simulator state.

The rollout workers copy qpos, qvel and warm-start accelerations. Only a set of
joint targets is returned to the live simulation. Assumes a 1 ms timestep.
"""

from copy import copy

import mujoco as mj
import numpy as np
from hand import axis
from mujoco.rollout import Rollout
from scipy.spatial.transform import Rotation


class Planner:
    def __init__(self, m, task, ref, cfg, speed, cone):
        self.workers = [mj.MjData(m) for _ in range(6)]
        self.pool = Rollout(nthread=len(self.workers))
        self.ref = ref
        self.cfg = cfg
        self.speed = speed
        self.fwd = np.array([np.sin(cone), 0, np.cos(cone)])
        self.rng = np.random.default_rng(856 if task == "charge" else 986)

    def close(self):
        self.pool.close()

    def steer(self, m, d, u, i):
        """Track a reference pen direction and centre for three 45 ms blocks."""
        pool, workers, rng = self.pool, self.workers, self.rng
        qref = self.ref["qpos"]
        fwd = self.fwd
        N, K = 45, 3
        cols = [5, 6, 7, 9, 10, 11]
        idx = np.arange(1, N * K + 1)
        M = np.maximum(1 - abs(idx[:, None] / N - np.arange(1, K + 1)), 0)
        x = np.r_[d.time, d.qpos, d.qvel]
        start = d.ctrl[cols]
        target = qref[i + idx[4::5], 22:25]
        a = axis(qref[i + idx[4::5], 25:29])
        base = u[i + np.arange(1, K + 1) * N - 1][:, cols]

        def evaluate(ps):
            pred = np.tile(u[i : i + N * K], (len(ps), 1, 1))
            knots = ps.reshape(-1, K, 6) * np.array([0.10, 0.035, 0.16] * 2) + base
            knots = np.clip(
                knots,
                [-0.16, -0.12, 0, -0.16, -0.11, 0],
                [1.0, 0.1, 1.0, 1.0, 0.14, 1.0],
            )
            knots = np.concatenate((np.tile(start, (len(ps), 1, 1)), knots), axis=1)
            for j in range(1, K + 1):
                h = np.array([0.68, 0.185, 0.50] * 2)
                knots[:, j] = knots[:, j - 1] + np.clip(
                    knots[:, j] - knots[:, j - 1], -h, h
                )
            pred[:, :, cols] = (
                M @ knots[:, 1:] + np.maximum(1 - idx / N, 0)[:, None] * start
            )
            trials = pool.rollout(
                m, workers, x, pred, initial_warmstart=d.qacc_warmstart.copy()
            )[0][:, 4::5]
            direction = axis(trials[:, :, 26:30])
            dx = trials[:, :, 23:26] - target
            tracking = ((direction - a) ** 2).sum(-1) * 90 + (
                (dx * np.array([115, 120, 102])) ** 2
            ).sum(-1)
            tracking += (
                np.maximum(np.max(np.abs(trials[:, :, 30:52]), axis=-1) - 10, 0) ** 2
                * 0.3
            )
            tilt = np.sqrt((direction @ fwd) ** 2 + direction[:, :, 1] ** 2)
            tracking += np.maximum(0.17 - tilt, 0) ** 2 * 120
            loss = np.mean(
                tracking * np.linspace(1, 0.58, len(a)), axis=1
            ) + 0.052 * np.mean(ps**2, axis=1)
            return pred, loss

        mean = np.zeros(K * 6)
        sigma = np.ones(K * 6) * 0.52
        best = 1e10
        for gen in range(11):
            ps = rng.normal(mean, sigma, (24, K * 6))
            ps[0] = mean
            preds, loss = evaluate(ps)
            k = loss.argmin()
            if loss[k] < best:
                best = loss[k]
                choice = preds[k, :N].copy()
            keep = ps[loss.argsort()[:5]]
            mean = keep.mean(0)
            sigma = np.maximum(0.05, 0.35 * sigma + 0.65 * keep.std(0))
            if best < 0.003:
                break
        u[i : i + N] = choice

    def launch(self, m, d, u, n):
        """Re-plan the 100 ms launch pulse at the end of settling, before liftoff."""
        pool, workers, rng = self.pool, self.workers, self.rng
        cfg, speed = self.cfg, self.speed
        x = np.r_[d.time, d.qpos, d.qvel]
        fe = np.array([5, 9, 13, 18])

        def evaluate(ps):
            ctrl = np.tile(u[n : n + 100], (len(ps), 1, 1))
            t = np.arange(100)[None, :, None]
            p = ps.reshape(len(ps), 1, 5, 4)
            rise = np.clip((t - cfg["start_ms"] - p[:, :, 0] * 3) / 6, 0, 1)
            fall = np.clip(
                (np.asarray(cfg["stop_ms"]) + 5 + p[:, :, 1] * 3 - t) / 5, 0, 1
            )
            ctrl[:, :, fe] = -0.135 + rise * fall * (
                np.clip(cfg["MCP_FE"] + p[:, :, 2] * 0.14, -0.1, 1.46) + 0.135
            )
            ctrl[:, :, fe + 1] = (
                rise
                * fall
                * np.clip(
                    cfg["MCP_AA"] + p[:, :, 3] * 0.024,
                    [-0.18, -0.19, -0.034, -0.034],
                    [0.12, 0.19, 0.18, 0.18],
                )
            )
            ctrl[:, :, fe + 2] = (
                rise * fall * np.clip(cfg["PIP"] + p[:, :, 4] * 0.12, 0, 1.65)
            )
            s = pool.rollout(
                m, workers, x, ctrl, initial_warmstart=d.qacc_warmstart.copy()
            )[0]
            r = s[:, -1]
            a = axis(r[:, 26:30])
            w = Rotation.from_quat(r[:, 26:30], scalar_first=True).apply(r[:, -3:])
            w -= a * (a * w).sum(1, keepdims=True)
            xyz = r[:, 23:26]
            v = r[:, -6:-3]
            dt = (
                v[:, 0]
                + np.sqrt(np.maximum(0, v[:, 0] ** 2 + 2 * 9.81 * (xyz[:, 0] - 0.023)))
            ) / 9.81
            end = xyz + v * dt[:, None]
            ang = np.arctan2(a[:, 0], a[:, 1]) - w[:, 2] * dt
            err = (
                ((ang - 6.32) * 2.5) ** 2
                + ((end[:, 2] - 0.137) * 44) ** 2
                + (end[:, 1] * 65) ** 2
            )
            err += ((w[:, 2] + 20.8) * 0.125) ** 2 + ((w[:, :2] * 0.2) ** 2).sum(1)
            err += ((v[:, 0] - 0.83) * 3) ** 2 + ((xyz[:, 0] - 0.093) * 25) ** 2
            err += (
                np.maximum(np.max(abs(s[:, :, 30:52]) / speed, axis=(1, 2)) - 0.98, 0)
                * 32
            ) ** 2
            return ctrl, err

        # Ballistic ranking cannot detect a hard impact or a missed catch.
        # Validate shortlisted pulses against the full remaining contact sequence.
        barrel = m.geom("barrel").id

        def catches(pulse):
            trial = copy(d)
            tail = u[n:].copy()
            tail[:100] = pulse
            final = []
            for j, cmd in enumerate(tail):
                trial.ctrl[:] = cmd
                mj.mj_step(m, trial)
                if any(c.dist < -0.0019 and barrel in c.geom for c in trial.contact):
                    return False
                if j >= len(tail) - 500:
                    if not any(
                        barrel in c.geom and c.efc_address >= 0 for c in trial.contact
                    ):
                        return False
                    final.append(trial.qpos[22:25].copy())
            return (
                np.linalg.norm(np.ptp(final, axis=0)) < 0.003
                and axis(trial.qpos[25:])[1] > 0.94
            )

        best = 1e10
        mean = np.zeros(20)
        sigma = np.ones(20) * 0.68
        for i in range(75):
            ps = rng.normal(mean, sigma, (36, 20))
            ps[0] = mean
            ctrl, err = evaluate(ps)
            keep = ps[err.argsort()[:8]]
            if err.min() < best:
                best = err.min()
                u[n : n + 100] = ctrl[err.argmin()]
            mean = 0.15 * mean + 0.85 * keep.mean(0)
            sigma = np.maximum(0.008, 0.65 * sigma + 0.35 * keep.std(0))
            if err.min() < 0.50:
                for j in err.argsort()[:3]:
                    if err[j] < 0.5 and catches(ctrl[j]):
                        u[n : n + 100] = ctrl[j]
                        return
