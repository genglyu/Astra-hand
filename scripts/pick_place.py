"""Autonomous reorientation for an awkward initial direction on the desk."""

from dataclasses import dataclass

import numpy as np
from pass_path import GRIPS, OFFSET, timed_spline
from pick_reach import JOINTS, RATE, SIGMA, Solver, smooth
from pick_shape import yaw
from pick_skill import support_rows
from pick_world import MOTORS, ROOT
from scipy.optimize import least_squares
from table_vision import DECK, Sight


@dataclass
class Relocation:
    plan: object
    travel: np.ndarray
    target: np.ndarray


PRIOR = ROOT / "models/carry_prior.npz"


class HandoverSolver(Solver):
    def __init__(self, m, *, relocate=True, prior=PRIOR):
        super().__init__(m)
        self.relocate = relocate
        self.risk = {}
        self.rank_carry = True
        if prior:
            with np.load(prior) as a:
                self.risk = {g: -np.log(p) for g, p in zip(a["yaw"], a["rate"])}
        self.unsuitable = {
            (side, k) for side in range(2) for k in self.grips if k not in GRIPS
        }
        self.placed = None

    def candidates(self, sight, exclude=(), which=None, offset=0):
        rows = super().candidates(sight, exclude, which, offset)
        if offset != 0.0 or not self.risk or not self.rank_carry:
            return rows
        # Moving to a new position takes longer than a simple lift. Rank
        # alternative geometries by 3.1 s endurance on the training set.
        return sorted(rows, key=lambda r: r[0] + 1.15 * self.risk[r[3]])

    def level(self, g, side, a, b, theta, want, start, end):
        # Across a change of elbow branch the exact straight-line palm
        # interpolation can be infeasible. Preserve altitude and shaft tilt,
        # allowing redundant joints to choose a curved route over the table.
        R = g.pose()[1]
        n = R.T @ yaw(g.yaw)[:, 1]
        c = R.T @ (g.xyz * np.array([1.0, 1.0, -1.0]) * 0.001)
        reflect = SIGMA if side else np.ones(8)
        q0 = self.rest.copy()
        q0[MOTORS[side]] = g.close
        rows = [start]
        for t in np.linspace(0, 1, 33)[1:-1]:
            guide = a + t * (b - a)
            attitude = yaw(theta + t * (want - theta)) @ R
            ref = start + t * (end - start)

            def loss(x, guide=guide, attitude=attitude, ref=ref):
                p, M = self.pose(x)
                delta = p + M @ c - guide
                return np.r_[
                    delta * [45.0, 45.0, 480.0],
                    48.0 * (M @ n)[2],
                    4.2 * (M - attitude).ravel(),
                    (x - ref) * [6.0, 4.0, 4.0, 3.0, 4.0, 3.0, 7.0, 7.0],
                ]

            r = least_squares(
                loss,
                np.clip(ref, self.lo, self.hi),
                bounds=(self.lo, self.hi),
                max_nfev=23,
                ftol=0.0001,
            )
            q = r.x
            p, M = self.pose(q)
            if abs((M @ n)[2]) > 0.18 or (p + M @ c)[2] < DECK + 0.05:
                return
            q0[JOINTS[side]] = q * reflect
            if not self.clear(q0):
                return
            rows.append(q)
        rows.append(end)
        curve = timed_spline(rows, RATE, 1400, margin=1.24) * reflect
        return curve if len(curve) <= 5500 else None

    def realign(self, p, sight):
        side = p.side
        s = 1 - 2 * side
        reflect = SIGMA if side else np.ones(8)
        theta = s * p.angle
        g = p.shape
        # Reorient for a short, near-side pickup on the next pass.
        want = float(
            np.clip(np.clip(theta * 0.15, -12.0, 12.0), -26.0 - g.yaw, 26.0 - g.yaw)
        )
        want = float(np.clip(want, -15.0, 36.0))
        xy = np.r_[0.435, -0.215 * s]
        heading = np.deg2rad(90 + s * (want + g.yaw))
        drop = Sight(0, *xy, heading, (), 0.0)
        exclusion = {(side, k) for k in self.grips if k != g.yaw}
        goal = super().plan(drop, exclusion, which=side, offset=0.0)
        if goal is None or abs(goal.angle - s * want) > 0.001:
            return
        start = p.path(85.0) * reflect
        end = goal.path(85.0) * reflect
        a = (sight.center() + [0, 0, 0.085]) * [1, s, 1]
        b = np.r_[xy, DECK + 0.085] * [1, s, 1]
        # Keep the shaft approximately horizontal over its entire transit.
        rows = [start]
        q0 = self.rest.copy()
        q0[MOTORS[side]] = g.close
        for t in np.linspace(0, 1, 21)[1:-1]:
            R = yaw(theta + t * (want - theta))
            position = (
                a + t * (b - a) + R @ (-g.xyz * np.array([1.0, 1.0, -1.0]) * 0.001)
            )
            ref = start + t * (end - start)
            q, err = self.fit(position, R @ g.pose()[1], ref, weight=1.25, steps=26)
            if err > 2.8:
                break
            q0[JOINTS[side]] = q * reflect
            if not self.clear(q0):
                break
            rows.append(q)
        rows.append(end)
        curve = (
            timed_spline(rows, RATE, 1250, margin=1.30) * reflect
            if len(rows) == 21
            else None
        )
        if curve is None or len(curve) > 4650:
            from pick_carry import bridge

            curve = bridge(self, g, side, a, b, start, end)
        if curve is None:
            curve = self.level(g, side, a, b, theta, want, start, end)
        if curve is None:
            return
        return Relocation(goal, curve, np.r_[xy, heading])

    def plan(self, sight, exclude=(), which=None, offset=OFFSET, limit=None):
        self.placed = None
        selected = super().plan(
            sight, set(exclude) | self.unsuitable, which, OFFSET, limit
        )
        if selected is not None or not self.relocate:
            return selected
        # Pick near the middle when carrying only as far as a new approach.
        excluded = set(exclude)
        # Contorted arm poses can admit the initial grasp but not the
        # subsequent transit. Discard such a pose and use geometric priority
        # to find a near-side branch with a short collision-free return.
        self.rank_carry = True
        while True:
            p = super().plan(sight, excluded, which, 0.0, limit)
            if p is None:
                return None
            self.placed = self.realign(p, sight)
            if self.placed is not None:
                return p
            self.rejected["reorient"] += 1
            excluded.add((p.side, p.shape.yaw))
            self.rank_carry = False


def reposition(skill, run, relocation):
    device = skill.io
    run.enter(
        device.tick, "place", target=relocation.target.tolist(), hand=skill.plan.hand
    )
    path = relocation.travel.copy()
    # Decay the last optical offset over the first 2/3 of the carry.
    diff = device.current[skill.js] - path[0]
    path += diff * (1.0 - smooth(np.arange(len(path))[:, None] / (0.67 * len(path))))
    skill.guide = None
    q = support_rows(device.current, len(path) - 1, skill.js, path)
    lost = skill.stream(q, skill.servo, monitor=True)
    skill.plan = relocation.plan
    if not lost:
        lost = skill.move(2.2, 545, True)
        skill.release()
        skill.move(25.0, 250)
    run.events[-1]["lost"] = bool(lost)
    return False
