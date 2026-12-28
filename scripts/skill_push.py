"""Two fingertips behind a coin, followed by a thumb/index regrasp at its actual y."""

from functools import lru_cache

import numpy as np
from magic_model import Hand
from scipy.optimize import brentq, least_squares
from scipy.spatial import ConvexHull
from skill_drive import Block
from skill_plan import FINGER, HOME, PULL, Plan, blend, mix, path, pull, smooth
from skill_rgb import EYE, FOCAL, RADIUS, ROLL, THICK, region
from wrist_profile import CHAMFER

# A single middle-finger configuration for the whole workspace. In the pull
# orientation the index and middle tips straddle the back of the coin.
MIDDLE = [0.61915683, -0.01238356, 0.27053271, 0.13398326]
CLEARANCE = 0.28
LEAD = 1.8


def footprint(xyz, height):
    """Project the part of a convex fingertip below a horizontal plane."""
    hull = ConvexHull(xyz)
    edges = xyz[hull.simplices[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)]
    crossing = edges[
        (edges[:, :, 2].min(1) <= height) & (edges[:, :, 2].max(1) > height)
    ]
    a, b = np.moveaxis(crossing, 1, 0)
    cut = a + (b - a) * ((height - a[:, 2]) / (b[:, 2] - a[:, 2]))[:, None]
    xy = np.vstack([xyz[xyz[:, 2] <= height], cut])[:, :2]
    return xy[ConvexHull(xy).vertices]


def separation(poly, center):
    vec = np.roll(poly, -1, 0) - poly
    t = np.clip(((center - poly) * vec).sum(1) / (vec * vec).sum(1), 0, 1)
    return np.linalg.norm(poly + t[:, None] * vec - center, axis=1).min()


@lru_cache
def push_pose():
    """Find the nominal circle tangent to both hand hulls, including the bevel."""
    h = Hand()
    h.m.opt.gravity[:] = -9.81 * PULL[2]
    q = FINGER.copy()
    q[9:13] = MIDDLE
    h.pose(q)
    assert h.d.ncon == 0
    pads = []
    for g in (58, 76):
        xyz = h.pts(g) @ PULL.T - pull().tip
        pads.append(
            [
                (
                    footprint(xyz, THICK["coin"] - CLEARANCE - depth),
                    RADIUS - CHAMFER + depth,
                )
                for depth in (0.0, CHAMFER)
            ]
        )

    def error(center):
        return np.array(
            [
                min(separation(poly, center) - radius for poly, radius in pair)
                for pair in pads
            ]
        )

    fit = least_squares(error, [-16.0, -10.625])
    assert np.linalg.norm(fit.fun) < 1e-5 and fit.x[0] < 0
    cmd = q + h.d.qfrc_bias / h.m.actuator_gainprm[:, 0]
    return cmd, np.r_[-fit.x, CLEARANCE]


class PushPlan(Plan):
    def approach(self, s):
        self.press, self.offset = push_pose()
        self.push = 0.0  # No top pressure. The trailing rim supplies the push reaction.
        t = np.arange(0, 1641, 20)
        self.point = np.r_[s.xy, self.height] + self.offset + [LEAD, 0.0, 0.0]
        traj = blend(HOME, self.point + [0, 0, 36.0], mix(t, 0, 1050))
        traj -= mix(t, 1080, 1510) * [0, 0, 36.0]
        arm = path(t, self.trace(traj, pull().tip, PULL, self.last))
        t2 = np.arange(0, 1640, 2)
        return arm, blend(pull().cmd, self.press, mix(t2, 0, 900))

    def reobserve(self):
        # Unload and move just far enough to uncover the disk, staying local.
        t = np.arange(0, 881, 20)
        traj = self.end + mix(t, 20, 300) * [0.0, 0.0, 30.0]
        traj -= mix(t, 150, 670) * [50.0, 0.0, 0.0]
        self.wait = traj[-1]
        arm = path(t, self.trace(traj, pull().tip, PULL, self.last))
        return arm, np.tile(self.press, (440, 1))

    def reseat(self, s):
        t = np.arange(0, 1081, 20)
        self.point = np.r_[s.xy, self.height] + self.offset + [LEAD, 0.0, 0.0]
        traj = blend(self.wait, self.point + [0.0, 0.0, 30.0], mix(t, 0, 560))
        traj -= mix(t, 590, 960) * [0.0, 0.0, 30.0]
        return path(t, self.trace(traj, pull().tip, PULL, self.last)), np.tile(
            self.press, (540, 1)
        )

    def retreat(self):
        t = np.arange(0, 1681, 20)
        traj = self.end + mix(t, 90, 420) * [0.0, 0.0, 5.0]
        traj += mix(t, 220, 780) * [0, 0, 41.0]
        traj = blend(traj, HOME, mix(t, 610, 1680))
        arm = path(t, self.trace(traj, pull().tip, PULL, self.last))
        t2 = np.arange(0, 1680, 2)
        return arm, blend(self.press, pull().cmd, mix(t2, 690, 1480))


def coin_axis(rgb, registration):
    """Only x is observable through the slot. Do not estimate an occluded y."""
    pix = region(rgb, "coin", minimum=72)
    if pix is None:
        return None
    scale = (EYE[2] - registration[2] - THICK["coin"]) / FOCAL
    x = registration[0] + scale * (pix @ ROLL[0, :2])
    if not 12.5 <= np.ptp(x) <= 28.9:
        return None
    # The gap between the two distal phalanges exposes the trailing rim.
    # With a narrow slot the near edge is truncated. Use the known radius
    # at the top of the bevel until both sides of the diameter are visible.
    center = (x.min() + x.max()) / 2 if np.ptp(x) > 26 else x.max() - (RADIUS - CHAMFER)
    return float(center), float(np.ptp(x))


def push(policy, s):
    from skill_policy import EXPOSURES, Stop, on_desk, require

    p = policy.plan
    policy.log["slide_goal_mm"] = [policy.log["goal_mm"][0], float(s.xy[1])]
    policy.log["push_windows_ms"] = []
    yield Block("reach", p.approach(s))
    reason = yield from stroke(policy, s)
    if reason in ("push_slip", "push_stalled"):
        reply = yield Block("uncover", p.reobserve(), EXPOSURES)
        observed = policy.stable(reply, "push_no_relock")
        require(observed.kind == "coin" and on_desk(observed), "push_outside_support")
        require(
            s.xy[0] - observed.xy[0] > 18 and abs(observed.xy[1] - s.xy[1]) < 7,
            "insufficient_progress",
        )
        policy.log["relock"] = {
            "ms": reply.tick,
            "xy_mm": observed.xy.tolist(),
            "reason": reason,
        }
        yield Block("reseat", p.reseat(observed))
        reason = yield from stroke(policy, observed)
    yield Block("withdraw", p.retreat())
    if reason:
        raise Stop(reason)


def stroke(policy, s):
    from skill_policy import EXPOSURES, motion

    p = policy.plan
    goal = np.r_[policy.log["goal_mm"][0], s.xy[1]]
    q = np.r_[FINGER[5:9], MIDDLE]
    arm, hand = p.stroke(goal + p.offset[:2])
    duration = len(hand) * 2
    distance = p.point[0] - p.end[0]
    encounter = 2 * int(
        np.ceil(duration * brentq(lambda t: distance * smooth(t) - LEAD, 0.0, 1.0) / 2)
    )
    r = yield Block("align", motion(arm, hand, 0, encounter), finger_target=q)
    begin = r.tick
    start = encounter
    # Extra observations in the long central portion prevent a blind sweep if
    # the fingers ride over the coin. Only the final 360 ms change the endpoint.
    cuts = [
        *range(encounter + 160, duration - 459, 160),
        duration - 360,
        duration - 240,
        duration - 120,
    ]
    for cut in cuts:
        rest = duration - cut
        reply = yield Block("drag", motion(arm, hand, start, cut), EXPOSURES, q)
        start = cut
        xs = []
        last = 0
        for index, f in enumerate(reply.frames):
            read = coin_axis(f.rgb, policy.registration)
            record = {"ms": f.t, "used_ms": reply.tick, "valid": read is not None}
            if read:
                x, span = read
                xs.append(x)
                last = index
                record.update(x_mm=x, span_mm=span)
            policy.log["images"].append(record)
        tip = np.array([p.contact_xy(f.q)[0] for f in reply.frames])
        ref = np.array([p.contact_xy(arm[0, cut - d])[0] for d in EXPOSURES])
        reason = None
        if not xs:
            reason = "push_occluded"
        elif not 15.6 < tip[last] - xs[-1] < 24.0:
            reason = "push_slip"
        elif len(xs) == 2 and tip[0] - tip[1] > 3.2 and xs[0] - xs[1] < 0.6:
            reason = "push_stalled"
        if reason:
            halt = yield Block("brake", p.brake(arm, hand, start), finger_target=q)
            policy.log["push_windows_ms"].append([begin, halt.tick])
            return reason
        if rest > 360 or len(xs) != 2:
            continue
        residual = xs - tip
        # Use short relative slip and the observed finger deflection. Some of
        # the latter relaxes after unloading. Keep the commanded pad over the desk.
        ahead = np.clip(80.0 / 60.0 * (residual[1] - residual[0]), -0.7, 0.7)
        target = p.end[0] + residual[-1] + 0.85 * (tip[-1] - ref[-1]) + ahead
        change = np.clip(0.8 * (goal[0] - target), -0.022 * rest, 0.022 * rest)
        change = max(change, 12.0 - p.end[0])
        delta = np.r_[change, 0.0]
        policy.log["updates"].append(
            {
                "ms": reply.tick,
                "remaining_ms": rest,
                "forecast_x_mm": float(target),
                "adjust_mm": delta.tolist(),
            }
        )
        arm = p.displace(arm, start, delta)
    r = yield Block("drag", motion(arm, hand, start, duration), finger_target=q)
    policy.log["push_windows_ms"].append([begin, r.tick])
    return None
