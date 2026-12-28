"""A causal policy. Inputs are RGB bytes, synchronized encoder packets and a clock."""

import numpy as np
from skill_drive import Block
from skill_plan import Plan, Unreachable, gap, pull
from skill_rgb import CARD, RADIUS, axes, locate, register
from t800_trial import HAND

EXPOSURES = (100, 40)


class Stop(Exception):
    """No second attempt or pose reset after imperfect evidence."""


def require(condition, reason):
    if not condition:
        raise Stop(reason)


def on_desk(s):
    extent = abs(axes(s.yaw)) @ (CARD / 2) if s.kind == "card" else np.full(2, RADIUS)
    return (
        s.xy[0] > extent[0]
        and s.xy[0] < 370 - extent[0]
        and abs(s.xy[1]) + extent[1] < 176
    )


def grip_point(s, lateral=15):
    x, y = s.xy
    if s.kind == "coin":
        require(1.55 < x < 4.95 and abs(y) < lateral, "coin_outside_pinch")
        return np.r_[x - 10.85, y]
    require(4 < x < 19 and abs(y) < 20, "card_outside_pinch")
    tip = np.r_[np.clip(x - 20, -13, -7), y]
    margin = CARD / 2 - abs((tip - s.xy) @ axes(s.yaw))
    require(min(margin) > 6, "short_overhang")
    return tip


def limit(x, bound):
    return x * min(1, bound / max(np.linalg.norm(x), 1e-10))


def motion(arm, hand, start, end):
    return arm[:, start : end + 1], hand[start // 2 : end // 2]


class Policy:
    def __init__(self, mode="predict"):
        if mode not in ("fixed", "predict", "guard", "push"):
            raise ValueError("Unknown tabletop policy")
        if mode == "push":
            from skill_push import PushPlan

            self.plan = PushPlan()
        else:
            self.plan = Plan()
        self.mode = mode
        self.log = {"mode": mode, "images": [], "updates": [], "gaps": []}

    def see(self, reply, previous=None, lift=0.0):
        reads = []
        for frame in reply.frames:
            s = locate(frame.rgb, self.registration, previous=previous, lift=lift)
            entry = {"ms": frame.t, "used_ms": reply.tick, "valid": s is not None}
            if s:
                entry.update(
                    kind=s.kind,
                    xy_mm=s.xy.tolist(),
                    yaw_deg=float(np.rad2deg(s.yaw)),
                    area_fraction=s.fraction,
                )
            self.log["images"].append(entry)
            reads.append(s)
        return reads

    def stable(self, reply, reason, previous=None, lift=0.0):
        a, b = self.see(reply, previous, lift)
        require(
            a and b and a.kind == b.kind and np.linalg.norm(a.xy - b.xy) < 0.65, reason
        )
        return b

    def gap(self, reply, s):
        width = gap(reply.q)
        self.log["gaps"].append({"ms": reply.tick - 2, "mm": width})
        low, high = (1.55, 2.4) if s.kind == "coin" else (0.04, 0.50)
        require(low < width < high, "encoder_gap")

    def traction(self, r, s, goal):
        """Require early visual progress and bound slip before the pad runs off."""
        pair = self.see(r, s)
        obs = {"ms": r.tick}
        self.log["probe"] = obs
        if not all(pair):
            return "no_slide_evidence"
        u = (goal - s.xy) / np.linalg.norm(goal - s.xy)
        tip = np.array([self.plan.contact_xy(frame.q) - s.xy for frame in r.frames])
        obj = np.array([read.xy - s.xy for read in pair])
        progress = obj @ u
        slip = np.linalg.norm(tip - obj, axis=1)
        obs.update(
            tip_progress_mm=(tip @ u).tolist(),
            progress_mm=progress.tolist(),
            slip_mm=slip.tolist(),
        )
        if progress[-1] < 0.9 or slip[-1] > 3.6:
            return "lost_traction"
        return None

    def drag(self, s, goal):
        plan = self.plan
        arm, hand = plan.stroke(goal)
        duration = len(hand) * 2
        start = 0
        if self.mode in ("guard", "push"):
            start = plan.probe_cut(duration)
            r = yield Block("probe", motion(arm, hand, 0, start), EXPOSURES)
            refusal = self.traction(r, s, goal)
            if refusal:
                yield Block("brake", plan.brake(arm, hand, start))
                self.log["probe"]["stop_xy_mm"] = plan.end[:2].tolist()
                yield Block("withdraw", plan.withdraw(early=True))
                raise Stop(refusal)
        for rest in (360, 240, 120):
            cut = duration - rest
            r = yield Block("drag", motion(arm, hand, start, cut), EXPOSURES)
            start = cut
            pair = self.see(r, s)
            if not all(pair):
                continue
            # Extrapolate slip relative to the index over the next 80 ms.
            # Beyond that interval assume the object sticks to the moving pad.
            tips = np.array([plan.contact_xy(f.q) for f in r.frames])
            centers = np.array([o.xy for o in pair])
            slip = centers - tips
            velocity = (slip[1] - slip[0]) / (r.frames[1].t - r.frames[0].t)
            expected = plan.end[:2] + slip[1] + limit(velocity * 80, 1.2)
            delta = limit(0.78 * (goal - expected), rest * 0.022)
            delta[0] = max(delta[0], 1.7 - plan.end[0])
            if self.mode == "fixed" or np.linalg.norm(delta) < 0.1:
                delta[:] = 0
            if np.any(delta):
                arm = plan.displace(arm, start, delta)
            self.log["updates"].append(
                {
                    "ms": r.tick,
                    "remaining_ms": rest,
                    "forecast_mm": expected.tolist(),
                    "adjust_mm": delta.tolist(),
                }
            )
        yield Block("drag", motion(arm, hand, start, duration))

    def task(self):
        p = self.plan
        r = yield Block("seek", p.idle(), EXPOSURES)
        a, b = (register(frame.rgb) for frame in r.frames)
        require(
            a is not None and b is not None and np.linalg.norm(a - b) < 0.22, "no_desk"
        )
        self.registration = (a + b) / 2
        self.log["registration_mm"] = self.registration.tolist()
        p.height = self.registration[2]
        s = self.stable(r, "no_stable_target")
        require(on_desk(s), "not_supported")
        h = s.thickness
        self.log["detected"] = s.kind
        self.log["start_mm"] = s.xy.tolist()
        goal = np.array([3.50 if s.kind == "coin" else 10.0, 0.0])
        self.log["goal_mm"] = goal.tolist()
        use_rim = self.mode == "push" and s.kind == "coin"
        if use_rim:
            from skill_push import push

            yield from push(self, s)
        else:
            r = yield Block("reach", p.reach(s.xy, h))
            residual = p.press - r.q[HAND] - (pull().cmd - pull().q)
            load = -np.linalg.lstsq(pull().load.T, residual, rcond=None)[0][2]
            self.log["index_proxy"] = float(load)
            require(0.045 < load < 1.8, "no_pressure_signature")
            yield from self.drag(s, goal)
            yield Block("withdraw", p.withdraw())
        r = yield Block("turn", p.flip(h), EXPOSURES)
        edge = self.stable(r, "no_clean_edge")
        require(s.kind == edge.kind, "target_changed")
        self.log["edge_mm"] = edge.xy.tolist()
        tip = grip_point(edge, lateral=98 if use_rim else 15)
        self.log["tip_mm"] = tip.tolist()
        r = yield Block("pinch", p.close(tip, h))
        self.gap(r, s)
        r = yield Block("proof", p.carry([-12.0, 0.0, 12.0], 320, 160), EXPOSURES)
        self.gap(r, s)
        lifted = self.stable(r, "no_visible_proof", edge, 12)
        require(np.linalg.norm(lifted.xy - edge.xy + [12, 0]) < 3, "failed_proof")
        lateral = -edge.xy[1] if use_rim else 0.0
        if use_rim:
            self.log["recenter_mm"] = float(lateral)
        r = yield Block(
            "present",
            p.carry([-33.0, lateral, 63.0], 960 if use_rim else 600, 600),
            EXPOSURES,
        )
        self.gap(r, s)
        final = self.stable(r, "unconfirmed", edge, 75)
        require(
            np.linalg.norm(final.xy - edge.xy + [45, -lateral]) < 3.5, "visual_drift"
        )

    def run(self):
        try:
            yield from self.task()
        except Unreachable as exc:
            self.log["outcome"] = "unreachable"
            self.log["reach_note"] = str(exc)
        except Stop as exc:
            self.log["outcome"] = str(exc)
        else:
            self.log["outcome"] = "confirmed"
