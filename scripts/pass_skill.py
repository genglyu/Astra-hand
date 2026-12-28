"""Physical two-hand exchange followed by the wrist-fixed skill.

Only motor targets, encoder packets and camera measurements cross the
device boundary. Advisory metadata is never taken from the physical audit.
"""

from collections import deque

import numpy as np
from pass_delay import MODES, CalibratedStream, opening_delay
from pass_path import FIRM, FOLD, OPEN
from pass_policy import END, FRAME, LAG, PROBE, Release, Retention, Stream
from pen_lab import U0
from pick_reach import RATE, interpolate, smooth
from pick_skill import Motion, support_rows
from pick_world import ARMS, MOTORS, parked
from t800_dual import NATIVE


class Exchange(Motion):
    def __init__(self, device, p, route):
        super().__init__(device)
        self.p = p
        self.route = route
        self.take = 1 - p.side
        self.u = MOTORS[p.side]
        self.v = MOTORS[self.take]
        self.give = ARMS[p.side]
        self.arms = np.r_[self.give, ARMS[self.take]]
        self.start = device.current.copy()
        self.direction = p.sign * (1 - 2 * p.side)
        self.queue = deque()
        self.release = Release(FIRM, route.center, route.normal)
        self.trace = {}

    def transit(self, policy="adaptive"):
        t = self.route
        state = parked()
        state[self.v] = OPEN
        state[self.u] = self.start[self.u]
        state[self.arms] = t.insert[0]
        js = np.r_[12, self.arms]
        rates = np.r_[RATE, RATE[1:]]
        n = round(
            max(1.0, np.max(abs(state[js] - self.start[js]) / rates) * 1.9) * 1000
        )
        q = interpolate(self.start, state, n)
        q[:, self.v] = self.start[self.v] + smooth(np.arange(n + 1)[:, None] / 620) * (
            FOLD - self.start[self.v]
        )
        self.to = q
        self.stream(q)
        self.open = interpolate(self.io.current, state, 360)
        self.calibration = None
        if policy in MODES:
            samples = []
            self.stream(self.open, sample=lambda q: samples.append(q[self.v]))
            lag, advance = opening_delay(self.open[1:, self.v], samples)
            self.calibration = (policy, advance)
            self.trace.update(response_ms=lag, excess_ms=advance)
        else:
            self.stream(self.open)
        self.insert = support_rows(
            self.io.current, len(t.insert) - 1, self.arms, t.insert
        )
        self.stream(self.insert)
        self.io.station(self.io.current, self.take, self.direction)

    def observe(self, t):
        if (t + 20) % FRAME == 0:
            self.queue.append(self.io.expose())
        if self.queue and self.queue[0][0] + LAG <= self.io.tick:
            return self.queue.popleft()

    def exchange(self, extra=120):
        io = self.io
        state = io.current.copy()
        goal = state.copy()
        goal[self.v] = FIRM
        placed = interpolate(state, goal, 200)
        start = io.tick
        permit = False
        for i in range(200 + extra + 1):
            frame = self.observe(i - 375)
            if frame is not None:
                t, px, _ = frame
                self.release.see(t - start, px)
            permit = self.release.update(i, io.feedback().q[self.v])
            if i >= 200 and (permit or i >= 200 + extra):
                break
            io.send(placed[min(i + 1, 200)], 0.0, 0.0)
        self.trace.update(
            approved=bool(permit), tighten_ms=io.tick - start, **self.release.info()
        )
        if not permit:
            self.stream(placed[::-1])
            return False
        self.trace["let_go"] = io.tick
        goal[self.u] = self.p.shape.pre + self.p.shape.sag
        n = 175
        path = interpolate(io.current, goal, n)
        for j in range(n):
            self.observe(j - n)
            io.send(path[j + 1], 0.0, 0.0)
        return True

    def cancel(self):
        self.stream(self.insert[::-1])
        self.stream(self.open[::-1])
        self.stream(self.to[::-1])

    def rotate(self, net, memory=None, *, takeoff=True, observer=None, timing=None):
        io = self.io
        skip = PROBE if memory is not None else 0
        anchor = io.tick - skip
        monitor = Retention()
        ctrl = (
            Stream(net, memory, observer)
            if self.calibration is None
            else CalibratedStream(net, memory, observer, *self.calibration)
        )
        if "load_weight" in net and memory is None:
            from pass_load import LoadController

            ctrl.agent = LoadController(net)
        clock = None
        hold = timing == "hold"
        if hold:
            from pass_hold import HoldClock

            clock = HoldClock(ctrl, net, observer, self.calibration)
        elif timing is not None:
            from pass_late import CameraClock

            clock = CameraClock(ctrl, timing)
        duration = PROBE + END + (FRAME if hold else 0)
        u = support_rows(io.current, duration)
        if takeoff:
            path = self.route.depart
            u[:, self.give] = path[np.minimum(np.arange(duration + 1), len(path) - 1)]
        velocity = np.gradient(u[:, NATIVE], axis=0) * 1e3
        accel = np.gradient(velocity, axis=0) * 1e3
        for t in range(skip, duration):
            frame = self.observe(t)
            if frame is not None:
                s, _px, ends = frame
                if s - anchor >= -20:
                    if clock is None:
                        ctrl.image(s - anchor, t, ends)
                    else:
                        clock.receive(s - anchor, t, _px, ends)
            if clock is not None:
                clock.before_update(t)
            packet = io.feedback()
            if t >= duration - 40:
                monitor.observe(io.current[self.v], packet.q[self.v], packet.dq[self.v])
            action = (clock if hold else ctrl).update(t, packet.q[self.v])
            u[t, self.v] = U0 if action is None else action
            io.send(u[t], velocity[t], accel[t])
        if hold:
            assert clock.window.shift == FRAME
            ctrl = clock.window.active
        pre = sum(
            int(np.isfinite(v).all()) for j, v in ctrl.frames.items() if j < PROBE
        )
        return {
            "probe_valid": pre,
            **({"probe_ms": PROBE + FRAME} if hold else {}),
            **({"probe_timing": clock.info()} if clock is not None else {}),
            **({"calibration": ctrl.info()} if self.calibration else {}),
            "readable": sum(int(np.isfinite(v).all()) for v in ctrl.frames.values()),
            "received": len(ctrl.frames),
            "before": ctrl.start.tolist(),
            "after": ctrl.estimate.tolist(),
            **monitor.report(),
            **({"forecast": ctrl.horizon.report()} if observer is not None else {}),
        }

    def retire(self, ik):
        rest = parked()
        current = self.io.current
        js = np.r_[12, self.arms]
        rates = np.r_[RATE, RATE[1:]]
        n = max(1450, int(np.ceil(np.max(abs(rest[js] - current[js]) / rates) * 1950)))
        path = interpolate(current, rest, n)
        # No return is authorized through the other hand or the torso.
        if any(not ik.clear(row) for row in path[::10]):
            return False
        self.stream(path)
        self.hold(300)
        return True


class Handoff:
    def __init__(
        self,
        routes,
        actor,
        planner=None,
        *,
        policy="adaptive",
        observer=None,
        stop=False,
        probe_timing=None,
    ):
        if stop and observer is None:
            raise ValueError("A stop rule requires a sensor observer")
        self.observer = observer
        self.stop = stop
        self.probe_timing = probe_timing
        self.policy = policy
        self.planner = planner
        self.routes = routes
        self.actor = actor.copy()
        if policy in ("slow", "entry", "no_pulse"):
            self.actor.pop("pulse_layers", None)
            self.actor.pop("pulse_limit", None)
        if policy == "slow":
            self.actor.pop("fast_layers", None)
            self.actor.pop("loop_layers", None)
        if policy == "entry":
            self.actor.pop("loop_layers", None)

    def __call__(self, io, run, skill):
        if self.planner is not None and self.planner.placed is not None:
            from pick_place import reposition

            return reposition(skill, run, self.planner.placed)
        p = skill.plan
        route = self.routes.get(p.shape, p.offset, p.side)
        pas = Exchange(io, p, route)
        run.enter(
            io.tick,
            "transfer",
            side=pas.take,
            direction=int(pas.direction),
            residual=float(route.residual),
            clearance=float(route.clearance_mm),
        )
        record = run.events[-1]
        pas.transit(self.policy)
        take = pas.exchange()
        record.update(pas.trace)
        if not take:
            pas.cancel()
            return False
        memory = None
        while run.spin_count < run.mission.attempts:
            fresh = memory is None
            run.enter(
                io.tick,
                "spin",
                side=pas.take,
                direction=int(pas.direction),
                probe_ms=PROBE if fresh else 0,
            )
            record = run.events[-1]
            record.update(
                pas.rotate(
                    self.actor,
                    memory,
                    takeoff=fresh,
                    observer=self.observer,
                    timing=self.probe_timing if run.spin_count == 1 else None,
                )
            )
            if not record["retained"]:
                if (
                    run.spin_count >= run.mission.attempts
                    or run.tries >= run.mission.pickups
                ):
                    run.enter(io.tick, "unavailable", reason="not_retained")
                    return True
                if self.planner is None or not pas.retire(self.planner):
                    run.enter(io.tick, "unavailable", reason="no_return")
                    return True
                skill.parked = True
                return False
            run.enter(io.tick, "retained")
            if self.stop and record["forecast"]["approved"]:
                run.enter(io.tick, "done", reason="sensor_stop")
                return True
            memory = np.asarray(record["after"])
            if self.policy == "forget":
                from pen_response import CENTER

                memory = CENTER.copy()
        run.enter(io.tick, "done", reason="budget" if self.stop else "scheduled")
        return True
