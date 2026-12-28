"""S1 pick, proof-lift and withdrawal skills. No dynamics object state is available."""

import numpy as np
from hand_stack import Fingers
from pick_reach import JOINTS, RATE, prepose, smooth
from pick_world import MOTORS, NQ, parked
from scipy.interpolate import CubicSpline
from t800_dual import NATIVE
from table_vision import locate, stable

PROOF_MM = 8.5


def path_time(arm_path, lo, hi, floor):
    derivatives = arm_path(np.linspace(lo, hi, 60), 1)
    return max(
        floor, int(np.ceil(abs(hi - lo) * 1875 * (abs(derivatives) / RATE).max())) + 6
    )


def support_rows(current, n, js=None, trajectory=None):
    a = np.broadcast_to(current, (n + 1, NQ)).copy()
    if js is not None:
        a[:, js] = trajectory
    return a


class Motion:
    def __init__(self, device):
        self.io = device
        self.guide = None

    def nominal(self):
        q = self.io.current.copy()
        if self.guide is not None:
            q[self.guide.js] -= self.guide.x
        return q

    def hold(self, duration):
        for _ in range(duration):
            self.io.send(self.io.current, 0.0, 0.0)

    def scan(self, wait=1120):
        io = self.io
        start = io.tick
        before = None
        while io.tick - start < wait:
            t, px = io.snap()
            self.hold(24)
            sight = locate(px, t)
            if io.gate.sight(sight, io.tick):
                if stable(before, sight):
                    return sight
                before = sight
            else:
                before = None
            self.hold(16)
        return None

    def stream(
        self, q, servo=None, monitor=False, after=0, interrupt=False, *, sample=None
    ):
        # First row is the previous reference. A new target is consumed per ms.
        native = q[:, NATIVE]
        v = np.gradient(native, axis=0) * 1e3
        v[[0, -1]] = 0.0
        a = np.gradient(v, axis=0) * 1e3
        slipped = False
        for k in range(1, len(q)):
            quality = -1.0
            if servo is not None and k > after:
                s = self.io.feedback()
                hand = MOTORS[self.side]
                bits = (
                    None
                    if s.switches is None
                    else s.switches[3 * self.side : 3 * self.side + 3]
                )
                q[k, hand] = servo.command(servo.last + 1, s.q[hand], bits)
                quality = servo.quality[0]
                if monitor and servo.lost():
                    if self.loss_time is None:
                        self.loss_time = self.io.tick
                    if interrupt:
                        return True
                    slipped = True
            block = (
                (q[k], v[k], a[k])
                if self.guide is None
                else self.guide.update(q[k], v[k], a[k])
            )
            if sample is not None:
                sample(self.io.feedback().q)
            self.io.send(*block, quality)
        return slipped


class Pick(Motion):
    def __init__(self, device, plan, weights, *, adapt=True, observer=None):
        super().__init__(device)
        self.loss_time = None
        self.plan = p = plan
        self.side = p.side
        self.js = JOINTS[p.side]
        self.hand = MOTORS[p.side]
        self.open = prepose(p.shape)
        self.servo = Fingers(
            weights, p.shape, self.open, adapt=adapt, observer=observer
        )
        self.height = 85.0

    def move(self, to, atleast=160, with_fingers=False):
        n = path_time(self.plan.path, self.height, to, atleast)
        heights = self.height + (to - self.height) * smooth(np.arange(n + 1) / n)
        q = support_rows(self.nominal(), n, self.js, self.plan.path(heights))
        self.height = to
        return self.stream(
            q, self.servo if with_fingers else None, monitor=with_fingers
        )

    def watch(self, ms, interrupt=False):
        return self.stream(
            support_rows(self.nominal(), ms),
            self.servo,
            monitor=True,
            interrupt=interrupt,
        )

    def ready(self):
        p = self.plan
        self.io.engage("approach", self.side, self.open)
        q = support_rows(self.nominal(), len(p.transit) - 1, self.js, p.transit)
        x = smooth(np.arange(len(q))[:, None] / min(610, len(q) - 1))
        q[:, self.hand] += x * (self.open - q[:, self.hand])
        self.stream(q)
        self.move(25.0, 400)
        if self.guide is not None:
            for _ in range(30):
                if not self.guide.unsettled():
                    return True
                self.stream(support_rows(self.nominal(), 20))
            return not self.guide.unsettled()
        return True

    def descend(self, n):
        # A bounded time change of the existing geometric path. The slow
        # reference may stop at any height. The servo always runs at 1 kHz.
        guide = self.guide
        xs = np.arange(n + 1)
        profile = 25.0 * (1.0 - smooth(xs / n))
        nominal = self.nominal()
        path = CubicSpline(xs, self.plan.path(profile))
        phase = 0.0
        rate = 1.0
        hold = 0
        guide.pause_ms = 0
        sel = guide.sel
        current = nominal.copy()
        # The grip stays open until descent has reached its endpoint.
        # At the first active grip decision we have 85 fresh encoder ticks.
        while phase < n:
            freeze = guide.unsettled()
            ramp = 1.0 / 48
            if freeze:
                hold = 24
            target = 0.0 if hold else 1.0
            if hold:
                hold -= 1
            last = rate
            rate += np.clip(target - rate, -ramp, ramp)
            phase = min(phase + rate, float(n))
            if rate < 0.999:
                guide.pause_ms += 1
            self.height = float(25.0 * (1.0 - smooth(phase / n)))
            current[self.js] = path(phase)
            velocity = np.zeros(len(NATIVE))
            acceleration = np.zeros(len(NATIVE))
            velocity[sel] = path(phase, 1) * rate * 1.0e3
            acceleration[sel] = (
                path(phase, 2) * rate**2 + path(phase, 1) * (rate - last)
            ) * 1.0e6
            self.io.send(*guide.update(current, velocity, acceleration))
            if guide.pause_ms > 550 and rate < 0.01:
                guide.aborted = True
                return False
        # An update immediately before touchdown can still put the
        # open grip on hold. Confirm convergence before closing.
        for _ in range(8):
            if not guide.unsettled():
                break
            if guide.stale or np.linalg.norm(guide.track.v[:2]) > 0.035:
                break
            guide.pause_ms += 10
            self.stream(support_rows(self.nominal(), 10))
        if guide.unsettled():
            guide.aborted = True
            return False
        self.servo.contact_phase()
        return True

    def close(self):
        n = int(np.ceil(1.15 * path_time(self.plan.path, 25.0, 0.0, 200)))
        if self.guide is not None:
            # Reserve wrist velocity for last-moment lateral corrections.
            if not self.descend(n):
                return 0.0
            self.guide.lock()
        else:
            z = 25.0 * (1.0 - smooth(np.arange(n + 1) / n))
            q = support_rows(self.nominal(), n, self.js, self.plan.path(z))
            self.stream(q, self.servo, after=n - 200)
        self.height = 0.0
        self.watch(240)
        return self.servo.confidence()

    def proof(self):
        self.move(PROOF_MM, 148, True)
        self.watch(20)
        return self.servo.confidence()

    def lift(self):
        slipped = self.move(85.0, 495, True)
        if slipped:
            return False
        self.io.engage("lifted", self.side, self.open)
        slipped |= self.watch(490, interrupt=True)
        return not slipped and self.servo.confidence() > 0.70

    def release(self, n=235):
        q = support_rows(self.nominal(), n)
        q[:, self.hand] += smooth(np.arange(n + 1)[:, None] / n) * (
            self.open - q[0, self.hand]
        )
        self.stream(q)

    def withdraw(self):
        # Preserve the same physical episode. Deposit gently after a failed
        # proof lift. If already raised, open above the table without plunging.
        if 0 < self.height <= PROOF_MM and (
            self.guide is None or not self.guide.aborted
        ):
            self.move(0.0, 150)
        if self.guide is not None:
            self.guide.lock()
        self.release()
        if self.height < 25.0:
            self.move(25.0, 230)
        if self.height < 85.0:
            self.move(85.0, 420)
        if self.guide is not None:
            self.guide.home()
        trans = self.plan.transit[::-1]
        q = support_rows(self.nominal(), len(trans) - 1, self.js, trans)
        q[:, self.hand] += smooth(np.arange(len(trans))[:, None] / len(trans)) * (
            parked()[self.hand] - q[0, self.hand]
        )
        self.stream(q)
        self.hold(200)
