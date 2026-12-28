"""Passive, sign-only supplement after an inconclusive first grasp.

The primary observer and controller are unchanged. The caller supplies the
current actor estimate after its update, with individual exposure timestamps.
No union of old and new estimates is sent to the actuator.
"""

from collections import deque

import numpy as np
from confidence import current
from observer import STEP, STEPS
from turn_sense import CAMERA, LAG, REVISE

REVISION = REVISE * STEP
# pen_response.FRAMES uses the -20 exposure as the controller's image zero.
RESPONSE_EXPOSURES = (
    -20,
    60,
    100,
    140,
    180,
    220,
    260,
    300,
    340,
    380,
    420,
    460,
    580,
    620,
    660,
    700,
)
CUTOFF = 6.0


class Supplement:
    """One observer per round. Repeat rounds never inherit a candidate."""

    def __init__(self, *, repeat, probe_valid):
        self.repeat = bool(repeat)
        if not 0 <= probe_valid <= 3:
            raise ValueError("Expected zero to three usable probe images")
        self.probe_valid = int(probe_valid)
        self.index = 0
        self.weak = False
        self.revision_count = 0
        self.reason = "repeat" if self.repeat else "waiting"
        self.candidate = 0
        self.ever_armed = False
        self.evidence = deque(maxlen=3)
        self.longest = 0
        self.trigger = None
        self.proof = None
        self.revoked = None
        self.restarts = 0

    def revoke(self, t, reason):
        self.candidate = 0
        self.reason = reason
        self.revoked = t
        self.evidence.clear()

    def update(
        self,
        t,
        q,
        prior,
        *,
        exposure,
        finite,
        valid,
        support,
        reliable,
        sensor_sign,
        actor_offset,
    ):
        """A 20 ms clock with an expected image every other tick.

        'finite' is an original two-endpoint fit. 'valid' adds the frozen
        observer's geometry gate. The two flags refer to this exposure only.
        """
        if self.index >= STEPS or t != self.index * STEP:
            raise ValueError("Nonsequential sensor clock")
        if (
            sensor_sign not in (-1, 0, 1)
            or not np.isfinite([actor_offset, support]).all()
        ):
            raise ValueError("Invalid sensor output")
        for a in (q, prior):
            if np.shape(a) != (22,) or not np.isfinite(a).all():
                raise ValueError("Incomplete encoder or command history")
        self.index += 1
        if self.repeat:
            return 0
        if t == 0:
            self.weak = self.probe_valid < 2 or abs(actor_offset) < 2
            if not self.weak:
                self.reason = "eligible_initial"
        if not self.weak:
            return 0
        photo = t % CAMERA == 0
        on_time = bool(photo and exposure == t - LAG)
        if t <= REVISION:
            self.revision_count += int(
                on_time and finite and exposure in RESPONSE_EXPOSURES
            )
        if t < REVISION:
            return 0
        if t == REVISION:
            if self.revision_count < 5:
                self.reason = "too_few_inputs"
            elif abs(actor_offset) < CUTOFF:
                self.reason = "small_revision"
            elif not reliable:
                self.reason = "uncertain_revision"
            elif sensor_sign * actor_offset < 0:
                self.reason = "opposed_revision"
            else:
                self.candidate = 1 if actor_offset > 0 else -1
                self.ever_armed = True
                self.reason = "unconfirmed"
            return 0
        if not self.candidate:
            return 0
        if support <= 0.90:
            self.revoke(t, "lost_support")
            return 0
        if reliable and sensor_sign * self.candidate < 0:
            self.revoke(t, "opposite")
            return 0
        agrees = reliable and sensor_sign == self.candidate
        if photo:
            if on_time and finite and valid and exposure > REVISION and agrees:
                self.evidence.append(int(exposure))
                self.longest = max(self.longest, len(self.evidence))
            else:
                self.restarts += int(bool(self.evidence))
                self.evidence.clear()
        if not agrees or len(self.evidence) < 3:
            return 0
        if self.trigger is None:
            self.trigger = int(t)
            self.proof = tuple(self.evidence)
            self.reason = "triggered"
        return self.candidate


def supplement(packets, base):
    """Run chronologically. Only completed, stored streams may reach here."""
    provisional = np.zeros_like(base.report)
    reliable = current(base.y)
    traces = []
    for j, p in enumerate(packets):
        rule = Supplement(repeat=p.repeat, probe_valid=p.spin.event["probe_valid"])
        actor = p.actor
        raw = np.isfinite(p.images).all(1)
        for i in range(STEPS):
            t = i * STEP
            provisional[j, i] = rule.update(
                t,
                p.enc[i],
                p.prior[i],
                exposure=t - LAG if t % CAMERA == 0 else None,
                finite=t % CAMERA == 0 and raw[i // 2],
                valid=base.y["valid"][j, i],
                support=base.y["flags"][j, i, 0],
                reliable=reliable[j, i],
                sensor_sign=base.sign[j, i],
                actor_offset=actor[i, 1],
            )
        traces.append(rule)
    augmented = np.where(base.report != 0, base.report, provisional)
    assert np.array_equal(augmented[base.report != 0], base.report[base.report != 0])
    return augmented, provisional, traces
