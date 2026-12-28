"""A one-period gate at first grasp. Only measurements are buffered.

Both measurement windows receive packets with their original exposure times.
No policy evaluates before a window is selected. Lost fit and missing packet
are distinct, so an on-time negative camera result never triggers a wait.
"""

import numpy as np
from pass_delay import CalibratedStream
from pass_policy import FRAME, MEASURE, OBSERVE, PROBE, Stream

WAIT = FRAME
READY = 111


class DelayedInput:
    """Transport-side fault only. The policy sees delivered packets, not this queue."""

    def __init__(self, inject):
        self.inject = inject
        self.stored = None

    def receive(self, exposure, t, ends):
        if self.inject and exposure == 60:
            assert t == PROBE and self.stored is None
            self.stored = exposure, np.array(ends, dtype=float, copy=True)
            return None
        return exposure, ends

    def pop(self, t):
        if self.stored is not None and t == READY:
            packet = self.stored
            self.stored = None
            return packet


class Window:
    """Maintain overlapping 80 ms histories and run only the selected policy."""

    def __init__(self, primary, secondary):
        self.primary = primary
        self.secondary = secondary
        self.active = primary
        self.shift = 0
        self.decided = False
        self.arrivals = []
        self.exposures = []
        self.first_valid = None
        self.chosen_valid = None

    def deliver(self, exposure, now, ends):
        if now <= PROBE + WAIT:
            self.exposures.append(exposure)
            self.arrivals.append(now)
        self.active.image(exposure - self.shift, now - self.shift, ends)
        if WAIT <= now < PROBE and exposure >= WAIT - 20:
            self.secondary.image(exposure - WAIT, now - WAIT, ends)

    @staticmethod
    def flags(stream):
        return [
            bool(k in stream.frames and np.isfinite(stream.frames[k]).all())
            for k in OBSERVE
        ]

    def update(self, t, q):
        if t == PROBE:
            # Only presence of an already delivered result may affect duration.
            self.first_valid = self.flags(self.primary)
            if OBSERVE[-1] not in self.primary.frames:
                self.shift = WAIT
                self.active = self.secondary
            self.decided = True
        if WAIT <= t < PROBE:
            shadow = self.secondary.update(t - WAIT, q)
            if shadow is not None:
                raise RuntimeError("Early actuation by a measurement buffer")
        if t == PROBE + self.shift:
            self.chosen_valid = self.flags(self.active)
        return self.active.update(t - self.shift, q)

    def info(self):
        assert self.decided and self.chosen_valid is not None
        other = self.primary if self.shift else self.secondary
        assert other.agent.d is None and not other.agent.blocks
        return {
            "mode": "hold",
            "wait_ms": self.shift,
            "arrivals": self.arrivals,
            "exposures": self.exposures,
            "visible_at_80": self.first_valid,
            "selected_valid": self.chosen_valid,
            "selected_exposures": [k + self.shift for k in OBSERVE],
            "selected_encoders": (MEASURE + self.shift).tolist(),
        }


class HoldClock:
    """One experiment adapter. Time on the physical device never stops."""

    def __init__(self, ctrl, net, observer, calibration, inject=True):
        if ctrl.mode:
            raise ValueError("Only the first probe is eligible")
        secondary = (
            Stream(net, None, observer)
            if calibration is None
            else CalibratedStream(net, None, observer, *calibration)
        )
        self.transport = DelayedInput(inject)
        self.window = Window(ctrl, secondary)

    def receive(self, exposure, t, _px, ends):
        result = self.transport.receive(exposure, t, ends)
        if result is not None:
            s, measured = result
            self.window.deliver(s, t, measured)

    def before_update(self, t):
        arrived = self.transport.pop(t)
        if arrived is not None:
            s, measured = arrived
            self.window.deliver(s, t, measured)

    def update(self, t, q):
        return self.window.update(t, q)

    def info(self):
        assert self.transport.stored is None
        return self.window.info()
