"""Exact Boolean reduction of one simulated hand's local timing estimate.

1 ms ticks. Inputs are the smaller of the two pad readings, in integer mN.
This predicts support through R+20 after retracing. It cannot authorize a
command, predict a successful spin or operate a device.
"""

MODEL = "9188f7aeda751df8a58aeef548e55f2e504513edcd2315f8d77d2eb920ed2ca5"


def _accept(k, initial, previous, current, minimum):
    if minimum <= 20:
        return False
    if k <= 4:
        return True
    drop = initial - current
    if k == 5:
        if drop >= 83:
            return initial >= 268 and current >= 172 and minimum >= 171
        return minimum >= 174
    if k == 6 and initial >= 340:
        if drop >= 99:
            return minimum >= 185
        return minimum >= 210 and (drop >= 92 or previous - current >= 16)
    return False


def _valid(value):
    return type(value) is int and 0 <= value <= 20000


class Notice:
    """New instance per original release. Feed R to R+10 without skipping.

    Supply the minimum over R-24 through R, including R. The first refusal
    lasts for this release. An invalid or missing sample latches unknown.
    """

    __slots__ = ("initial", "minimum", "previous", "tick", "willing")

    def __init__(self, minimum_mn):
        self.minimum = minimum_mn
        self.tick = 0
        self.willing = True if _valid(minimum_mn) else None

    def feed(self, k, current_mn):
        if (
            self.willing is None
            or type(k) is not int
            or k != self.tick
            or k > 10
            or not _valid(current_mn)
            or (k == 0 and self.minimum > current_mn)
        ):
            self.willing = None
            return None
        if k == 0:
            self.initial = self.previous = current_mn
        self.minimum = min(self.minimum, current_mn)
        self.willing = self.willing and _accept(
            k, self.initial, self.previous, current_mn, self.minimum
        )
        self.previous = current_mn
        self.tick += 1
        return self.willing
