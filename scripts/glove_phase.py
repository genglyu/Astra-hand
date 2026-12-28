"""Joint-level timing for reversible, preloaded grasps.

Radian poses and millisecond clocks. Only the requested action, local hand
geometry and 22 encoder positions are available at a phase transition.
"""

from time import perf_counter

import numpy as np
from glove_accuracy import minimum_jerk, pose
from glove_contact import CUT, DWELL, REOPEN
from glove_plan import Clearance, spline
from glove_rig import CLOSED
from glove_servo import RESTORE_MS
from spin import HIGH, LOW

FIST = np.deg2rad(
    [
        82.0,
        -9.0,
        30.0,
        -9.0,
        47.0,
        81.0,
        -3.0,
        94.0,
        73.0,
        81.0,
        1.0,
        94.0,
        73.0,
        81.0,
        4.0,
        94.0,
        73.0,
        4.0,
        81.0,
        6.0,
        94.0,
        73.0,
    ]
)
EXTENDED = pose(True, True)[0]
MARGIN = 520
CLOSE_MS = 1000
DIGIT = np.repeat(np.arange(5), [5, 4, 4, 4, 5])


def stroke(begin, end, waits, duration, times):
    f, s, a = minimum_jerk(np.asarray(times)[:, None] - waits, duration)
    delta = end - begin
    return begin + f * delta, s * delta, a * delta


def schedule(kind, opening):
    wait = np.zeros(22)
    duration = np.full(22, REOPEN if opening else CLOSE_MS, dtype=float)
    if opening:
        if kind == "thumb":
            wait[5:] = 240.0
        elif kind == "long":
            wait[:5] = 240.0
        elif kind != "sync":
            raise ValueError(kind)
    elif kind in ("last", "guard"):
        # Abduction and fifth metacarpal lead flexion. Fold the little finger
        # side first, delay distal flexion, then bring the thumb across.
        wait[5:] = [
            100,
            0,
            130,
            172,
            80,
            0,
            110,
            152,
            60,
            0,
            90,
            132,
            0,
            40,
            0,
            70,
            112,
        ]
        wait[:5] = [802, 840, 886, 878, 930]
        duration[:5] = 840.0
    elif kind == "first":
        wait[5:] = 802.0
        duration[:5] = 840.0
    elif kind != "sync":
        raise ValueError(kind)
    return wait, duration


class Sequence:
    support_ms = 2060

    def __init__(
        self, fist, close, release, *, shell=0, jitter_ms=0.0, rate=0.0, seed=0
    ):
        self.goal = FIST if fist else CLOSED
        self.close = close
        self.release = release
        self.stats = {}
        self.model = (
            Clearance(shell=shell)
            if release in ("plan", "clock", "recover") or close == "guard"
            else None
        )
        self.offset = np.zeros(22)
        self.correct = np.zeros(22)
        rng = np.random.default_rng(seed)
        # Independent per-axis deviations are paired across the compared paths.
        self.jitter = rng.uniform(-jitter_ms, jitter_ms, (2, 22))
        self.speed = rng.uniform(1.0 - rate, 1.0 + rate, (2, 22))

    def plan(self, measured, opening):
        begin = measured.clip(LOW, HIGH)
        end = EXTENDED if opening else self.goal
        key = "release" if opening else "grasp"
        kind = self.release if opening else self.close
        start = perf_counter()
        recover = opening and kind == "recover"
        if recover:
            begin = self.model.unload(measured)
        if opening and kind in ("plan", "clock", "recover"):
            wait = self.model.clocks(measured if recover else begin, end)
            duration = np.full(22, float(REOPEN))
        else:
            wait, duration = schedule(kind, opening)
        i = int(opening)
        wait = np.maximum(0.0, wait + self.jitter[i])
        duration = duration / self.speed[i]
        total = RESTORE_MS + MARGIN + REOPEN + DWELL if opening else CUT
        offset = RESTORE_MS if opening else 0
        self.stats[key] = {
            "wait_ms": wait.tolist(),
            "duration_ms": duration.tolist(),
            "kind": kind,
        }
        t = np.arange(total + 1) - offset
        if opening and kind in ("plan", "recover"):
            step = 40.0
            grid = np.arange(0, MARGIN + REOPEN + 160.0, step)
            base = stroke(begin, end, wait, duration, grid)[0]
            path, hist = self.model.project(base, grid, buffer=1.3 if recover else 0.65)
            if recover:
                self.stats[key]["unload_deg"] = np.rad2deg(begin - measured).tolist()
            self.stats[key].update(
                gaps_mm=hist,
                correction_deg=np.rad2deg(abs(path - base)).max(0).tolist(),
            )
            result = spline(path, step, t)
        else:
            result = stroke(begin, end, wait, duration, t)
        self.stats[key]["plan_ms"] = 1000.0 * (perf_counter() - start)
        return result

    def closing(self, measured):
        path = self.plan(measured, False)
        if self.close == "guard":
            self.nominal = path[0].copy()
        return path

    def update(self, y, i, command):
        if self.close != "guard":
            return
        if i % 12 == 0:
            # Project over a short lookahead, using only the encoders and the
            # requested increment. Preserve clearance already won on closure.
            look = min(i + 50, len(command) - 1)
            pred = y + self.nominal[look] - self.nominal[i]
            shift = np.zeros(22)
            for (a, b), (dist, g) in self.model.rows(pred, 2.0).items():
                if self.model.palm[a] or self.model.palm[b]:
                    continue
                if dist >= 1.1:
                    continue
                # The thumb is coming in last. A blocked thumb should not
                # cause a finger already in support to let go of its load.
                weight = np.ones(22)
                if self.model.thumb[a] != self.model.thumb[b]:
                    weight[5:] = 0.10
                direction = weight * g
                missing = 1.1 - dist - g @ shift
                if missing > 0.0:
                    shift += direction * missing / (g @ direction + 1.0)
            self.correct = np.clip(self.correct + 0.48 * shift, -0.145, 0.145)
        self.offset += np.clip(0.12 * (self.correct - self.offset), -0.0018, 0.0018)
        use = slice(i, i + 6)
        command[use] = (self.nominal[use] + self.offset).clip(LOW, HIGH)
        self.stats["grasp"]["avoid_deg"] = float(np.rad2deg(abs(self.offset).max()))

    def opening(self, measured):
        return self.plan(measured, True)
