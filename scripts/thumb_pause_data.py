"""Collect paired physical branches. Simulator truth is for grading only."""

import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import hand
import mujoco as mj
import numpy as np
from thumb_pause import BASE, DECIDE, PHOTO, plan
from thumb_timing_data import MODES, visual, write_csv
from thumb_timing_servo import Servo
from thumb_trials import trial

SHIFTS = (0, -0.7, 0.7)
LAGS = (40, 80, 120, 180, 300, 480)
N = 2000


@lru_cache
def expected(sub):
    z = plan(False, 40)
    return (
        trial(("refined", "still", 0, sub, -1), True, targets=z)[1]["q"][
            : (DECIDE + 1) * sub : sub, :22
        ]
        * 1e6
    )


class Local(Servo):
    sense_until = 900

    def __init__(self, seed, mode, sub, stress):
        super().__init__(seed, mode, n=N)
        self.stress = stress
        self.seed = seed
        self.ref = expected(sub)
        self.jitter = np.random.default_rng([9182, seed]).normal(0, 0.0015, (N, 3))
        self.pad = np.zeros((N, 3))
        self.wrench = np.zeros(6)

    def __call__(self, t, m, d):
        if t == 0:
            if self.stress:
                d.qpos[:13] += np.random.default_rng([71, self.seed]).uniform(
                    -0.0002, 0.0002, 13
                )
            self.bodies = {}
            for i in range(m.nbody):
                for j, name in enumerate(("thumb_DP", "index", "middle")):
                    if name in m.body(i).name:
                        self.bodies[i] = j
        super().__call__(t, m, d)
        if t <= DECIDE:
            self.residual = self.encoder[: t + 1] - self.ref[: t + 1]
            self.trim = np.clip(self.residual[-12:].mean(0), -1000, 1000)
        m.actuator_biasprm[:, 0] += self.kp * self.trim * 1e-6
        if t <= self.sense_until:
            pad = self.jitter[t].copy()
            for i, c in enumerate(d.contact):
                if c.efc_address < 0:
                    continue
                mj.mj_contactForce(m, d, i, self.wrench)
                for body in m.geom_bodyid[c.geom]:
                    if body in self.bodies:
                        pad[self.bodies[body]] += self.wrench[0]
            self.pad[t] = np.round(np.clip(pad, 0, 20), 3)

    def early(self, eta):
        p = self.pad[1 : DECIDE + 1, 0]
        return np.r_[
            eta,
            p.max(),
            p.argmax(),
            p[-5:].mean(),
            np.abs(self.trim[:13]).mean(),
            np.abs(self.residual[0, :13]).max(),
        ]


def cases(split, sub):
    if split == "shared":
        for i in range(40):
            for j, (lo, hi) in enumerate(((30, 90), (90, 180), (180, 551))):
                seed = 6140000 + 3 * i + j
                rng = np.random.default_rng([seed, 174])
                delay = int(rng.integers(lo, hi))
                eta = max(10, delay + int(rng.normal(0, 25)))
                yield (
                    seed,
                    ("draft", "mix")[i % 2],
                    MODES[(i // 2) % 4],
                    sub,
                    delay,
                    eta,
                )
        return
    base, n = {
        "pilot": (6100000, 4),
        "train": (6110000, 48),
        "test": (6120000, 32),
        "extra": (6130000, 16),
    }[split]
    for i in range(n):
        for j, delay in enumerate(
            LAGS if split != "extra" else (65, 100, 150, 240, 390, 550)
        ):
            seed = base + 6 * i + j
            eta = max(10, delay + int(np.random.default_rng([seed, 174]).normal(0, 25)))
            yield seed, ("draft", "mix")[i % 2], MODES[(i // 2) % 4], sub, delay, eta


def simulate(case, hold, shift):
    seed, group, mode, sub, delay, _eta = case
    sensor = Local(seed, mode, sub, group == "mix")
    z = plan(hold, delay, shift)
    launch = len(z) - 1040
    sides = np.zeros((len(z) * sub, 2))
    row, t = trial(
        ("refined", group, seed, sub, -1),
        True,
        targets=z,
        servo=sensor,
        prefix_ms=launch - 110,
        sides=sides,
    )
    return grade(case, hold, shift, row, t, sensor, sides), t, sensor, sides


def grade(case, hold, shift, row, t, sensor, sides):
    seed, group, mode, sub, delay, eta = case
    launch = len(t["ctrl"]) - 1040
    photo = PHOTO if hold else DECIDE
    reply = photo + delay
    q = t["q"][::sub]
    clamped = 0
    span = 0.0
    min_force = 0.0
    if hold:
        window = sides[photo * sub : reply * sub]
        min_force = window.min()
        span = (
            np.linalg.norm(np.ptp(t["q"][photo * sub : reply * sub + 1, 22:25], axis=0))
            * 1000
        )
        clamped = int(min_force > 0.005 and span < 1)
    error = abs(q[launch, :13] - BASE[0, :13]).max() * 1000
    tilt = np.degrees(np.arccos(np.clip(hand.axis(q[launch, 25:])[0], -1, 1)))
    dist = np.linalg.norm(q[launch, 22:25] * 1000 - [70.19, 15.37, 135.095])
    restored = int(
        error < 25
        and dist < 2
        and tilt < 3
        and t["load"][launch * sub - 5 * sub : launch * sub, 0].min() > 0.005
        and sides[(launch - 5) * sub : launch * sub].max() < 0.005
    )
    contact_ok = int(not hold or sensor.pad[photo : reply + 1, 1:].min() > 0.02)
    ready = int(
        sensor.pad[launch - 4 : launch + 1, 0].min() > 0.05
        and sensor.pad[launch - 4 : launch + 1, 1:].max() < 0.02
    )
    ok = int(
        row["passed"] and restored and (not hold or clamped) and contact_ok and ready
    )
    result = dict(
        seed=seed,
        group=group,
        mode=mode,
        sub=sub,
        delay=delay,
        eta=eta,
        hold=int(hold),
        shift=shift,
        photo=photo,
        reply=reply,
        launch=launch,
        min_n=min_force,
        span_mm=span,
        clamped=clamped,
        error_mrad=error,
        tilt_deg=tilt,
        dist_mm=dist,
        restored=restored,
        contact_ok=contact_ok,
        ready=ready,
        ok=ok,
        **{
            k: row[k]
            for k in (
                "passed",
                "safe",
                "turn",
                "solo",
                "stable",
                "bounds",
                "degrees",
                "coast_deg",
                "depth_mm",
                "speed_ratio",
            )
        },
    )
    return result


def pair(job):
    case, hold = job
    rows = []
    for shift in SHIFTS:
        r, t, sensor, _ = simulate(case, hold, shift)
        if not rows:
            photo = t["q"][r["photo"] * r["sub"]]
            prefix = t["q"][: r["launch"] * r["sub"] + 1]
        else:
            np.testing.assert_array_equal(prefix, t["q"][: len(prefix)])
        rows.append(r)
    return rows, sensor.early(case[-1]), photo


def observe(job):
    q, seed = job
    return visual(q, seed + 11000000)


def collect(folder, split, sub):
    folder.mkdir(exist_ok=True, parents=True)
    items = list(cases(split, sub))
    with ProcessPoolExecutor(15) as pool:
        pairs = list(pool.map(pair, [(c, b) for c in items for b in (False, True)]))
    rows, x, q = zip(*pairs)
    tag = f"{split}_{sub}"
    write_csv(folder / f"{tag}.csv", [r for block in rows for r in block])
    np.testing.assert_array_equal(x[::2], x[1::2])
    with ProcessPoolExecutor(3) as pool:
        pixels = list(
            pool.map(
                observe,
                [
                    (v, c[0])
                    for v, c in zip(
                        q, [c for c in items for _ in range(2)], strict=True
                    )
                ],
            )
        )
    np.savez(
        folder / f"{tag}.npz",
        early=x[::2],
        rgb=np.array(pixels, float).reshape(-1, 2, 4),
    )


if __name__ == "__main__":
    for split in sys.argv[2:]:
        for sub in (1, 2):
            collect(Path(sys.argv[1]), split, sub)
