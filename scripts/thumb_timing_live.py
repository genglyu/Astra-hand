"""Closed-loop evaluation with a single camera budget and Weftlark 0.2 writes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from thumb_attention_trials import Driver, assess, camera
from thumb_once_camera import exposure
from thumb_timing import Timed
from thumb_timing_data import cases, targets, write_csv
from thumb_timing_servo import Servo
from thumb_trials import trial


class Live(Driver):
    @staticmethod
    def skill(name):
        if name == "C":
            return Driver.skill(name)
        return Timed(force={"timed": None, "fixed350": 350, "blind": -1}[name])

    def __init__(self, seed, mode, name):
        super().__init__(seed, {"outer": "C", "outer_timed": "timed"}.get(name, name))
        self.servo = Servo(seed, mode, inner=name not in ("outer", "outer_timed"))
        self.shot = -1

    def __call__(self, t, q):
        enc = self.servo.encoder[t]
        if self.local.sample(t, enc):
            if self.frames:
                raise RuntimeError("camera budget")
            self.shot = t
            self.frames += 1
            self.image = exposure(camera(), q, self.seed)
        image = self.image if self.frames and t == self.shot + 10 else None
        action = self.local.update(t, image)
        return self.dispatch(t, enc, targets(action)[t])


def run(case, name):
    g, s, b, mode = case
    driver = Live(s, mode, name)
    result = trial(("refined", g, s, b, -1), driver=driver, servo=driver.servo)
    r = assess(driver, result)
    return {
        **r,
        "policy": name,
        "mode": mode,
        "action": driver.local.action,
        "shot": driver.shot,
        "frames": driver.frames,
    }


def batch(case):
    return [run(case, name) for name in ("timed", "fixed350", "blind", "outer")]


def control(case):
    return [run(case, name) for name in ("C", "outer_timed")]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("file", type=Path)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--controls", action="store_true")
    args = p.parse_args()
    results = []
    with ProcessPoolExecutor(args.jobs) as pool:
        for i, rows in enumerate(
            pool.map(control if args.controls else batch, cases("test"))
        ):
            results.extend(rows)
            if i % 100 == 0:
                print(i, flush=True)
    write_csv(args.file, results)
