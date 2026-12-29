"""Identify irreversible violations *before* the shared command prefix ends."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from thumb_timing import DECISION
from thumb_timing_data import SCALE, cases, targets, write_csv
from thumb_timing_servo import Servo
from thumb_trials import trial


def before(case):
    g, s, b, mode = case
    servo = Servo(s, mode)
    r, t = trial(
        ("refined", g, s, b, -1), True, targets=targets(1) / SCALE, servo=servo
    )
    coast = slice(180 * b, DECISION * b)
    delta = t["q"][coast, 22:25] - t["pivot"][coast]
    offset = np.linalg.norm(delta[:, :2], axis=1).max() * 1e3
    other = t["load"][coast, 1:].sum(axis=1).max()
    early = int(
        (r["loss_ms"] is not None and r["loss_ms"] <= DECISION)
        or offset >= 20
        or other >= 0.005
    )
    err = servo.encoder[:DECISION] * 1e-6 - t["q"][: DECISION * b : b, :22]
    return {
        "group": g,
        "seed": s,
        "substeps": b,
        "mode": mode,
        "failed_before_catch": early,
        "offset_mm": round(offset, 6),
        "other_n": round(other, 6),
        "deg370": round(t["rotation"][DECISION * b], 6),
        "rms_urad": round(np.sqrt(np.mean(err**2)) * 1e6, 4),
        "check1": r["passed"],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("file", type=Path)
    p.add_argument("--jobs", type=int, default=10)
    args = p.parse_args()
    with ProcessPoolExecutor(args.jobs) as pool:
        write_csv(args.file, list(pool.map(before, cases("test"))))
