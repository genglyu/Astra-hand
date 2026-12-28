"""Replay a free-running camera with different exposure periods and queue delays.

The same nominal trajectory is used for every clock. This is an observation
audit, not a re-simulation of an actuator responding after a missed deadline.
"""

import argparse
import json
from functools import cache, lru_cache

import numpy as np
from magic_coin import model
from magic_model import OUT
from wrist_peek import LOW_NAME
from wrist_profile import LOW
from wrist_review import DEADLINES, GOALS, TIMES, clock, detect, pair
from wrist_sensor import Reader

NAME = "wrist_timing"
PHASES = 120
FREQUENCIES = (15, 24, 30, 50, 60, 90, 120)
DELAYS = (12, 25, 32, 38, 45)
STAMPS = tuple(t + delta for t in TIMES for delta in range(-19, 20))


def capture(q, stride):
    eye = Reader(model(True, wrist=True, low=True))
    try:
        for t in STAMPS:
            yield eye.read(q[t * stride])
    finally:
        eye.close()


def schedule(hz, phase, latency):
    # Choose the nearest frame available by each stage's fixed deadline.
    # All source times are in the camera's own sampling grid before rounding.
    out = []
    interval = 1000.0 / hz
    for t, d in zip(TIMES, DEADLINES, strict=True):
        base = int(t / interval - phase)
        times = [(n, (n + phase) * interval) for n in range(base - 3, base + 5)]
        ok = [(n, a) for n, a in times if abs(a - t) <= 18.0 and a + latency <= d]
        if not ok:
            return []
        n, a = min(ok, key=lambda p: (abs(p[1] - t), p[1]))
        out.append({"capture_ms": a, "seq": n, "ready_ms": a + latency})
    return out


def evaluate(images, truth):
    @lru_cache(maxsize=24)
    def blurred(t):
        # Three samples across 2 ms, integrated with trapezoid weights.
        v = (
            images[t - 1].astype(np.uint16)
            + images[t].astype(np.uint16) * 2
            + images[t + 1]
        )
        return np.rint(0.25 * v).astype(np.uint8)

    @cache
    def at(t):
        return detect(blurred(t), LOW)

    @cache
    def unique(i, j):
        return not np.array_equal(blurred(i), blurred(j))

    rows = []
    for hz in FREQUENCIES:
        for lag in DELAYS:
            timing = 0
            passed = 0
            used = set()
            for i in range(PHASES):
                records = schedule(hz, (i + 0.5) / PHASES, lag)
                if clock(records):
                    continue
                timing += 1
                ms = [round(v["capture_ms"]) for v in records]
                obs = [at(t) for t in ms]
                if not all(unique(t, u) for j, t in enumerate(ms) for u in ms[:j]):
                    continue
                if not all(
                    pair(obs[j], obs[j + 1], goal)
                    for j, goal in zip((0, 2, 4), GOALS, strict=True)
                ):
                    continue
                passed += 1
                used.update(ms)
            errors = [
                np.linalg.norm(np.subtract(at(t)["center_mm"], truth[t]))
                for t in sorted(used)
            ]
            rows.append(
                {
                    "fps": hz,
                    "latency_ms": lag,
                    "within_clock": timing,
                    "all_pairs": passed,
                    "max_3d_mm": float(max(errors)) if errors else None,
                }
            )
    return {
        "origin": "clock replay of one simulation",
        "mount": LOW.tolist(),
        "phases_per_cell": PHASES,
        "sample_interval_ms": 1,
        "exposure_ms": 2,
        "results": rows,
    }


def record(check=False, photos=False):
    dest = OUT / (NAME + ".npz")
    with np.load(OUT / (LOW_NAME + ".npz")) as z:
        q = z["qpos"]
        stride = round(0.001 / float(z["dt"]))
        truth = z["local_mm"][::stride]
        originals = {t: z["wrist_" + str(t)] for t in TIMES}
    if check:
        with np.load(dest) as src:
            np.testing.assert_array_equal(src["ms"], STAMPS)
            rgb = src["images"]
        if photos:
            for im, ref in zip(capture(q, stride), rgb, strict=True):
                np.testing.assert_array_equal(im, ref)
    else:
        rgb = np.stack(list(capture(q, stride)))
        np.savez_compressed(dest, ms=STAMPS, images=rgb)
    frames = dict(zip(STAMPS, rgb, strict=True))
    for t, im in originals.items():
        np.testing.assert_array_equal(frames[t], im)
    data = evaluate(frames, truth)
    for hz in FREQUENCIES:
        print(
            hz,
            [
                (r["latency_ms"], r["within_clock"], r["all_pairs"])
                for r in data["results"]
                if r["fps"] == hz
            ],
        )
    if check:
        assert data == json.loads(dest.with_suffix(".json").read_text())
    else:
        dest.with_suffix(".json").write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--photos", action="store_true")
    record(**vars(p.parse_args()))
