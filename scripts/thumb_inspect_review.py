"""Evaluate inspection requests using tactile samples and RGB only, then audit with truth."""

import sys
from pathlib import Path

import numpy as np
from thumb_attention_stats import read
from thumb_inspect_eye import Eye, pixels
from thumb_timing_data import write_csv

BASE = 5300000
SPLIT = BASE + 32
N = 96
FIRST = (600, 1, 0)
SECOND = (1700, 1, 1)
VIEWS = {
    "idle": (1700, 0, 0),
    "arm": (1700, 0, 1),
    "head": FIRST,
    "head_wait": (1700, 1, 0),
    "both": SECOND,
}


def valid(n, x0, x1, y):
    return n >= 800 and x1 - x0 >= 90 and x0 > 1 and x1 < 638


def collect(folder):
    rows = read(folder / "chain.csv")
    states = np.load(folder / "chain.npy")
    eye = Eye()
    images = []
    try:
        for row, q in zip(rows, states, strict=True):
            s = int(row["seed"])
            if row["lift"] == "0":
                continue
            for screen in (0, 1):
                for t, state in zip((600, 1710), q, strict=True):
                    n, x0, x1, y = pixels(eye.frame(state, screen, [7980, s, t]))
                    images.append(
                        {
                            "seed": s,
                            "group": row["group"],
                            "screen": screen,
                            "t": t,
                            "n": n,
                            "x0": x0,
                            "x1": x1,
                            "y": y,
                        }
                    )
    finally:
        eye.renderer.close()
    write_csv(folder / "chain_views.csv", images)


def read_pixels(row):
    return tuple(float(row[k]) for k in ("n", "x0", "x1", "y"))


def inspect(folder):
    body = {
        (int(r["seed"]), int(r["ms"]), int(r["look"]), int(r["lift"])): r
        for r in read(folder / "body.csv")
        if r["held"] == "1"
    }
    features = {
        (
            int(r["seed"]),
            int(r["screen"]),
            int(r["ms"]),
            int(r["look"]),
            int(r["lift"]),
        ): read_pixels(r)
        for r in read(folder / "views.csv")
    }
    models = {}
    for v in (FIRST, VIEWS["head_wait"], SECOND):
        x = []
        y = []
        for s in range(BASE, SPLIT):
            _, lo, hi, _ = features[s, 0, *v]
            x.append([1, lo, hi])
            y.append(float(body[s, *v]["shift_mm"]))
        models[v] = np.linalg.lstsq(x, y, rcond=None)[0]
    for s in range(SPLIT, BASE + N):
        for screen in (0, 1):
            for name in (*VIEWS, "adaptive"):
                if name == "adaptive":
                    v = FIRST
                    if body[s, *FIRST]["support"] == "1" and not valid(
                        *features[s, screen, *FIRST]
                    ):
                        v = SECOND
                else:
                    v = VIEWS[name]
                r = body[s, *v]
                z = features[s, screen, *v]
                ok = valid(*z)
                estimate = models[v] @ [1, z[1], z[2]] if ok else None
                error = abs(float(r["shift_mm"]) - estimate) if ok else None
                held = r["contact"] == "1" and float(r["drift_mm"]) <= 4
                yield {
                    "seed": s,
                    "screen": screen,
                    "policy": name,
                    "frames": 1 + int(name == "adaptive" and v == SECOND),
                    "lift": v[-1],
                    "ms": v[0],
                    "work_j": r["work_j"],
                    "held": int(held),
                    "visible": int(ok),
                    "error_mm": error,
                    "verified": int(ok and held and error <= 2),
                }


def route(pads, first, second):
    if not pads[100]:
        return "replan", 0, 100
    if not pads[600] or not pads[610]:
        return "contact", 1, 610
    if valid(*first):
        return "head", 1, 610
    if not pads[1710]:
        return "lost_support", 2, 1710
    return ("lift" if valid(*second) else "unknown"), 2, 1710


def review(folder):
    observations = {
        (r["seed"], r["group"], int(r["screen"]), int(r["t"])): read_pixels(r)
        for r in read(folder / "chain_views.csv")
    }
    for r in read(folder / "chain.csv"):
        if r["lift"] == "0":
            continue
        for screen in (0, 1):
            key = (r["seed"], r["group"], screen)
            first, second = (observations[*key, t] for t in (600, 1710))
            pads = {t: int(r[f"pad{t}"]) for t in (100, 600, 610, 1710)}
            decision, frames, t = route(pads, first, second)
            seen = decision in ("head", "lift")
            stable = int(r[f"pinch{t}"]) and float(r[f"drift{t}"]) <= 4
            within = (
                float(r[f"speed{t}"]) <= 1
                and float(r[f"range{t}"]) <= 1e-6
                and float(r[f"torque{t}"]) <= 1
                and float(r[f"depth{t}"]) < 2
            )
            passed = int(r["passed"])
            yield {
                "seed": key[0],
                "group": key[1],
                "screen": screen,
                "spin": passed,
                "decision": decision,
                "frames": frames,
                "lift": int(t == 1710),
                "ms": t,
                "seen": int(seen),
                "pinch": int(stable),
                "within": int(within),
                "complete": int(passed and seen and stable and within),
            }


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    if "--render" in sys.argv:
        collect(folder)
    write_csv(folder / "inspection.csv", list(inspect(folder)))
    write_csv(folder / "review.csv", list(review(folder)))
