"""Independent built-in joint springs. Test tracking and inter-digit motion.

An isolated 1 degree pulse is paired with a zero pulse, using identical
sample noise, lag and initial state. Both the raw and paired idle-digit
movement are reported so that sensor jitter cannot hide motion.
"""

import argparse
from dataclasses import replace
from multiprocessing import get_context
from time import monotonic

import numpy as np
from glove_accuracy import Case, minimum_jerk, pose, simulate
from glove_hysteresis import Spiral
from glove_model import write_json
from glove_phase import DIGIT
from glove_precision import compile_rows, protocol
from glove_preload import PRE
from glove_servo import (
    ADAPTIVE,
    BALANCED,
    CAPPED,
    DAMPED,
    INDEPENDENT,
    PREDICT,
    SPIRAL,
    TORSION,
)

OUT = PRE / "torsion"
BEFORE = 1200
MOVE = 200
AFTER = 950


def pulse(j, sign=1.0):
    x = pose(False, True)[0]
    delta = np.zeros(22)
    delta[j] = np.deg2rad(sign)
    n = BEFORE + MOVE + AFTER
    t = np.arange(n + 1)[:, None] - BEFORE
    p, v, a = minimum_jerk(t, MOVE)
    return (
        x + delta * p,
        delta * v,
        delta * a,
        [{"name": "isolate", "start": BEFORE, "end": BEFORE + MOVE, "stop": n}],
    )


def measure_pair(a, b, j, sign):
    idx = np.arange(22)
    finger = DIGIT[j]
    same = (DIGIT == finger) & (idx != j)
    other = DIGIT != finger
    # Include up to 7 ms of look-ahead even on a zero-delay bus.
    start = BEFORE - 8
    q = np.rad2deg(a["q"][start:])
    steady = np.rad2deg(b["q"][start:])
    assert np.array_equal(q[0], steady[0])
    delta = q - steady
    raw = q - q[:1]
    return {
        "axis": int(j),
        "digit": int(finger),
        "sign": sign,
        "amplitude_deg": float(sign * delta[-250:, j].mean()),
        "raw_amplitude_deg": float(sign * raw[-250:, j].mean()),
        "adjacent_raw_deg": float(abs(raw[:, other]).max()),
        "adjacent_paired_deg": float(abs(delta[:, other]).max()),
        "same_finger_paired_deg": float(abs(delta[:, same]).max()),
        "other_feed_change_Nm": float(
            abs(a["torque"][start:, other] - b["torque"][start:, other]).max()
        ),
        "max_shift_per_joint_deg": abs(delta).max(0).tolist(),
    }


def one(task):
    dest, name, c, mode, j, sign, damp, save, stable, spiral = task
    gains = (ADAPTIVE, TORSION, INDEPENDENT, SPIRAL, DAMPED, PREDICT, CAPPED, BALANCED)[
        stable
    ]
    if stable:
        c = replace(c, estimate_ms=6 if stable >= 2 else 4)
    path = pulse(j, sign) if j is not None else None
    info, a = simulate(c, mode, gains, damper=damp, trajectory=path, spiral=spiral)
    if j is not None:
        quiet, b = simulate(
            c, mode, gains, damper=damp, trajectory=pulse(j, 0.0), spiral=spiral
        )
        assert quiet["depth_mm"] == 0
        info["isolation"] = measure_pair(a, b, j, sign)
        a["idle"] = b["q"]
    if save:
        np.savez_compressed(dest / (name + ".npz"), **a)
    return name, info


def jobs(o):
    if o.phase == "isolate":
        for i, (_, c, _, _) in enumerate(protocol(o.n, o.seed, "short")):
            for j in range(22):
                yield (
                    f"{i:03}_{j:02}",
                    c,
                    "drive",
                    j,
                    float(1 if i % 2 == 0 else -1),
                    i == 0 and j in (9, 11),
                )
    elif o.phase == "dwell":
        for name, c in (
            ("hold", Case(end="hold", duration=100, dwell=15000)),
            ("repeat", Case(end="edge", cycles=12)),
        ):
            yield name, c, "drive", None, 0.0, True
    else:
        phase = "short" if o.phase == "work" else o.phase
        for i, (label, c, mode, save) in enumerate(protocol(o.n, o.seed, phase)):
            if phase == "edge" and mode != "local":
                continue
            modes = {
                "edge": ("position", "local", "drive"),
                "short": ("local", "drive"),
            }.get(phase, ("drive",))
            for interface in modes:
                yield (
                    label.rsplit("_", 1)[0] + "_" + interface,
                    c,
                    interface,
                    None,
                    0.0,
                    save and i < 5,
                )


def main(o):
    dest = OUT / o.run / o.phase
    dest.mkdir(exist_ok=True, parents=True)
    versions = (o.stable, o.reserve, o.margin, o.split, o.project, o.cap, o.balanced)
    design = max(
        (i for i, enabled in enumerate(versions, start=1) if enabled), default=0
    )
    config = Spiral(o.spiral) if o.spiral else None
    if o.sizing:
        if not config:
            raise ValueError("Per-axis sizes require --spiral")
        from pathlib import Path

        from glove_balance import absolute

        config = replace(config, ratios=absolute(Path(o.sizing)))
    tasks = [
        (
            dest,
            *t[:-1],
            o.damper,
            t[-1],
            design,
            config,
        )
        for t in jobs(o)
    ]
    start = monotonic()
    data = {}
    with get_context("spawn").Pool(o.jobs) as pool:
        for key, row in pool.imap_unordered(one, tasks):
            data[key] = row
            if len(data) % 32 == 0 or len(data) == len(tasks):
                print(
                    o.phase,
                    len(data),
                    len(tasks),
                    round(monotonic() - start, 2),
                    flush=True,
                )
    data = dict(sorted(data.items()))
    scores = compile_rows(data)
    for k, result in scores.items():
        print(
            k,
            result["n"],
            result["quiet"],
            result["pass"],
            *[
                round(result[t]["worst"], 5)
                for t in (
                    "movement_rms_deg",
                    "worst_tail_abs_deg",
                    "worst_tail_pp_deg",
                    "peak_amp_deg",
                )
            ],
        )
    if o.phase == "isolate":
        z = [r["isolation"] for r in data.values()]
        keys = (
            "amplitude_deg",
            "raw_amplitude_deg",
            "adjacent_raw_deg",
            "adjacent_paired_deg",
            "same_finger_paired_deg",
            "other_feed_change_Nm",
        )
        scores["pulse"] = {
            k: np.percentile([v[k] for v in z], [0, 50, 95, 100]).tolist() for k in keys
        }
        print(scores["pulse"])
    write_json(dest / "metrics.json", data)
    write_json(dest / "summary.json", scores)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "phase", choices=["isolate", "work", "edge", "delay", "challenge", "dwell"]
    )
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--seed", type=int, default=28126943)
    p.add_argument("--n", type=int, default=12)
    p.add_argument("--run", default="dry")
    p.add_argument("--stable", action="store_true")
    p.add_argument("--reserve", action="store_true")
    p.add_argument("--balanced", action="store_true")
    p.add_argument("--cap", action="store_true")
    p.add_argument("--project", action="store_true")
    p.add_argument("--split", action="store_true")
    p.add_argument("--margin", action="store_true")
    p.add_argument("--damper", type=float, default=0.0)
    p.add_argument("--spiral", choices=("linear", "elastic", "memory"))
    p.add_argument("--sizing", help="Apply frozen independent Wave spring strengths")
    main(p.parse_args())
