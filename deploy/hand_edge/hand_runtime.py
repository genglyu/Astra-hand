"""Sensor replay of one unbroken grasp, exchange and sequence of trials.

This module needs only NumPy. Inputs are images, joint feedback, calibration,
and intents from the local planner. No object pose, handling results,
contact labels, future commands, or physics package are used for inference.
"""

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from time import perf_counter_ns
from types import SimpleNamespace

import numpy as np
from hand_stack import Fingers
from pass_policy import END, FRAME, LAG, PROBE, Release, Retention, Stream
from spin_camera import observe, read
from table_track import DELAY, INTERVAL, LOOKAHEAD, Track, region
from table_vision import locate, patches

# A closed allow-list prevents accidentally exporting new simulator channels.
INPUTS = frozenset(
    (
        "calibration",
        "grip",
        "length",
        "direction",
        "wide",
        "crop",
        "picking",
        "receiver",
        "clamp_exp",
        "clamp_rgb",
        "turn_exp",
        "turn_rgb",
        "turning",
        "brake_dq",
    )
)
FORECAST = (
    "predicted_turns",
    "min_radius",
    "min_clear",
    "brake_drift_deg",
    "readable",
    "motion_confidence",
    "low_confidence",
    "brake_contact",
    "worst_contact",
    "worst_pressure",
)


def load(folder, name):
    with np.load(folder / name, allow_pickle=False) as z:
        return dict(z)


def array_shape(config, angle):
    (k,) = np.flatnonzero(config["yaw"] == angle)
    return SimpleNamespace(**{field: a[k] for field, a in config.items()})


def frame(image, direction):
    points = read(image)[::direction]
    fit = observe(points)
    return points, fit[1][[0, -1]].copy() if fit is not None else np.full(
        (2, 2), np.nan
    )


class Timing:
    def __init__(self):
        self.t = defaultdict(list)

    def call(self, key, fn, *args):
        t = perf_counter_ns()
        val = fn(*args)
        self.t[key].append((perf_counter_ns() - t) * 1.0e-3)
        return val

    def report(self):
        return {
            k: {
                "n": len(v),
                "median_us": float(np.median(v)),
                "p99_us": float(np.quantile(v, 0.99)),
                "max_us": float(max(v)),
                "over_ms": int(np.sum(np.array(v) > 1000.0)),
            }
            for k, v in self.t.items()
        }


def track(samples, timer):
    bias = samples["calibration"]
    start = locate(timer.call("overhead_rgb", patches, samples["wide"]), 0)
    if start is None:
        raise ValueError("No stable proposal")
    if np.any(bias):
        p = patches(samples["wide"])
        p[:, :2] += bias
        start = locate(p, 0)
    session = Track(start)
    states = []
    queue = {}
    windows = []
    for t in range(DELAY, int(samples["length"]), 8):
        if (t - DELAY) % INTERVAL == 0:
            w = region(session.extrapolate(t).pose)
            image = samples["crop"][len(windows)]
            px = timer.call("window_rgb", patches, image, w)
            px[:, :2] += bias
            queue[t + DELAY] = px
            windows.append(w)
        if t in queue:
            session.accept(t - DELAY, queue.pop(t), t)
        x = session.extrapolate(t, LOOKAHEAD)
        states.append([x.age, x.coast, *session.state, *session.v])
    return np.array(states), np.array(windows)


def pickup(net, geometry, samples, timer):
    shape = array_shape(geometry, samples["grip"])
    controller = Fingers(net, shape, shape.pre + shape.sag)
    controller.contact_phase()
    u = []
    prob = []
    for t, q in enumerate(samples["picking"], start=200):
        u.append(timer.call("finger_update", controller.command, t, q))
        prob.append(controller.quality[0])
    return np.array(u), np.array(prob)


def handoff(cal, samples, timer):
    gate = Release(cal["firm"], cal["center"], cal["normal"])
    j = 0
    times = samples["clamp_exp"]
    direction = int(samples["direction"])
    for i, q in enumerate(samples["receiver"]):
        if j < len(times) and times[j] + LAG <= i:
            pts, _ = timer.call("near_rgb", frame, samples["clamp_rgb"][j], direction)
            gate.see(times[j], pts)
            j += 1
        ready = timer.call("release_gate", gate.update, i, q)
        if i >= 200 and ready:
            return i
    return -1


def rotate(net, cal, observer, samples, timer):
    direction = int(samples["direction"])
    angles = samples["turning"]
    attempts, remainder = divmod(len(angles) - PROBE, END)
    if remainder or not 1 <= attempts <= 3:
        raise ValueError("Expected one to three complete rotations")
    if samples["brake_dq"].shape != (attempts, 40, 22):
        raise ValueError("Missing final encoder speeds")
    q_index = j = 0
    times = samples["turn_exp"]
    u = []
    d = []
    memory = None
    decisions = []
    for k in range(attempts):
        monitor = Retention()
        ctrl = Stream(net, memory, observer)
        for t in range(PROBE if k else 0, PROBE + END):
            if j < len(times) and times[j] + LAG <= q_index:
                if times[j] + LAG != q_index or times[j] != j * FRAME - LAG:
                    raise ValueError("Invalid close camera timestamp")
                _, ends = timer.call(
                    "near_rgb", frame, samples["turn_rgb"][j], direction
                )
                ctrl.image(t - LAG, t, ends)
                j += 1
            if t >= PROBE + END - 40:
                # Previous request is produced by this replay. The recorded
                # test windows have no firmware clipping during this hold.
                dq = samples["brake_dq"][k, t - (PROBE + END - 40)]
                monitor.observe(u[-1], angles[q_index], dq)
            action = timer.call("turn_update", ctrl.update, t, angles[q_index])
            if t >= PROBE and (t - PROBE) % 20 == 0:
                timer.t["turn_decision"].append(timer.t["turn_update"][-1])
            u.append(cal["probe"] if action is None else action)
            q_index += 1
        d.append(np.stack([ctrl.start, ctrl.estimate]))
        memory = ctrl.estimate.copy()
        status = monitor.report()
        forecast = timer.call("stop_decision", ctrl.horizon.report)
        decisions.append(
            [
                *[forecast[name] for name in FORECAST],
                *status["brake_load_mrad"],
                status["brake_speed"],
                status["retained"],
                forecast["approved"] and status["retained"],
            ]
        )
    if j != len(times):
        raise ValueError("Unexpected exposure count")
    return np.array(u), np.array(d), np.array(decisions)


def compute(bundle, samples, timer):
    if set(samples) != INPUTS:
        raise ValueError("Unexpected or missing sensor channels")
    if samples["direction"] not in (-1, 1):
        raise ValueError("Invalid shaft direction")
    state, windows = track(samples, timer)
    u, p = pickup(bundle["pinch"], bundle["geometry"], samples, timer)
    allow = handoff(bundle["cal"], samples, timer)
    if allow < 0:
        raise ValueError("Exchange denied")
    v, d, decisions = rotate(
        bundle["actor"], bundle["cal"], bundle["observer"], samples, timer
    )
    return {
        "table": state,
        "windows": windows,
        "pick": u,
        "confidence": p,
        "permission": np.array(allow),
        "turn": v,
        "estimates": d,
        "decisions": decisions,
    }


def bundle(folder):
    return {
        k: load(folder, k + ".npz")
        for k in ("pinch", "actor", "cal", "geometry", "observer")
    }


def verify(folder, rounds=1):
    if rounds < 1:
        raise ValueError("Repeat must be positive")
    expected_files = json.loads((folder / "contract.json").read_text())["sha256"]
    actual_files = {p.name for p in folder.iterdir() if p.suffix in {".py", ".npz"}}
    if set(expected_files) != actual_files:
        raise ValueError("Incomplete or unexpected replay files")
    for name, digest in expected_files.items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch: {name}")
    package = bundle(folder)
    cases = []
    timer = Timing()
    for path in sorted(folder.glob("sensors_*.npz")):
        inputs = load(folder, path.name)
        for i in range(rounds):
            out = compute(package, inputs, timer)
            if i == 0:
                # Read the separate reference only after computing the outputs.
                expected = load(folder, path.name.replace("sensors_", "expected_"))
            if set(out) != set(expected):
                raise ValueError("Missing or unexpected outputs")
            for k, a in out.items():
                np.testing.assert_allclose(
                    a,
                    expected[k],
                    atol=1.0e-5 if k == "decisions" else 1.0e-10,
                    rtol=0.0,
                    equal_nan=False,
                    err_msg=k,
                )
        cases.append(
            {
                "sensor_file": path.name,
                "servo_samples": len(out["table"]),
                "close_ms": len(out["pick"]),
                "permission_ms": int(out["permission"]),
                "turn_ms": len(out["turn"]),
                "attempts": len(out["estimates"]),
                "retained": out["decisions"][:, -2].astype(bool).tolist(),
                "may_stop": out["decisions"][:, -1].astype(bool).tolist(),
                "max_error": {
                    k: float(np.nanmax(np.abs(a - expected[k]))) for k, a in out.items()
                },
            }
        )
    if not cases:
        raise FileNotFoundError("No recorded sensors")
    return {"cases": cases, "repeat": rounds, "timing": timer.report()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--save", type=Path)
    a = ap.parse_args()
    report = verify(a.folder, a.repeat)
    if "mujoco" in sys.modules or "torch" in sys.modules:
        raise RuntimeError("Simulation or training dependency loaded")
    body = json.dumps(report, allow_nan=False, indent=2)
    if a.save:
        a.save.write_text(body + "\n")
    print(body)
