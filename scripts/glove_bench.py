"""Synthetic torque bench with asymmetric curves, unknown slip and held-out reversals.

The estimator only opens the CSV. Its coefficients, model class and test
entries are independent of the function generating the physical elements.
"""

import argparse
import csv
from dataclasses import replace
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from glove_accuracy import minimum_jerk, simulate
from glove_control import Glove
from glove_hysteresis import BAND, END, FLEX, SPAN, nominal
from glove_identify import FIELDS, GRID, KINDS, identify, read
from glove_isolation import OUT
from glove_model import write_json
from glove_precision import protocol, reduce
from glove_servo import BALANCED
from glove_torsion import ASSISTED, REST, TAU, D, K
from spin import HIGH, LOW

DEFAULT = OUT / "bench"
METHODS = ("nominal", *KINDS)
DT = 0.004


def unknown(seed):
    """A different population from the symmetric two-slider controller model."""
    rng = np.random.default_rng(seed)
    size = len(ASSISTED)
    factor = rng.uniform(0.8, 1.20, size)
    a = rng.uniform(0.55, 1.22, (size, 1))
    b = rng.uniform(-0.19, 0.19, (size, 1))
    x = (np.where(FLEX, END, REST)[:, None] - GRID) / SPAN[:, None]
    y = np.where(
        FLEX[:, None],
        x + a * x * (1 - x) * (1 - 2 * x),
        x * (1 + 0.25 * a * (x * x - 1)),
    )
    y += b * (1 - np.cos(2 * np.pi * x)) / (2 * np.pi)
    torque = factor[:, None] * ((K * SPAN)[:, None] * y + (TAU * FLEX)[:, None])
    if not np.all(np.diff(torque, axis=1) < 0):
        raise ValueError("Synthetic bench needs positive incremental stiffness")
    width = np.deg2rad([0.31, 1.22, 4.65])[:, None] * rng.uniform(0.82, 1.14, (3, size))
    plateau = (
        rng.dirichlet([4.0, 3.0, 4.0], size).T
        * BAND
        * factor
        * rng.uniform(0.6, 1.4, size)
    )
    dq = GRID[1] - GRID[0]
    u = np.c_[
        np.zeros(size), -np.cumsum((torque[:, 1:] + torque[:, :-1]) * 0.5 * dq, axis=1)
    ]
    return {
        "joints": ASSISTED.copy(),
        "q0": GRID[0],
        "dq": dq,
        "Nm": torque,
        "J": u - u.min(1, keepdims=True),
        "Ns": D * rng.uniform(0.75, 1.25, size),
        "width": width,
        "plateau": plateau,
        "initial": rng.uniform(-1.0, 1.0, size),
        "drag": np.zeros_like(torque),
    }


def sweeps():
    # Each trace starts with one full conditioning stroke. The models
    # receive no ground-truth slider state, even during calibration.
    yield "fit", "slow", [(1.0, 400), (0.0, 400), (1.0, 400), (0.0, 400)]
    yield "fit", "fast", [(1.0, 210), (0.0, 210), (1.0, 210), (0.0, 210)]
    yield (
        "test",
        "partial",
        [
            (1.0, 315),
            (0.62, 205),
            (0.64, 68),
            (0.64, 100),
            (0.55, 87),
            (0.73, 102),
            (0.30, 190),
            (0.30, 100),
            (0.34, 72),
            (0.15, 95),
            (0.89, 292),
            (0.15, 301),
        ],
    )


def motion(segments):
    u, du = [0.0], [0.0]
    start = 0.0
    for end, n in segments:
        s, v, _ = minimum_jerk(1000 * DT * np.arange(1, n + 1), 1000 * DT * n)
        u.extend(start + (end - start) * s)
        du.extend((end - start) * v)
        start = end
    lo = LOW[ASSISTED]
    span = HIGH[ASSISTED] - lo
    return lo + np.asarray(u)[:, None] * span, np.asarray(du)[:, None] * span


def synthesize(folder, seed, *, bench=None, selection=None):
    rng = np.random.default_rng(seed + 191)
    folder.mkdir(parents=True, exist_ok=True)
    if bench is None:
        bench = unknown(seed)
    scans = list(sweeps())
    if selection is not None:
        scans.append(("select", "reversal", selection))
    with (folder / "sweeps.csv").open("w", newline="") as dst:
        w = csv.writer(dst, lineterminator="\n")
        w.writerow(FIELDS)
        for part, key, segments in scans:
            device = Glove(bench, viscous=1.0)
            q, v = motion(segments)
            x, y = np.zeros(22), np.zeros(22)
            tau = np.empty_like(q)
            for i in range(len(q)):
                x[ASSISTED], y[ASSISTED] = q[i], v[i]
                tau[i] = device.torque(x, y)
            angle = np.rad2deg(q) + rng.normal(0.0, 0.015, q.shape)
            speed = np.rad2deg(v) + rng.normal(0.0, 0.5, v.shape)
            measured = tau + rng.normal(0.0, 0.0008, tau.shape)
            for col, j in enumerate(ASSISTED):
                for i in range(len(q)):
                    w.writerow(
                        [
                            j,
                            part,
                            key,
                            round(i * DT, 5),
                            round(float(angle[i, col]), 6),
                            round(float(speed[i, col]), 6),
                            round(float(measured[i, col]), 8),
                        ]
                    )
    select = selection is not None
    laws, rows = identify(read(folder / "sweeps.csv", select=select), select=select)
    for model, law in laws.items():
        np.savez_compressed(folder / f"{model}.npz", **law)
    write_json(folder / "residuals.json", rows)
    return rows


@lru_cache(maxsize=32)
def fitted(folder, method):
    if method == "nominal":
        return nominal("memory", 1.0)
    with np.load(folder / f"{method}.npz", allow_pickle=False) as law:
        return dict(law)


def run(task):
    dest, unit, seed, spec = task
    results = []
    c = replace(spec, estimate_ms=6, scale=1.0, scatter=0.0, damping=0.0)
    for method in METHODS:
        law = fitted(dest / f"unit_{unit:02}", method)
        spring = Glove(unknown(seed + unit), viscous=1.0)
        sim, _ = simulate(
            c, "drive", BALANCED, damper=1.0, reference_law=law, test_spring=spring
        )
        s = reduce(sim)
        results.append({"unit": unit, "seed": c.seed, "model": method, **s})
    return results


def main(o):
    residuals, events = [], []
    for unit in range(o.units):
        folder = o.dest / f"unit_{unit:02}"
        rows = synthesize(folder, o.seed + unit)
        residuals.extend({"unit": unit, **x} for x in rows)
        print(
            "bench",
            unit,
            {
                k: round(
                    np.median([x["rms_mNm"] for x in rows if x["model"] == k]), 3
                ).item()
                for k in KINDS
            },
            flush=True,
        )
    write_json(o.dest / "residuals.json", residuals)
    if not o.n:
        return
    tasks = [
        (o.dest, i % o.units, o.seed, c)
        for i, (_, c, _, _) in enumerate(
            protocol(o.n * o.units, o.seed + 982851, "challenge")
        )
    ]
    with get_context("spawn").Pool(o.jobs) as pool:
        for i, rows in enumerate(pool.imap(run, tasks)):
            events.extend(rows)
            if (i + 1) % 16 == 0:
                print(i + 1, len(tasks), flush=True)
    write_json(o.dest / "tracking.json", events)
    for method in METHODS:
        group = [x for x in events if x["model"] == method]
        print(
            method,
            len(group),
            sum(x["pass"] for x in group),
            np.percentile([x["movement_rms_deg"] for x in group], [50, 95, 100]),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=DEFAULT)
    parser.add_argument("--seed", type=int, default=20174401)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--units", type=int, default=6)
    parser.add_argument("--n", type=int, default=32, help="Episodes per hand")
    args = parser.parse_args()
    if args.units < 1 or args.n < 0 or args.jobs < 1:
        parser.error("A positive bench count and worker count are required")
    main(args)
