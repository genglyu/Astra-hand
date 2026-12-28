"""Check per-axis model selection on mixed, previously unmeasured hands."""

import argparse
from dataclasses import replace
from functools import lru_cache
from multiprocessing import get_context

import numpy as np
from glove_accuracy import readings, simulate
from glove_balance import absolute
from glove_bench import GRID, synthesize, unknown
from glove_compact import checked_profile
from glove_control import Glove
from glove_cross import PHYSICAL, WEIGHTS, digest, servo
from glove_hysteresis import size_elements
from glove_isolation import CAPPED, OUT
from glove_model import write_json
from glove_precision import protocol, reduce
from glove_torsion import ASSISTED, REST, K

BASE = OUT / "mixed"
SEED = 75271030
N = 18
ACTIONS = 12
METHODS = ("nominal", "linear", "curve", "memory", "chosen")
PROBE = [
    (1.0, 365),
    (0.34, 233),
    (0.34, 75),
    (0.36, 67),
    (0.29, 62),
    (0.72, 261),
    (0.65, 108),
    (0.68, 100),
    (0.61, 72),
    (0.88, 132),
    (0.2, 356),
    (0.2, 90),
]


def assignment(unit):
    order = np.random.default_rng(SEED).permutation(len(ASSISTED))
    return [tuple(PHYSICAL)[(int(j) + unit) % len(PHYSICAL)] for j in order]


def mixed_hand(unit):
    """The measuring stand and simulator share a unit, not its controller."""
    law = unknown(SEED + unit)
    a, h = np.array([PHYSICAL[x] for x in assignment(unit)]).T
    mask = a == 0.0
    scale = np.random.default_rng(SEED + 1001 + unit).uniform(0.8, 1.2, len(ASSISTED))
    chord = (K * scale)[:, None] * (REST[:, None] - GRID)
    law["Nm"][mask] = chord[mask]
    law["plateau"] *= h
    t = law["Nm"]
    u = np.c_[
        np.zeros(len(t)), -np.cumsum((t[:, 1:] + t[:, :-1]) * 0.5 * law["dq"], axis=1)
    ]
    law["J"] = u - u.min(axis=1, keepdims=True)
    return size_elements(law, absolute(WEIGHTS))


def measure(unit):
    folder = BASE / f"unit_{unit:02}"
    law = mixed_hand(unit)
    raw = synthesize(folder, SEED + unit, bench=law, selection=PROBE)
    for kind in METHODS[1:]:
        checked_profile(folder / (kind + ".npz"))
    rows = []
    for row in raw:
        j = int(np.flatnonzero(ASSISTED == row["axis"])[0])
        rows.append(
            {
                "unit": unit,
                "plant": assignment(unit)[j],
                "truth_half_mNm": float(1e3 * law["plateau"][:, j].sum()),
                **row,
            }
        )
    return rows


@lru_cache(maxsize=96)
def controller(unit, method):
    if method == "nominal":
        return servo("memory")
    return checked_profile(BASE / f"unit_{unit:02}" / (method + ".npz"))


def run(job):
    index, spec = job
    unit = index % N
    c = replace(spec, estimate_ms=6, scale=1.0, scatter=0.0, damping=0.0)
    law = mixed_hand(unit)
    values = []
    for method in METHODS:
        model = controller(unit, method)
        trial, raw = simulate(
            c,
            "drive",
            CAPPED,
            damper=1.0,
            reference_law=model,
            test_spring=Glove(law, viscous=1.0),
        )
        z = {
            "unit": unit,
            "index": index,
            "seed": c.seed,
            "method": method,
            "encoder_ms": c.encoder_ms,
            "transmit_ms": c.transmit_ms,
            "estimate_ms": c.estimate_ms,
            "duration": c.duration,
            "wrist": c.wrist,
            "angles_sha256": digest(raw["reference"]),
            "noise_sha256": digest(readings(c, len(raw["command"]))),
            "unit_sha256": digest(
                law["Nm"], law["plateau"], law["width"], law["Ns"], law["initial"]
            ),
            "controller_sha256": digest(
                model["Nm"],
                model["plateau"],
                model["width"],
                model["Ns"],
                model["initial"],
            ),
            "effort_Nm2s": float(np.square(raw["torque"]).sum() * 0.001),
            **reduce(trial),
        }
        values.append(z)
    return values


def main(jobs):
    with get_context("spawn").Pool(jobs) as pool:
        scans = []
        for i, rows in enumerate(pool.imap(measure, range(N))):
            counts = [
                sum(v["model"] == k and v["chosen"] for v in rows)
                for k in METHODS[1:-1]
            ]
            scans.extend(rows)
            print("unit", i, *counts, flush=True)
        write_json(BASE / "measurements.json", scans)
        trials = [
            (i, c)
            for i, (_, c, _, _) in enumerate(
                protocol(N * ACTIONS, SEED + 982851, "challenge")
            )
        ]
        data = []
        for i, rows in enumerate(pool.imap(run, trials)):
            if i % 4 == 0 or not all(v["pass"] for v in rows):
                print(
                    i + 1,
                    *[round(v["movement_rms_deg"], 5) for v in rows],
                    sum(v["pass"] for v in rows),
                    flush=True,
                )
            data.extend(rows)
            write_json(BASE / f"set_{i:03}.json", rows)
        assert len(data) == 1080
        write_json(BASE / "metrics.json", data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=3)
    main(parser.parse_args().jobs)
