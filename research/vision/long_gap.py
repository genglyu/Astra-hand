"""Prospective long-occlusion stress trial, all scenes drawn before scoring."""

import argparse
import json
import multiprocessing as mp
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np
import shifted
from closed_loop import ACTOR, ROOT
from pen_protocol import cases, checksum
from property_filter import COEFFICIENTS
from shifted import tasks, worker
from short_view import MAX_SPAN_MS

OUT = ROOT / ".cache/vision/long_gap"
SEED = 61298743
GROUPS = {"stress": 120}
HERE = Path(__file__).parent


def longer_gap(t, phase_ms):
    return 20 <= t < 2640 and (t - 20 - phase_ms) % 480 < 280


def manifest():
    return {
        "seed": SEED,
        "groups": GROUPS,
        "cases": cases(SEED, GROUPS),
        "max_span_ms": MAX_SPAN_MS,
        "actor": checksum(ACTOR),
        "properties": checksum(COEFFICIENTS),
        "checksums": {
            p: checksum(HERE / p)
            for p in (
                "long_gap.py",
                "short_view.py",
                "shifted.py",
                "closed_loop.py",
                "observer.py",
                "calibrated.py",
                "confidence.py",
                "property_filter.py",
            )
        },
        "numpy": np.__version__,
        "mujoco": mj.__version__,
    }


def run(part):
    # The shutter is the only modification to the phase-balanced simulation.
    with patch.object(shifted, "masked", longer_gap):
        worker(part)


def main(jobs):
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = manifest()
    file = OUT / "protocol.json"
    source = json.dumps(protocol, indent=2, allow_nan=False) + "\n"
    if file.exists() and file.read_text() != source:
        raise ValueError("Different stress protocol")
    file.write_text(source)
    items = tasks(protocol)
    with mp.get_context("spawn").Pool(jobs) as pool:
        pool.map(run, [(OUT, items[j::jobs]) for j in range(jobs)])
    with (OUT / "results.jsonl").open("w") as stream:
        for i, case, sign, phase in items:
            with np.load(OUT / f"{i:04d}.npz") as z:
                meta = json.loads(str(z["meta"]))
                assert (meta["group"], meta["pair"], meta["sign"], meta["mode"]) == (
                    case["group"],
                    case["pair"],
                    sign,
                    phase,
                )
                count = sum(longer_gap(t, phase) for t in range(20, 2640, 40))
                assert len(meta["rows"]) == 3
                assert all(s["masked"] == count for s in meta["rows"])
                stream.write(str(z["meta"]) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=2, choices=(1, 2, 3, 4))
    main(p.parse_args().jobs)
