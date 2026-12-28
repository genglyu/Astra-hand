"""A fresh, phase-balanced fixed-wrist test of the property readout.

No parameter estimate or test decision is fed back to the frozen actor. The
camera is masked before the original image detector runs. Both signs in a
pair use the identical exposure schedule throughout their three attempts.
"""

import argparse
import json
import multiprocessing as mp
from pathlib import Path
from unittest.mock import patch

import closed_loop
import mujoco as mj
import numpy as np
from closed_loop import ACTOR, ROOT, WristCamera
from observer import accepted
from pen_protocol import cases, checksum
from property_filter import COEFFICIENTS
from spin_camera import VIEW, W, feature

SEED = 90163482
GROUPS = {"opposite": 48, "mixed": 48, "stress": 48}
OUT = ROOT / ".cache/vision/shifted"
HERE = Path(__file__).resolve().parent


def masked(t, phase_ms):
    return 20 <= t < 2640 and (t - 20 - phase_ms) % 480 < 200


class PhaseCamera(WristCamera):
    def measure(self, q, phase_ms, t):
        rgb, _ = self.image(q, VIEW, dense=True)
        hide = masked(t, phase_ms)
        if hide:
            rgb[:, : W // 2] = 95
        pair = feature(rgb)
        if pair is None:
            return np.full((2, 2), np.nan), hide
        return accepted(pair.ravel()).reshape(2, 2), hide


def manifest():
    return {
        "seed": SEED,
        "groups": GROUPS,
        "cases": cases(SEED, GROUPS),
        "actor": checksum(ACTOR),
        "properties": checksum(COEFFICIENTS),
        "checksums": {
            p: checksum(HERE / p)
            for p in (
                "shifted.py",
                "closed_loop.py",
                "observer.py",
                "calibrated.py",
                "confidence.py",
                "property_filter.py",
                "fit_properties.py",
            )
        },
        "numpy": np.__version__,
        "mujoco": mj.__version__,
    }


def tasks(protocol):
    return [
        (idx, case, sign, int(case["pair"] % 12) * 40)
        for idx, (case, sign) in enumerate(
            (case, sign) for case in protocol["cases"] for sign in (-1, 1)
        )
    ]


def worker(part):
    # Only the camera mask changes. Keep the controller, timing and scoring
    # identical to the first independent physics run.
    with patch.object(closed_loop, "WristCamera", PhaseCamera):
        closed_loop.run(part)


def main(jobs):
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = manifest()
    file = OUT / "protocol.json"
    text = json.dumps(protocol, indent=2, allow_nan=False) + "\n"
    if file.exists() and text != file.read_text():
        raise ValueError("Existing trial differs from the frozen protocol")
    file.write_text(text)
    items = tasks(protocol)
    with mp.get_context("spawn").Pool(jobs) as pool:
        pool.map(worker, [(OUT, items[j::jobs]) for j in range(jobs)])
    with (OUT / "results.jsonl").open("w") as stream:
        for i, case, sign, phase in items:
            with np.load(OUT / f"{i:04d}.npz") as z:
                entry = json.loads(str(z["meta"]))
                assert (
                    entry["group"],
                    entry["pair"],
                    entry["sign"],
                    entry["mode"],
                ) == (case["group"], case["pair"], sign, phase)
                expected = sum(masked(t, phase) for t in range(20, 2640, 40))
                assert len(entry["rows"]) == 3
                assert all(r["masked"] == expected for r in entry["rows"])
                stream.write(str(z["meta"]) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=2, choices=(1, 2, 3, 4))
    main(parser.parse_args().jobs)
