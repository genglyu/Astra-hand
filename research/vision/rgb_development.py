"""Independent camera simulation for post-training calibration only."""

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import mujoco as mj
import numpy as np
from closed_loop import ACTOR, ROOT, run
from pen_protocol import cases, checksum

OUT = ROOT / ".cache/vision/rgb_development"
SEED = 73081245
PAIRS = {"opposite": 36, "mixed": 36, "stress": 36}


def layout():
    # Alternate camera conditions only by paired scene, never by pen outcome.
    return [
        (i, item, sign, ("natural", "one_side")[item["pair"] % 2])
        for i, (item, sign) in enumerate(
            (item, sign) for item in cases(SEED, PAIRS) for sign in (-1, 1)
        )
    ]


def manifest():
    return {
        "seed": SEED,
        "groups": PAIRS,
        "actor": checksum(ACTOR),
        "script": checksum(Path(__file__)),
        "renderer": checksum(Path(__file__).parent / "closed_loop.py"),
        "numpy": np.__version__,
        "mujoco": mj.__version__,
        "cases": cases(SEED, PAIRS),
    }


def main(jobs):
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = OUT / "protocol.json"
    s = json.dumps(manifest(), indent=2, allow_nan=False) + "\n"
    if protocol.exists() and protocol.read_text() != s:
        raise ValueError("Existing RGB calibration run has a different protocol")
    protocol.write_text(s)
    items = layout()
    with mp.get_context("spawn").Pool(jobs) as pool:
        pool.map(run, [(OUT, items[k::jobs]) for k in range(jobs)])
    with (OUT / "results.jsonl").open("w") as out:
        for i, c, sign, mode in items:
            with np.load(OUT / f"{i:04d}.npz") as z:
                r = json.loads(str(z["meta"]))
                assert r["mode"] == mode and r["sign"] == sign
                assert r["pair"] == c["pair"] and r["group"] == c["group"]
                assert len(r["rows"]) == len(z["q"]) == 3
                out.write(str(z["meta"]) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3, 4), default=2)
    main(parser.parse_args().jobs)
