"""Independent, unfiltered desk positions for physically matched stop policies."""

import argparse
import json
from pathlib import Path

from pass_variation import perturbations
from pen_protocol import dump
from pick_check import cases
from pick_world import OUT

SEED = 39103381
POSE = 39103382
GRIP = 39103383
SIZES = {"opposite": 24, "area": 24, "rim": 24, "hardware": 12, "drop": 12}
RUNS = ("sweep/planned", "sweep/sensor")


def sweep_cases():
    rows = cases(SEED, SIZES)
    # Position and directed yaw are independent of all pen properties and the
    # image/encoder noise stream. A geometry failure must stay in the denominator.
    source = cases(
        POSE, {"area": sum(SIZES.values()) - SIZES["rim"], "rim": SIZES["rim"]}
    )[::2]
    stream = {
        kind: iter([r for r in source if r["group"] == kind])
        for kind in ("area", "rim")
    }
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        pose = next(stream["rim" if a["group"] == "rim" else "area"])
        for row in (a, b):
            row.update(xy=pose["xy"], yaw=pose["yaw"])
    assert not any(list(p) for p in stream.values())
    assert len({tuple(r["xy"]) for r in rows}) == sum(SIZES.values())
    assert len(perturbations(GRIP, rows)) == sum(SIZES.values())
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=OUT / "sweep/cases.json")
    opt = p.parse_args()
    opt.out.parent.mkdir(parents=True, exist_ok=True)
    rows = sweep_cases()
    if opt.out.exists():
        if json.loads(opt.out.read_text()) != rows:
            raise FileExistsError(opt.out)
    else:
        dump(opt.out, rows)
