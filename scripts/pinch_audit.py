"""Independent readings, contact-point sensitivity and a camera visibility test."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
from card_data import HERE, Invalid, read, save, write
from card_gauge import analyze, forced, motion
from card_tracking import extract, media
from card_wrench import map_forces
from magic_model import OUT

PATH = HERE / "wave"
REPORT = HERE / "comparison.json"


def report():
    base, _ = analyze(PATH)
    cfg = base["config"]
    rows = read(PATH / "vision.csv")
    t, x, j, _info = motion(rows, cfg)
    tests = {}
    for k in ("joint", "tactile"):
        r, _ = forced(t, x, j, cfg | {"sources": [k]}, PATH)
        tests[k] = {
            name: r[name]
            for name in (
                "mu_static",
                "mu_kinetic",
                "normal_n",
                "steady_ms",
                "speed_mm_s",
            )
        }
    with np.load(OUT / "pinch.npz") as d:
        ix = np.rint(t / float(d["dt"])).astype(int)
        real = d["relative_mm"][ix, 1]
        real -= real[0]
        err = np.abs(real - x)
    camera = {
        "rgb_shift_mm": float(x[-1]),
        "reference_shift_mm": float(real[-1]),
        "rmse_mm": float(np.sqrt(np.mean(err**2))),
        "abs_error_p95_mm": float(np.percentile(err, 95)),
        "max_error_mm": float(err.max()),
        "frames": len(x),
    }
    denied = 0
    for idx, (_, rgb) in enumerate(media(PATH / "camera.mp4")):
        if idx == 0:
            first = rgb
    for key in ("a", "b", "rail"):
        x0, y0, x1, y1 = cfg["regions_px"][key]
        damaged = first.copy()
        damaged[y0:y1, x0:x1, :] = 50
        try:
            extract([(0.0, damaged)], cfg)
        except Invalid as exception:
            assert key + ": " not in str(exception) or "missing" in str(exception)
            assert "dot pair" in str(exception)
            denied += 1
    assert denied == 3
    # Geometry bias is held fixed for each run. Change each digit, each side
    # of each local axis independently, and count rejected estimates too.
    data = read(PATH / "torques.csv")
    by_error = {}
    with tempfile.TemporaryDirectory() as dest:
        dest = Path(dest)
        for dr in (0.25, 0.5, 1.0, 2.0):
            y = []
            failures = []
            for k in ("a_tip_mm", "b_tip_mm"):
                for axis in np.eye(3):
                    for sign in (-1, 1):
                        new = cfg["geometry"] | {
                            k: (cfg["geometry"][k] + sign * axis * dr).tolist()
                        }
                        config = cfg | {"geometry": new, "sources": ["joint"]}
                        try:
                            write(dest / "joint.csv", map_forces(data, config))
                            h, _ = forced(t, x, j, config, dest)
                            y.append(h["mu_kinetic"])
                        except Invalid as exception:
                            failures.append(str(exception))
            by_error[str(dr)] = {
                "accepted": len(y),
                "attempted": 12,
                "kinetic_range": [float(min(y)), float(max(y))] if y else None,
                "reasons": {v: failures.count(v) for v in sorted(set(failures))},
            }
    return {
        "origin": "simulation",
        "camera": camera,
        "masked_inputs_rejected": denied,
        "results": tests,
        "assumed_point_error_mm": by_error,
        "gate": "two-sided optical slip plus calibrated forces",
    }


def run(check=False):
    data = report()
    if check:
        assert data == json.loads(REPORT.read_text())
    else:
        save(REPORT, data)
    print(data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
