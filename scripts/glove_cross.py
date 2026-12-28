"""Cross the unknown passive torque law and the law assumed by the servo."""

import argparse
from dataclasses import asdict, replace
from functools import lru_cache
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from glove_accuracy import readings, simulate
from glove_balance import absolute
from glove_hysteresis import Spiral, plant, reference
from glove_isolation import CAPPED, OUT
from glove_model import write_json
from glove_precision import protocol, reduce

SEED = 78064219
N = 128
PHYSICAL = {
    "straight": (0.0, 0.0),
    "curved": (1.0, 0.0),
    "weak": (1.0, 0.35),
    "rated": (1.0, 1.0),
    "strong": (1.0, 1.75),
    "friction": (0.0, 1.0),
}
CONTROL = ("linear", "elastic", "memory")
WEIGHTS = Path(__file__).resolve().parents[1] / "models/glove/reserve.json"


def digest(*arrays):
    h = sha256()
    for x in arrays:
        a = np.ascontiguousarray(x, dtype="<f8")
        h.update(str(a.shape).encode())
        h.update(a)
    return h.hexdigest()


@lru_cache(maxsize=3)
def servo(name):
    return reference(Spiral(model=name, ratios=absolute(WEIGHTS)), 1.0)


def one(job):
    i, c, mechanism, model = job
    shape, slide = PHYSICAL[mechanism]
    props = Spiral(shape=shape, hysteresis=slide, ratios=absolute(WEIGHTS))
    unit = plant(c, props, 1.0)
    fields = [unit.indices, unit.effort, unit.damping]
    if unit.width is not None:
        fields.extend((unit.width, unit.plateau, unit.bristle))
    device = digest(*fields)
    summary, raw = simulate(
        c, "drive", CAPPED, damper=1.0, reference_law=servo(model), test_spring=unit
    )
    if np.any(raw["passive"][:, [3, 5, 6, 7, 8, 17]]):
        raise ValueError("Unassisted joint received passive torque")
    n = len(raw["command"])
    return f"{i:03}_{mechanism}_{model}", {
        "setup": asdict(c),
        "plant": mechanism,
        "servo": model,
        "shape": shape,
        "slide": slide,
        "angles_sha256": digest(raw["reference"]),
        "noise_sha256": digest(readings(c, n)),
        "unit_sha256": device,
        "effort_Nm2s": float(np.square(raw["torque"]).sum() * 0.001),
        **reduce(summary),
    }


def main(workers, lead):
    dest = OUT / ("cross" if lead == 2 else "cross6")
    jobs = [
        (i, replace(c, estimate_ms=lead), plant_name, control)
        for i, (_, c, _, _) in enumerate(protocol(N, SEED, "challenge"))
        for plant_name in PHYSICAL
        for control in CONTROL
    ]
    results = {}
    with get_context("spawn").Pool(workers) as pool:
        for key, v in pool.imap_unordered(one, jobs):
            results[key] = v
            write_json(dest / (key + ".json"), v)
            if len(results) % 12 == 0 or not v["pass"]:
                print(len(results), key, v["pass"], v["movement_rms_deg"], flush=True)
    assert len(results) == len(jobs) == 2304
    write_json(dest / "metrics.json", dict(sorted(results.items())))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--lead", type=int, default=2, choices=(2, 6))
    options = p.parse_args()
    main(options.jobs, options.lead)
