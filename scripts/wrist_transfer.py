"""Evaluate the 30 mm bracket on the other close-up tasks with full dynamics."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext

import magic_cups
import nail_coin
import numpy as np
import rim_coin
import wrist_rise
from magic_model import OUT
from magic_record import physical
from magic_render import assembly
from nail_scan import RAISE
from wrist_mount import gap
from wrist_preflight import require_alignment
from wrist_sensor import LOW, spec

FILE = OUT / "wrist_transfer.npz"
TASKS = ("wristrise", "cups", "scanpick", "nailpick", "edgepick")
RUN = {
    "wristrise": wrist_rise.perform,
    "cups": magic_cups.perform,
    "nailpick": nail_coin.perform,
    "scanpick": nail_coin.perform,
    "edgepick": rim_coin.perform,
}


def run(job):
    name, check = job
    saved = None
    if check:
        with np.load(FILE) as src:
            saved = {
                k.removeprefix(name + "_"): src[k]
                for k in src.files
                if k.startswith(name + "_")
            }
    opts = {"scan": True, "surface_mm": RAISE} if name == "scanpick" else {}
    m, motion, stats, data = RUN[name](low=True, saved=saved, **opts)
    info = physical(m, motion)
    assert spec(m)["optical_center_mm"] == LOW.tolist()
    keys = {
        k: v
        for k, v in data.items()
        if (isinstance(v, np.ndarray) and v.dtype == np.uint8 and v.ndim == 3)
        or k.endswith(("_R", "_org"))
    }
    keys["pose_1ms"] = motion["qpos"][:: round(0.001 / m.opt.timestep)].copy()
    if check:
        assert set(keys) == set(saved)
        for k, v in keys.items():
            np.testing.assert_array_equal(v, saved[k])
    assert len(keys) >= 2
    info.update(stats)
    info["complete"] = info["passed"] and info["actuator_checks"]
    info["clearance"] = gap(m, motion["qpos"])
    info["visual_hulls"] = gap(assembly(name, low=True)[0], motion["qpos"], shells=True)
    print(
        name,
        info["complete"],
        len(keys),
        info["speed_fraction"],
        info.get("decision"),
        info.get("placement_error_mm"),
        flush=True,
    )
    return info, {name + "_" + k: v for k, v in keys.items()}


def record(check=False, workers=1):
    for nails in (False, True):
        require_alignment(fresh=not check, nails=nails, low=True)
    jobs = [(name, check) for name in TASKS]
    with ProcessPoolExecutor(workers) if workers > 1 else nullcontext() as pool:
        result = list(pool.map(run, jobs)) if pool else [run(job) for job in jobs]
    doc = {
        "origin": "simulation",
        "low_mm": LOW.tolist(),
        "trials": dict(zip(TASKS, [r[0] for r in result], strict=True)),
    }
    if check:
        assert json.loads(FILE.with_suffix(".json").read_text()) == doc
    else:
        np.savez_compressed(
            FILE, **{k: v for _, frames in result for k, v in frames.items()}
        )
        FILE.with_suffix(".json").write_text(
            json.dumps(doc, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--workers", type=int, default=3)
    record(**vars(p.parse_args()))
