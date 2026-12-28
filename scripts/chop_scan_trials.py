"""Paired perturbation trials for a parked hand and a pair near the table center.

A fixed initial aim, a vertical landing with RGB and oblique contact with RGB
use identical placements. All three have the same rim and cube camera updates.
Evaluation stops may use ground truth, arm and finger commands cannot.
"""

import argparse
import atexit
import copy
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from chop_camera import Camera
from chop_mat import rim_reference
from chop_mat_model import PaddedBench, optimize, surface
from chop_model import OUT
from chop_pickup_trials import truth
from chop_pickup_vision import WINDOW, templates
from chop_scan import GEOMETRY, PRIOR, WIN, locate, park, sequence, sticks
from chop_sort_trials import SortTrial

MODES = ("fixed", "vertical", "sweep")
SEED = 470129
SAMPLES = 64
OUTPUT = OUT / "scan_trials.json"
WORKER = None


def cases(n, seed):
    rng = np.random.default_rng(seed)
    for i in range(n):
        pair = rng.uniform([172.0, -4.0, -0.5, 8.2], [196.0, 4.0, 0.5, 10.0])
        friction, k = rng.uniform([0.42, 25.2], [0.48, 30.8])
        block = rng.uniform(-1.0, 1.0, 3) * [8.0, 8.0, 5.0]
        yield {
            "id": i,
            "pair_mm_deg": pair.tolist(),
            "block_mm_deg": block.tolist(),
            "friction": float(friction),
            "stiffness": float(k),
        }


def observe(b, rgb, R, o):
    image = rgb[WIN].copy()
    read = locate(b, image, R, o)
    # A foreign object covering part of both shafts. The control branch
    # gets the original image, never an artificially inpainted image.
    masks = {}
    for label, band in (("middle", slice(146, 179)), ("end", slice(186, 232))):
        masked = image.copy()
        masked[band] = 0
        masks[label] = locate(b, masked, R, o) is None
    return {"read": read, "masked_rejected": masks}


class Experiment(SortTrial):
    def __init__(self):
        self.b = b = PaddedBench(**GEOMETRY)
        self.home = park(b)
        self.design = optimize()
        self.fixed = sequence(b, self.home, PRIOR, 9.1, self.design)
        self.app = b.approach()
        self.camera = Camera(b.visual())
        q = rim_reference(b)
        rgb, R, o = self.camera.image(q)
        self.ref = templates(b, rgb[WINDOW], R, o)
        self.nominal = truth(b, q)

    def __call__(self, case):
        b = self.b
        b.m = surface(b, k=case["stiffness"], mu=case["friction"], **GEOMETRY)
        state = b.initial(
            self.home[0],
            self.home[1],
            case["block_mm_deg"],
            sticks(case["pair_mm_deg"]),
        )
        view = observe(b, *self.camera.image(state.qpos))
        read = view["read"]
        out = dict(**case, scan=view)
        for name in MODES:
            if name == "fixed":
                plan = self.fixed
            elif read is None:
                out[name] = {"passed": False, "stop": "pair_view"}
                continue
            else:
                plan = sequence(
                    b,
                    self.home,
                    read["center_mm"],
                    read["spacing_mm"],
                    self.design,
                    moving=name == "sweep",
                )
            self.q, self.seq, self.plan, self.cmd = plan
            out[name] = self.attempt(
                copy.copy(state), {"block_mm_deg": case["block_mm_deg"]}
            )
            del out[name]["block_mm_deg"]
        return out


def run(case):
    global WORKER
    if WORKER is None:
        WORKER = Experiment()
        atexit.register(WORKER.camera.close)
    return WORKER(case)


def summary(rows):
    delta = []
    for r in rows:
        x = r["scan"]["read"]
        if x is not None:
            delta.append(
                np.r_[x["center_mm"], x["yaw_deg"], x["spacing_mm"]] - r["pair_mm_deg"]
            )
    out = {
        "scan_accepted": len(delta),
        "masked_rejected": {
            k: sum(r["scan"]["masked_rejected"][k] for r in rows)
            for k in ("middle", "end")
        },
    }
    if delta:
        out["max_abs_scan_error_mm_deg"] = np.abs(delta).max(0).tolist()
    for mode in MODES:
        tests = [r[mode] for r in rows]
        valid = [a for a in tests if a["passed"]]
        metrics = {
            "independent": sum(a.get("independent_strokes", False) for a in tests),
            "clean_roll": sum(a.get("sorting_limits_ok", False) for a in tests),
            "spacing_within_1mm": sum(
                abs(a.get("sorted_spacing", 0.0) - 42.0) < 1 for a in tests
            ),
            "first_grasp": sum(a.get("first_grasp_ok", False) for a in tests),
            "first_grasp_clean": sum(
                a.get("first_grasp_ok", False)
                and a["both_down"]
                and a["sorting_limits_ok"]
                and a["pickup_limits_ok"]
                for a in tests
            ),
            "rim_confirmed": sum(
                a.get("vision", {}).get("match_accepted", False) for a in tests
            ),
            "passed": len(valid),
            "failures": dict(Counter(a["stop"] for a in tests if not a["passed"])),
        }
        if valid:
            metrics["median_goal_error_mm"] = float(
                np.median([a["goal_error_mm"] for a in valid])
            )
        out[mode] = metrics
    return out


def validate(d):
    assert d["summary"] == summary(d["cases"])
    for r, setting in zip(d["cases"], cases(d["samples"], d["seed"]), strict=True):
        assert all(r[k] == v for k, v in setting.items())
        assert all(r["scan"]["masked_rejected"].values())
        for name in MODES:
            a = r[name]
            if name != "fixed" and r["scan"]["read"] is None:
                assert a["stop"] == "pair_view" and not a["passed"]
            if not a["passed"]:
                assert a["stop"] in (
                    "pair_view",
                    "roll_contact",
                    "first_grasp",
                    "first_contact",
                    "stick_view",
                    "pickup",
                    "toss",
                    "turn",
                    "block_view",
                    "transfer",
                )
                continue
            assert (
                a["first_grasp_ok"]
                and a["both_down"]
                and a["peak_min_clearance_mm"] > 20.0
            )
            assert a["sorting_limits_ok"] and a["pickup_limits_ok"]
            assert a["vision"]["match_accepted"] and a["vision"]["masked_rejected"]
            assert a["physical_limits_ok"] and a["human_grip_criteria"]
            assert a["free_ms"] >= 35 and min(a["rise_mm"]) > 1
            assert a["held_to_table"] and a["continuous_grip_above_1mm"]
            assert (
                a["max_rotation_deg"] < 20
                and a["goal_error_mm"] < 6
                and a["clearance_mm"] >= 65
            )
    print("Calibrated initial reach", d["summary"], flush=True)


def check():
    validate(json.loads(OUTPUT.read_text()))


def test(jobs, n, seed, path):
    rows = []
    with ProcessPoolExecutor(jobs) as workers:
        for row in workers.map(run, cases(n, seed)):
            rows.append(row)
            if len(rows) == 1 or len(rows) % 8 == 0:
                print(len(rows), json.dumps(summary(rows), allow_nan=False), flush=True)
    result = {"samples": n, "seed": seed, "summary": summary(rows), "cases": rows}
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    validate(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--samples", type=int, default=SAMPLES)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if args.check:
        check()
    else:
        test(args.jobs, args.samples, args.seed, args.output)
