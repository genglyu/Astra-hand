"""Compare two temporary grasps and the contribution of RGB / toss on a soft surface.

Each case starts from rest, without a prop in hand. Branches sharing a history
fork the complete simulator state. Scoring can end a failed trial early. No
ground truth input is used to adjust an arm or finger target.
"""

import argparse
import atexit
import copy
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from chop_camera import Camera
from chop_mat import REGRASP, REVISED, measure, program
from chop_mat_model import PaddedBench, optimize, surface
from chop_model import OUT
from chop_pickup import phase
from chop_pickup_trials import Trial, truth
from chop_pickup_vision import WINDOW, adjust, correction, estimate, templates
from chop_trial import advance

OUTPUT = OUT / "mat_trials.json"
SEED = 683275
SAMPLES = 64
MODES = ("original", "revised", "rgb", "rgb_flick")
WORKER = None


def cases(n, seed):
    rng = np.random.default_rng(seed)
    for i in range(n):
        mu, k = rng.uniform([0.42, 25.2], [0.48, 30.8])
        sticks = rng.uniform(-1.0, 1.0, (2, 3)) * [0.75, 0.35, 0.2]
        block = rng.uniform(-1.0, 1.0, 3) * [8.0, 8.0, 5.0]
        yield {
            "id": i,
            "friction": float(mu),
            "stiffness": float(k),
            "sticks_mm_deg": sticks.tolist(),
            "block_mm_deg": block.tolist(),
        }


def register(b, ref, rgb, R, org, q, nominal):
    crop = rgb[WINDOW].copy()
    match = estimate(b, ref, crop, R, org)
    cropped = crop.copy()
    cropped[123:186] = 0
    negative = estimate(b, ref, cropped, R, org)
    actual = truth(b, q) - nominal
    nearby = (np.abs(actual[:, 0]) < 10.0) & (np.abs(actual[:, 1]) < 6.0)
    audit = {
        "masked_rejected": negative is None,
        "match_accepted": match is not None,
        "sticks_near_rim": int(nearby.sum()),
        "actual_delta": actual.tolist(),
    }
    if match is None:
        return None, audit
    x, err = match
    cmd = correction(x)
    audit.update(
        correction=cmd.tolist(),
        residual=err.tolist(),
        measured_delta=x.tolist(),
        measurement_error=(x - actual).tolist(),
    )
    return cmd, audit


class MatTrial(Trial):
    def __init__(self, *, reference_pose=None):
        self.b = b = PaddedBench()
        design = optimize()
        self.steps = [program(b, design, revised=r) for r in (False, True)]
        self.app = b.approach()
        self.camera = Camera(b.visual())
        if reference_pose is None:
            with np.load(OUT / "runner.npz") as z:
                q = z["qpos"][10480]
        else:
            q = np.asarray(reference_pose)
            if q.shape != (b.m.nq,) or not np.isfinite(q).all():
                raise ValueError("invalid calibration pose")
        rgb, R, o = self.camera.image(q)
        self.ref = templates(b, rgb[WINDOW], R, o)
        self.nominal = truth(b, q)

    def temporary(self, case, revised):
        self.q, self.seq, self.plan, self.cmd = self.steps[revised]
        b = self.b
        st = b.initial(
            self.seq["pinch"][0], self.q, case["block_mm_deg"], case["sticks_mm_deg"]
        )
        legs = {
            "pinch": advance(b.m, *self.seq["pinch"], state=st, indent=True),
            "reposition": advance(b.m, *self.seq["reposition"], state=st),
        }
        event = measure(b, legs["pinch"])
        checks = [phase(b.m, d) for d in legs.values()]
        cmd, seen = register(
            b, self.ref, *self.camera.image(st.qpos), st.qpos, self.nominal
        )
        contact = legs["pinch"]["normal_n"][3000, :2].sum(1)
        seen.update(
            first_grasp_ok=event["first_grasp_ok"],
            down_before_release=event["both_supported_before_release"],
            peak_min_clearance_mm=event["peak_min_clearance_mm"],
            peak_indentation_mm=event["peak_indentation_mm"],
            sticks_held_at_1_5s=int((contact > 0.005).sum()),
            physical_limits_ok=all(p["physical_limits_ok"] for p in checks),
            finger_cube_peak_n=max(p["direct_hand_on_cube_n"] for p in checks),
            unexpected_contacts=sum(p["unexpected_contacts"] for p in checks),
        )
        return legs, st, cmd, seen

    def __call__(self, case):
        b = self.b
        b.m = surface(b, k=case["stiffness"], mu=case["friction"])
        out = {**case}
        for revised in (False, True):
            legs, st, cmd, audit = self.temporary(case, revised)
            key = "revised" if revised else "original"
            out[key + "_pinch"] = audit
            for use_rgb in (False, True) if revised else (False,):
                keys = (
                    [("rgb", False), ("rgb_flick", True)] if use_rgb else [(key, True)]
                )
                reason = None
                if not audit["first_grasp_ok"] or not audit["down_before_release"]:
                    reason = "first_grasp"
                elif not audit["physical_limits_ok"]:
                    reason = "initial_contact"
                elif use_rgb and cmd is None:
                    reason = "stick_view"
                if reason is None:
                    app = (
                        adjust(b, self.app, cmd + REGRASP)
                        if use_rgb
                        else self.seq["pickup"]
                    )
                    pre = copy.copy(st)
                    legs["pickup"] = d = advance(b.m, *app, state=pre)
                    if (
                        not phase(b.m, d)["physical_limits_ok"]
                        or min(pre.qpos[[60, 67]] - b.c0[2]) < 0.080
                    ):
                        reason = "pickup"
                for name, flick in keys:
                    if reason is not None:
                        out[name] = {"passed": False, "stop": reason}
                    else:
                        out[name] = self.carry(
                            copy.copy(pre), legs, flick, case["block_mm_deg"]
                        )
        return out


def run(case):
    global WORKER
    if WORKER is None:
        WORKER = MatTrial()
        atexit.register(WORKER.camera.close)
    return WORKER(case)


def summary(rows):
    return {
        key: {
            "picked_both": sum(r[key + "_pinch"]["first_grasp_ok"] for r in rows),
            "near_both": sum(r[key + "_pinch"]["sticks_near_rim"] == 2 for r in rows),
            "match": sum(r[key + "_pinch"]["match_accepted"] for r in rows),
            "masked_rejected": sum(r[key + "_pinch"]["masked_rejected"] for r in rows),
            "clean_pick": sum(
                r[key + "_pinch"]["first_grasp_ok"]
                and r[key + "_pinch"]["physical_limits_ok"]
                and r[key + "_pinch"]["down_before_release"]
                for r in rows
            ),
        }
        for key in ("original", "revised")
    } | {"passed": {mode: sum(r[mode]["passed"] for r in rows) for mode in MODES}}


def validate(d):
    rows = d["cases"]
    assert d["summary"] == summary(rows)
    assert d["revised"] == json.loads(json.dumps(REVISED))
    for row, ref in zip(rows, cases(d["samples"], d["seed"]), strict=True):
        assert all(row[k] == v for k, v in ref.items())
        for key in ("original_pinch", "revised_pinch"):
            assert row[key]["masked_rejected"]
            if row[key]["match_accepted"]:
                assert row[key]["sticks_near_rim"] == 2
        for key in MODES:
            v = row[key]
            a = row["original_pinch" if key == "original" else "revised_pinch"]
            if v["passed"]:
                assert (
                    a["first_grasp_ok"]
                    and a["down_before_release"]
                    and a["physical_limits_ok"]
                )
                assert (
                    a["finger_cube_peak_n"] == 0 and 0 < a["peak_indentation_mm"] < 9.2
                )
                assert a["peak_min_clearance_mm"] > 20.0
                assert (
                    v["held_to_table"]
                    and v["physical_limits_ok"]
                    and v["human_grip_criteria"]
                )
                assert v["continuous_grip_above_1mm"] and v["max_rotation_deg"] < 20.0
                assert v["goal_error_mm"] < 6.0 and v["clearance_mm"] >= 65.0
                if key != "rgb":
                    assert v["free_ms"] >= 35.0 and min(v["rise_mm"]) > 1.0
                if key.startswith("rgb"):
                    assert a["match_accepted"]
            else:
                assert "stop" in v
    print("Paired padded-table trials", d["summary"], flush=True)


def benchmark(n, seed, jobs, target):
    rows = []
    with ProcessPoolExecutor(jobs) as pool:
        for row in pool.map(run, cases(n, seed)):
            rows.append(row)
            if len(rows) % 8 == 0:
                print(len(rows), summary(rows), flush=True)
    d = {
        "seed": seed,
        "samples": n,
        "summary": summary(rows),
        "revised": json.loads(json.dumps(REVISED)),
        "cases": rows,
    }
    validate(d)
    target.write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")


def check():
    validate(json.loads(OUTPUT.read_text()))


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
        benchmark(args.samples, args.seed, args.jobs, args.output)
