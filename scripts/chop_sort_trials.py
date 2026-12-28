"""Evaluate the complete near-touching pickup, including the index finger strokes."""

import argparse
import atexit
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from chop_camera import Camera
from chop_mat import REGRASP, measure
from chop_mat_model import PaddedBench, surface
from chop_mat_trials import register
from chop_model import OUT
from chop_pickup import phase
from chop_pickup_trials import Trial, truth
from chop_pickup_vision import WINDOW, adjust, templates
from chop_sort import sequence, spacing
from chop_trial import advance

SEED = 213948
SAMPLES = 64
WORKER = None
OUTPUT = OUT / "sorting_trials.json"


def cases(n, seed):
    rng = np.random.default_rng(seed)
    for i in range(n):
        mu, k = rng.uniform([0.42, 25.2], [0.48, 30.8])
        gap = rng.uniform(8.2, 10.0)
        common = rng.uniform(-0.35, 0.35)
        sticks = np.array(spacing(gap))
        sticks[:, 1] += common
        sticks[:, 0] = rng.uniform(-0.75, 0.75, 2)
        sticks[:, 2] = rng.uniform(-0.05, 0.05, 2)
        block = rng.uniform(-1.0, 1.0, 3) * [8.0, 8.0, 5.0]
        yield {
            "id": i,
            "friction": float(mu),
            "stiffness": float(k),
            "spacing": float(gap),
            "common_lateral_mm": float(common),
            "sticks_mm_deg": sticks.tolist(),
            "block_mm_deg": block.tolist(),
        }


class SortTrial(Trial):
    def __init__(self):
        self.b = b = PaddedBench()
        self.q, self.seq, self.plan, self.cmd = sequence(b)
        self.app = b.approach()
        self.camera = Camera(b.visual())
        with np.load(OUT / "runner.npz") as z:
            q = z["qpos"][10480]
        rgb, R, o = self.camera.image(q)
        self.ref = templates(b, rgb[WINDOW], R, o)
        self.nominal = truth(b, q)

    def __call__(self, case):
        b = self.b
        b.m = surface(b, k=case["stiffness"], mu=case["friction"])
        st = b.initial(
            self.seq["roll"][0], self.q, case["block_mm_deg"], case["sticks_mm_deg"]
        )
        return self.attempt(st, case)

    def attempt(self, st, case):
        """Advance one live simulator state, including an optional initial reach."""
        b = self.b
        legs = {}
        if "reach" in self.seq:
            legs["reach"] = advance(b.m, *self.seq["reach"], state=st)
        for key in ("roll", "reshape"):
            legs[key] = advance(b.m, *self.seq[key], state=st, indent=key == "roll")
        settled = truth(b, st.qpos)
        out = {
            **case,
            "passed": False,
            "after_sorting": settled.tolist(),
            "sorted_spacing": float(np.diff(settled[:, 1])[0]),
        }
        pressure = legs["roll"]["normal_n"][:, :2]
        a, c = [np.flatnonzero(v > 0.005) for v in pressure[:, :, 2].T]
        out["independent_strokes"] = bool(
            len(a)
            and len(c)
            and a[0] > c[-1]
            and not np.any(np.delete(pressure, 2, axis=2) > 0.005)
        )
        out["sorting_limits_ok"] = all(
            phase(b.m, d)["physical_limits_ok"] for d in legs.values()
        )
        # Score independent strokes and final spacing separately from reaching
        # the goal. A brief brush during rolling needn't mean the pickup failed.
        legs["pinch"] = advance(b.m, *self.seq["pinch"], state=st, indent=True)
        info = measure(b, legs["pinch"])
        out["first_grasp_ok"] = info["first_grasp_ok"]
        out["both_down"] = info["both_supported_before_release"]
        out["peak_min_clearance_mm"] = info["peak_min_clearance_mm"]
        legs["reposition"] = advance(b.m, *self.seq["reposition"], state=st)
        cmd, seen = register(
            b, self.ref, *self.camera.image(st.qpos), st.qpos, self.nominal
        )
        out["vision"] = seen
        out["pickup_limits_ok"] = all(
            phase(b.m, legs[k])["physical_limits_ok"] for k in ("pinch", "reposition")
        )
        if not out["sorting_limits_ok"]:
            return {**out, "stop": "roll_contact"}
        if not out["first_grasp_ok"] or not out["both_down"]:
            return {**out, "stop": "first_grasp"}
        if not out["pickup_limits_ok"]:
            return {**out, "stop": "first_contact"}
        if cmd is None:
            return {**out, "stop": "stick_view"}
        app = adjust(b, self.app, cmd + REGRASP)
        legs["pickup"] = d = advance(b.m, *app, state=st)
        if (
            not phase(b.m, d)["physical_limits_ok"]
            or min(st.qpos[[60, 67]] - b.c0[2]) < 0.08
        ):
            return {**out, "stop": "pickup"}
        return {**out, **self.carry(st, legs, True, case["block_mm_deg"])}


def run(case):
    global WORKER
    if WORKER is None:
        WORKER = SortTrial()
        atexit.register(WORKER.camera.close)
    return WORKER(case)


def summary(rows):
    return {
        "independent_strokes": sum(r["independent_strokes"] for r in rows),
        "spacing_within_1mm": sum(abs(r["sorted_spacing"] - 42.0) < 1.0 for r in rows),
        "first_grasp": sum(r["first_grasp_ok"] for r in rows),
        "rim_confirmed": sum(r["vision"]["match_accepted"] for r in rows),
        "lift65": sum(r.get("clearance_mm", 0.0) >= 65.0 for r in rows),
        "passed": sum(r["passed"] for r in rows),
        "full_style": sum(
            r["passed"]
            and r["independent_strokes"]
            and abs(r["sorted_spacing"] - 42.0) < 1.0
            and float(np.max(np.abs(np.array(r["after_sorting"])[:, 2]))) < 0.3
            for r in rows
        ),
        "failures": dict(Counter(r["stop"] for r in rows if not r["passed"])),
    }


def validate(d):
    assert d["summary"] == summary(d["cases"])
    for r, v in zip(d["cases"], cases(d["samples"], d["seed"]), strict=True):
        assert all(r[k] == x for k, x in v.items())
        assert r["vision"]["masked_rejected"]
        if r["passed"]:
            assert r["sorting_limits_ok"] and r["pickup_limits_ok"] and r["both_down"]
            assert r["first_grasp_ok"] and r["peak_min_clearance_mm"] > 20.0
            assert r["vision"]["match_accepted"] and r["vision"]["sticks_near_rim"] == 2
            assert r["physical_limits_ok"] and r["human_grip_criteria"]
            assert r["free_ms"] >= 35.0 and min(r["rise_mm"]) > 1.0
            assert r["held_to_table"] and r["continuous_grip_above_1mm"]
            assert (
                r["goal_error_mm"] < 6.0
                and r["max_rotation_deg"] < 20.0
                and r["clearance_mm"] >= 65.0
            )
    print("Near-touching pair", d["summary"], flush=True)


def check():
    validate(json.loads(OUTPUT.read_text()))


def test(jobs, n, seed, path):
    rows = []
    with ProcessPoolExecutor(jobs) as pool:
        for row in pool.map(run, cases(n, seed)):
            rows.append(row)
            if len(rows) == 1:
                json.dumps([row, summary(rows)], allow_nan=False)
            if len(rows) % 8 == 0:
                print(len(rows), summary(rows), flush=True)
    result = {"samples": n, "seed": seed, "summary": summary(rows), "cases": rows}
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    validate(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--samples", type=int, default=SAMPLES)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--output", type=Path, default=OUTPUT)
    args = p.parse_args()
    if args.check:
        check()
    else:
        test(args.jobs, args.samples, args.seed, args.output)
