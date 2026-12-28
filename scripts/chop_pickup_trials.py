"""Paired trials of the pickup controller, under independent pose and surface errors.

All four branches start from the same living state after releasing the sticks.
Only the optional stick registration and the toss vary. The RGB block estimator
always runs at the end of the turn. Ground truth is used only for scoring.
"""

import argparse
import atexit
import copy
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# Keep parallel RGB simulation off the display GPU. The same MuJoCo renderer
# and camera calibration are used for all four branches.
MESA = Path("/usr/share/glvnd/egl_vendor.d/50_mesa.json")
if MESA.exists():
    os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(MESA)
    os.environ["LIBGL_ALWAYS_SOFTWARE"] = "1"
    os.environ["LP_NUM_THREADS"] = "1"
os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
from chop_camera import Camera, free_pose
from chop_flick import measure
from chop_model import OUT
from chop_pickup import finish, grip_summary, phase, script
from chop_pickup_plan import Bench, scene
from chop_pickup_vision import WINDOW, adjust, correction, estimate, templates
from chop_trial import advance
from hand import axis

OUTPUT = OUT / "pickup_trials.json"
MODES = ("fixed", "fixed_flick", "registered", "registered_flick")
SEED = 743223
SAMPLES = 64
WORKER = None


def cases(n, seed):
    rng = np.random.default_rng(seed)
    for i in range(n):
        sticks = rng.uniform(-1.0, 1.0, (2, 3)) * [1.0, 0.5, 0.3]
        block = rng.uniform(-1.0, 1.0, 3) * [9.0, 9.0, 6.0]
        yield {
            "id": i,
            "sticks_mm_deg": sticks.tolist(),
            "block_mm_deg": block.tolist(),
            "friction": float(rng.uniform(0.23, 0.27)),
        }


def truth(b, q):
    sticks = q[58:72].reshape(2, 7)
    p = (sticks[:, :3] - b.c0) @ b.B * 1e3
    v = axis(sticks[:, 3:]) @ b.B
    return np.c_[p[:, :2], np.degrees(np.arctan2(v[:, 1], v[:, 0]))]


class Trial:
    def __init__(self):
        self.b = b = Bench()
        self.q, self.seq, self.plan, self.cmd = script(b, True)
        self.camera = Camera(scene(b.edge, b.B, b.food, True))
        with np.load(OUT / "selfserve.npz") as z:
            q = z["qpos"][8000]
        rgb, R, o = self.camera.image(q)
        self.ref = templates(b, rgb[WINDOW], R, o)
        self.nominal = truth(b, q)

    def carry(self, st, legs, flick, offset):
        b = self.b
        row = {"passed": False}
        if flick:
            h = advance(b.m, *self.seq["flick"], state=st)
            f = measure(b, h)
            row.update(free_ms=f["free_ms"], rise_mm=f["common_rise_mm"])
            if not (
                phase(b.m, h)["physical_limits_ok"]
                and f["free_ms"] >= 35.0
                and min(f["common_rise_mm"]) > 1.0
                and f["last_200ms_in_hand"]
                and f["clear_of_table_and_block"]
                and f["vertical_error_um"] < 2.0
            ):
                return {**row, "stop": "toss"}
        legs["turn"] = t = advance(b.m, *self.seq["turn"], state=st)
        if not (
            phase(b.m, t)["physical_limits_ok"] and grip_summary(b, legs)["passed"]
        ):
            return {**row, "stop": "turn"}
        fit = free_pose(*self.camera.image(st.qpos), b.food, b.Z)
        if fit is None:
            return {**row, "stop": "block_view"}
        _, r = finish(b, st, self.plan, self.cmd, fit, offset)
        row.update(
            {
                k: r[k]
                for k in (
                    "held_to_table",
                    "human_grip_criteria",
                    "physical_limits_ok",
                    "clearance_mm",
                    "goal_error_mm",
                    "max_rotation_deg",
                    "continuous_grip_above_1mm",
                )
            }
        )
        row["passed"] = bool(
            r["passed"] and r["held_to_table"] and r["max_rotation_deg"] < 20.0
        )
        if not row["passed"]:
            row["stop"] = "transfer"
        return row

    def __call__(self, case):
        b = self.b
        offset = case["block_mm_deg"]
        b.m.geom("table").friction[0] = case["friction"]
        st = b.initial(
            self.seq["slide"][0], self.q, offset=offset, sticks=case["sticks_mm_deg"]
        )
        legs = {}
        for key in ("slide", "reposition"):
            legs[key] = advance(b.m, *self.seq[key], state=st)
        early_ok = all(phase(b.m, d)["physical_limits_ok"] for d in legs.values())
        rgb, R, o = self.camera.image(st.qpos)
        crop = rgb[WINDOW].copy()
        match = estimate(b, self.ref, crop, R, o)
        # Mask a strip across both sticks. This separate negative control
        # must not yield a valid correction.
        blocked = crop.copy()
        blocked[123:186] = 0
        masked = estimate(b, self.ref, blocked, R, o)
        check = {
            **case,
            "masked_rejected": masked is None,
            "match_accepted": match is not None,
        }
        readings = None
        if match is not None:
            readings, err = match
            check.update(
                measured_delta=readings.tolist(),
                residual=err.tolist(),
                correction=correction(readings).tolist(),
                measurement_error=(
                    readings - (truth(b, st.qpos) - self.nominal)
                ).tolist(),
            )
        for use_rgb in (False, True):
            pre = copy.copy(st)
            key = "registered" if use_rgb else "fixed"
            if not early_ok or (use_rgb and readings is None):
                check[key] = check[key + "_flick"] = {
                    "passed": False,
                    "stop": "initial" if not early_ok else "stick_view",
                }
                continue
            app = self.seq["pickup"]
            if use_rgb:
                app = adjust(b, app, correction(readings))
            legs["pickup"] = d = advance(b.m, *app, state=pre)
            if (
                not phase(b.m, d)["physical_limits_ok"]
                or min(pre.qpos[[60, 67]] - b.c0[2]) < 0.080
            ):
                check[key] = check[key + "_flick"] = {"passed": False, "stop": "pickup"}
                continue
            for flick in (False, True):
                check[key + ("_flick" if flick else "")] = self.carry(
                    copy.copy(pre), legs, flick, offset
                )
        return check


def run(case):
    global WORKER
    if WORKER is None:
        WORKER = Trial()
        # Close before the display's own atexit handler terminates EGL.
        atexit.register(WORKER.camera.close)
    return WORKER(case)


def summary(rows):
    return {
        name: {
            "passed": sum(r[name]["passed"] for r in rows),
            "acquired": sum(
                r[name].get("stop") not in ("initial", "stick_view", "pickup")
                for r in rows
            ),
            "lifted_65mm": sum(r[name].get("clearance_mm", 0.0) >= 65.0 for r in rows),
        }
        for name in MODES
    }


def validate(d):
    rows = d["cases"]
    assert d["summary"] == summary(rows)
    for case, ref in zip(rows, cases(d["samples"], d["seed"]), strict=True):
        assert all(case[k] == v for k, v in ref.items())
        assert case["masked_rejected"]
        for name in MODES:
            r = case[name]
            if r["passed"]:
                assert (
                    r["continuous_grip_above_1mm"]
                    and r["clearance_mm"] >= 65
                    and r["goal_error_mm"] < 6.0
                )
                assert r["physical_limits_ok"] and r["human_grip_criteria"]
                assert r["held_to_table"] and r["max_rotation_deg"] < 20.0
                if name.endswith("flick"):
                    assert r["free_ms"] >= 35.0 and min(r["rise_mm"]) > 1.0
                if name.startswith("registered"):
                    assert case["match_accepted"]
            else:
                assert "stop" in r
    print("Paired pickup trials", d["summary"], flush=True)


def check():
    validate(json.loads(OUTPUT.read_text()))


def benchmark(n, seed, jobs, target):
    rows = []
    with ProcessPoolExecutor(jobs) as pool:
        for row in pool.map(run, cases(n, seed)):
            rows.append(row)
            if len(rows) % 8 == 0:
                print(len(rows), summary(rows), flush=True)
    data = {"samples": n, "seed": seed, "summary": summary(rows), "cases": rows}
    validate(data)
    target.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--samples", type=int, default=SAMPLES)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if args.check:
        check()
    else:
        benchmark(args.samples, args.seed, args.jobs, args.output)
