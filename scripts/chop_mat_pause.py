"""Matched duration experiment: hold, wrist pulse with a closed hand, or toss."""

import argparse
import atexit
import copy
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from chop_camera import free_pose
from chop_flick import measure
from chop_mat import REGRASP
from chop_mat_model import surface
from chop_mat_trials import OUTPUT as PREVIOUS
from chop_mat_trials import MatTrial, cases
from chop_model import OUT
from chop_pickup import finish, grip_summary, phase
from chop_pickup_vision import adjust
from chop_trial import advance

FILE = OUT / "duration.json"
MODES = ("immediate", "pause", "wrist", "flick")
WORKER = None


class MatPause(MatTrial):
    def __call__(self, case):
        b = self.b
        b.m = surface(b, k=case["stiffness"], mu=case["friction"])
        legs, st, cmd, audit = self.temporary(case, True)
        if not (
            audit["first_grasp_ok"]
            and audit["physical_limits_ok"]
            and audit["down_before_release"]
            and cmd is not None
        ):
            return {"id": case["id"], "early": True}
        app = adjust(b, self.app, cmd + REGRASP)
        legs["pickup"] = d = advance(b.m, *app, state=st)
        if not phase(b.m, d)["physical_limits_ok"]:
            return {"id": case["id"], "early": True}
        arm, hand = self.seq["flick"]
        static = np.zeros_like(arm)
        static[0] = app[0][0, -1]
        closed = np.broadcast_to(app[1][-1], hand.shape)
        results = {"id": case["id"], "early": False}
        for mode in MODES:
            s = copy.copy(st)
            flags = True
            out = {"passed": False}
            results[mode] = out
            if mode != "immediate":
                d = advance(
                    b.m,
                    static if mode == "pause" else arm,
                    hand if mode == "flick" else closed,
                    state=s,
                )
                report = measure(b, d)
                out.update(
                    free_ms=report["free_ms"],
                    axial_mm=report["axial_before_after_mm"],
                    duration_ms=round(d["dt"] * 1000 * len(d["ctrl"])),
                )
                flags = (
                    phase(b.m, d)["physical_limits_ok"]
                    and report["last_200ms_in_hand"]
                    and report["clear_of_table_and_block"]
                )
                if mode == "flick":
                    flags &= (
                        report["free_ms"] >= 35.0
                        and min(report["common_rise_mm"]) > 1.0
                        and report["vertical_error_um"] < 2.0
                    )
                else:
                    flags &= bool(np.all(d["normal_n"][:, :2].sum(2) > 0.005))
            legs["turn"] = turn = advance(b.m, *self.seq["turn"], state=s)
            flags &= (
                phase(b.m, turn)["physical_limits_ok"]
                and grip_summary(b, legs)["passed"]
            )
            out["motion_ok"] = flags
            read = free_pose(*self.camera.image(s.qpos), b.food, b.Z)
            if read is None:
                out["rejected"] = True
                continue
            leg, stats = finish(b, s, self.plan, self.cmd, read, case["block_mm_deg"])
            out.update(
                {
                    k: stats[k]
                    for k in (
                        "clearance_mm",
                        "held_to_table",
                        "goal_error_mm",
                        "max_rotation_deg",
                        "human_grip_criteria",
                        "physical_limits_ok",
                        "continuous_grip_above_1mm",
                        "shaft_swing_deg",
                        "tip_motion_mm",
                        "sticks_on_table_n",
                        "penetration_mm",
                        "unexpected_contacts",
                        "direct_hand_on_cube_n",
                        "stick_hand_contact_fraction",
                    )
                }
            )
            out["passed"] = bool(
                flags
                and stats["passed"]
                and stats["held_to_table"]
                and stats["max_rotation_deg"] < 20.0
            )
            out["peak_speed_fraction"] = phase(b.m, leg)["peak_speed_fraction"]
        return results


def run(case):
    global WORKER
    if WORKER is None:
        WORKER = MatPause()
        atexit.register(WORKER.camera.close)
    return WORKER(case)


def summary(rows):
    return {
        mode: {
            "passed": sum(r.get(mode, {}).get("passed", False) for r in rows),
            "held_to_table": sum(
                r.get(mode, {}).get("held_to_table", False) for r in rows
            ),
            "human_grip": sum(
                r.get(mode, {}).get("human_grip_criteria", False) for r in rows
            ),
            "lifted_65mm": sum(
                r.get(mode, {}).get("clearance_mm", 0.0) >= 65.0 for r in rows
            ),
        }
        for mode in MODES
    }


def validate(result, ref):
    assert result["summary"] == summary(result["cases"])
    assert result["seed"] == ref["seed"] and result["samples"] == ref["samples"]
    for row, original in zip(result["cases"], ref["cases"], strict=True):
        assert row["id"] == original["id"]
        if row["early"]:
            assert not original["rgb_flick"]["passed"]
            continue
        for key in MODES[1:]:
            d = row[key]
            assert d["duration_ms"] == 550
            if d["passed"]:
                assert (
                    d["motion_ok"]
                    and d["physical_limits_ok"]
                    and d["human_grip_criteria"]
                )
                assert (
                    d["goal_error_mm"] < 6.0
                    and d["held_to_table"]
                    and d["max_rotation_deg"] < 20.0
                )
                assert d["clearance_mm"] >= 65.0 and d["continuous_grip_above_1mm"]
                if key != "flick":
                    assert d["free_ms"] == 0.0
        for mode, key in [("immediate", "rgb"), ("flick", "rgb_flick")]:
            for name, value in original[key].items():
                if name in row[mode]:
                    assert row[mode][name] == value, (row["id"], mode, name)
    print("Matched duration", result["summary"], flush=True)


def check():
    validate(json.loads(FILE.read_text()), json.loads(PREVIOUS.read_text()))


def compare(jobs):
    ref = json.loads(PREVIOUS.read_text())
    rows = []
    with ProcessPoolExecutor(jobs) as pool:
        for row in pool.map(run, cases(ref["samples"], ref["seed"])):
            rows.append(row)
            if len(rows) % 8 == 0:
                print(len(rows), summary(rows), flush=True)
    result = {
        "seed": ref["seed"],
        "samples": ref["samples"],
        "summary": summary(rows),
        "cases": rows,
    }
    validate(result, ref)
    FILE.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--jobs", type=int, default=6)
    args = p.parse_args()
    if args.check:
        check()
    else:
        compare(args.jobs)
