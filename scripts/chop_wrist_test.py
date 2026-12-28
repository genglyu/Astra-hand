"""Matched 45° hold versus wrist rotation, and withheld RGB visibility tests."""

import argparse
import json

import mujoco as mj
import numpy as np
from chop_camera import Camera, free_pose
from chop_confirm import CHECK_MS, EYES, segment, snapshots, stereo
from chop_model import OUT
from chop_pickup import finish, phase
from chop_pickup_plan import OFFSET
from chop_scan import NAME as OLD
from chop_trial import advance
from chop_wrist import NAME, TURN_MS, Raised, radial

TIMES = (0, 400, 800, 1250, 1550, CHECK_MS)
BASE = "wrist_test"


def replay(b, source):
    d = mj.MjData(b.m)
    d.qpos[:] = source["qpos"][0]
    mj.mj_forward(b.m, d)
    step = round(
        (json.loads((OUT / (NAME + ".json")).read_text())["exposure_ms"] - TURN_MS) * 2
    )
    for u in source["ctrl"][:step]:
        d.ctrl[:] = u
        mj.mj_step(b.m, d)
    np.testing.assert_array_equal(d.qpos, source["qpos"][step])
    return d


def hold(b, source, cam):
    d = replay(b, source)
    turn = b.turn(b.approach())
    arm = advance(b.m, *turn, state=d)
    rgb, R, org = cam.image(d.qpos)
    read = free_pose(rgb, R, org, b.food, b.Z)
    if read is None:
        raise ValueError("No block estimate on the common test scene")
    leg, stats = finish(b, d, b.carry, b.fingers, read, OFFSET)
    return leg["qpos"], {
        "turn_limits": phase(b.m, arm)["physical_limits_ok"],
        "carry_limits": stats["physical_limits_ok"],
        "clearance_mm": stats["clearance_mm"],
        "goal_error_mm": stats["goal_error_mm"],
        "held": stats["held_to_table"],
    }


def counterfactuals(pair, stationary, center):
    check = {}
    for key, mask in (
        ("table", stationary),
        ("one_eye", [(np.zeros_like(pair[0][0]), *pair[0][1:]), pair[1]]),
        ("both_eyes", [(np.zeros_like(rgb), R, o) for rgb, R, o in pair]),
    ):
        check[key] = stereo(mask, center)
    for offset in [0.0, 0.25, 0.5]:
        bad = []
        for rgb, R, o in pair:
            _y, x = np.nonzero(segment(rgb))
            block = rgb.copy()
            block[:, int(x.min() + (x.max() - x.min()) * offset) :] = 0
            bad.append((block, R, o))
        check[f"cut_{int(offset * 100)}"] = stereo(bad, center)
    check["desync"] = stereo([pair[0], stationary[1]], center)
    assert not any(r["accepted"] for r in check.values())
    return check


def assess(b, cam, q, tag, data):
    stats = {}
    prior = b.food + np.r_[0.006, -0.005, 0.0]
    for ms in TIMES:
        frame = q[2 * ms]
        pair = snapshots(cam, frame)
        if not ms:
            start = pair
        p = stereo(pair, prior)
        p["actual_rise_mm"] = float(1000 * (frame[74] - q[0, 74]))
        p["angle_deg"] = radial(b.m, frame)
        for eye, (rgb, R, o) in zip(EYES, pair, strict=True):
            key = f"{tag}_{ms}_{eye}"
            data.update({key: rgb, key + "_R": R, key + "_org": o})
        stats[str(ms)] = p
    return stats, (counterfactuals(pair, start, prior) if tag == NAME else {})


def run():
    b = Raised(end=45.0)
    cam = Camera(b.visual())
    result = {}
    data = {}
    try:
        with np.load(OUT / (NAME + ".npz")) as src:
            qfixed, result["fixed_transfer"] = hold(b, src, cam)
        for tag in (OLD, "fixed", NAME):
            q = qfixed
            if tag != "fixed":
                when = round(
                    json.loads((OUT / (tag + ".json")).read_text())["exposure_ms"]
                )
                with np.load(OUT / (tag + ".npz")) as src:
                    q = src["qpos"][2 * when :]
            result[tag], denied = assess(b, cam, q, tag, data)
            if denied:
                result["negative"] = denied
            print(
                tag,
                {
                    k: (
                        v["visible_px"],
                        round(v.get("ray_gap_mm", 0), 2),
                        round(v["actual_rise_mm"], 2),
                    )
                    for k, v in result[tag].items()
                },
                flush=True,
            )
    finally:
        cam.close()
    (OUT / (BASE + ".json")).write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    np.savez_compressed(OUT / (BASE + ".npz"), **data)
    return result


def check():
    stats = json.loads((OUT / (BASE + ".json")).read_text())
    prior = np.r_[0.462, -0.483, 1.083]
    assert (
        abs(stats["fixed"]["1250"]["angle_deg"] - 45.0) < 1.0
        and abs(stats[NAME]["1250"]["angle_deg"] - 60.0) < 1.0
    )
    with np.load(OUT / (BASE + ".npz")) as z:
        for tag in (OLD, "fixed", NAME):
            for ms in TIMES:

                def read(side, tag=tag, ms=ms):
                    key = f"{tag}_{ms}_{side}"
                    return z[key], z[key + "_R"], z[key + "_org"]

                pair = [read(side) for side in EYES]
                p = stereo(pair, prior)
                s = stats[tag][str(ms)]
                assert (
                    p["accepted"] == s["accepted"]
                    and s["visible_px"] == p["visible_px"]
                )
                if not ms:
                    start = pair
                if "ray_gap_mm" in p:
                    np.testing.assert_allclose(
                        [p["ray_gap_mm"], p["rise_mm"]],
                        [s["ray_gap_mm"], s["rise_mm"]],
                        atol=1e-8,
                    )
            if tag == NAME:
                test = counterfactuals(pair, start, prior)
                assert p["accepted"] and set(test) == set(stats["negative"])
                assert all(
                    test[k]["reason"] == v["reason"]
                    for k, v in stats["negative"].items()
                )
    print("Wrist RGB checks passed", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    if not p.parse_args().check:
        run()
    check()
