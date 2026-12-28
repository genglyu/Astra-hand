"""Continuous soft-surface pickup, temporary rest at the rim, toss and transfer."""

import argparse

import numpy as np
from chop_camera import free_pose
from chop_chain import connect
from chop_flick import impulse
from chop_mat_model import PaddedBench, pinch
from chop_model import LENGTH, OUT, RADIUS
from chop_pickup import audit, camera_frame, collect, finish
from chop_pickup_plan import OFFSET
from chop_pickup_vision import adjust
from chop_trial import advance
from hand import axis
from t800_plan import smooth

NAME = "runner"
# These are calibration offsets (mm, mm, degrees) for the circular rods after
# the temporary pickup. The controller never reads shaft poses or contact forces.
REGRASP = np.array([0.0, -0.32, 1.18])
# Leave extra room between the pinky and the block. The controller targets
# a slightly stronger initial grip, with less vertical compression.
REVISED = {
    "shift": -9.5,
    "grip": (1.10, 1.10, 1.05, 1.05),
    "lower": 0.72,
    "h": 33.0,
    "align": (0.0, 0.0, 0.72),
}


def program(b, design=None, *, revised=False, **placement):
    settings = (REVISED if revised else {}) | placement
    press, u, q = pinch(b, design, **settings)
    app = b.approach()
    span = 1700
    bridge = connect(press, app[0], span)
    w = smooth((np.arange(0, span, 2) - 500.0) / (span - 700.0))[:, None]
    hand = (1.0 - w) * u[-1] + w * app[1][0]
    turn = b.turn(app)
    legs = {
        "pinch": (press, u),
        "reposition": (bridge, hand.repeat(4, 0)),
        "pickup": adjust(b, app, REGRASP),
        "flick": impulse(b, app),
        "turn": turn,
    }
    return q, legs, b.transfer(turn[0]), b.close()


def measure(b, d):
    """Analyze free-space motion of the lower point of each capsule, not just its center."""
    q = d["qpos"][:, 58:72].reshape(-1, 2, 7)
    t = d["dt"] * 1.0e3
    z = (
        q[:, :, :3][:, :, 2]
        - RADIUS
        - np.abs(axis(q[:, :, 3:])[:, :, 2]) * (LENGTH * 0.5 - RADIUS)
    )
    clearance = (z - b.edge[2]) * 1000
    contact = d["contact_force"][:, 2:4]
    clear = (clearance[:-1].min(1) > 1.0) & ~(contact > 0.001).any(1)
    changes = np.flatnonzero(np.diff(np.r_[False, clear, False])).reshape(-1, 2)
    a, end = (
        changes[(changes[:, 1] - changes[:, 0]).argmax()] if len(changes) else (0, 0)
    )
    loads = d["normal_n"][:, [1, 1, 0, 0], [2, 3, 4, 5]]
    secure = bool(end > a and (loads[a:end] > 0.005).all())
    distance = (q[a, :, :3] - q[end, :, :3]) @ b.B[:, 0] * 1000
    sink = -d["qpos"][:, 79:] * 1000
    first_release = np.flatnonzero((loads[end:] < 0.005).any(1))
    table = np.flatnonzero((contact[end:] > 0.001).all(1))
    down = bool(len(table) and len(first_release) and table[0] <= first_release[0])
    return {
        "first_pickup_ms": float(a * t),
        "return_to_edge_ms": float(end * t),
        "both_clear_1mm_ms": float((end - a) * t),
        "peak_min_clearance_mm": float(clearance.min(1).max()),
        "airborne_motion_mm": distance.tolist(),
        "both_held_while_clear": secure,
        "both_supported_before_release": down,
        "hand_contact_peak_n": loads.max(0).tolist(),
        "finger_on_pad_peak_n": d["pad_load"].max(0).tolist(),
        "peak_indentation_mm": float(sink.max(initial=0.0)),
        "peak_indentation_first_pinch_mm": float(sink[:1800].max(initial=0.0)),
        "indentation_at_1_5s_mm": float(sink[3000].max(initial=0.0)),
        "first_grasp_ok": bool(
            secure
            and end - a >= 2000
            and min(distance) > 95.0
            and clearance.min(1).max() > 20.0
        ),
    }


def rim_reference(b):
    """Map an independent calibration pose to this bench's passive mesh."""
    with np.load(OUT / "runner.npz") as z:
        ref = z["qpos"][10480]
        if np.array_equal(b.grid[0], z["grid_x"]) and np.array_equal(
            b.grid[1], z["grid_y"]
        ):
            return ref
    neutral = np.zeros(b.m.nq)
    neutral[:79] = ref[:79]
    return neutral


def rollout(
    b,
    steps,
    saved=None,
    offset=OFFSET,
    sticks=((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
    *,
    guided=False,
    initial=None,
    verify=None,
    photo_before_turn=False,
):
    q, seq, plan, cmd = steps
    st = (
        initial
        if initial is not None
        else b.initial(next(iter(seq.values()))[0], q, offset, sticks)
    )
    assert not st.qvel.any() and st.time == 0
    legs = {}
    images = {}
    block_view = None
    for name, (arm, u) in seq.items():
        if photo_before_turn and name == "turn":
            block_view = camera_frame(b, st, saved)
            optical_ms = round(st.time * 1e3)
        if guided and name == "pickup":
            registration_ms = round(st.time * 1e3)
            from chop_registered import read_pair, views

            images = views(b, rim_reference(b), st.qpos, saved)
            delta, note = read_pair(b, images)
            arm, u = adjust(b, b.approach(), REGRASP + delta)
        legs[name] = advance(b.m, arm, u, state=st, indent=name in ("roll", "pinch"))
    photo, R, org = block_view if block_view is not None else camera_frame(b, st, saved)
    read = free_pose(photo, R, org, b.food, b.Z)
    if read is None:
        raise ValueError("No usable block silhouette")
    legs["transfer"], result = finish(b, st, plan, cmd, read, offset, verify=verify)
    trial, data = collect(b, legs, st, offset, photo, R, org, read, result)
    if photo_before_turn:
        trial["camera"]["time_ms"] = optical_ms
    if guided:
        trial["registration"] = dict(note, time_ms=registration_ms)
        data.update(images)
    trial["pickup"]["total_pull_mm"] = trial["pickup"].pop("slide_mm")
    pinch_info = measure(b, legs["pinch"])
    trial["temporary_grip"] = pinch_info
    trial["runner"] = {
        "shape": "independent vertical cells with elastic neighbor links",
        "thickness_mm": 10.0,
        "area_mm": [float(np.ptp(g) * 1000) for g in b.grid],
        "cells": int(b.m.nq - 79),
        "couplings": b.m.ntendon,
        "pad_slide_friction": float(b.m.geom("pad_0_0").friction[0]),
        "stiffness_n_per_m_per_64mm2": b.options.get("k", 28.0),
        "order": ["index", "middle", "ring", "pinky"],
    }
    trial["passed"] &= (
        pinch_info["first_grasp_ok"]
        and pinch_info["both_supported_before_release"]
        and 0.0 < pinch_info["peak_indentation_mm"] < 9.2
    )
    data.update(grid_x=b.grid[0], grid_y=b.grid[1], pad_load=legs["pinch"]["pad_load"])
    if "roll" in legs:
        from chop_sort import score

        score(b, legs, trial, data)
    return trial, data


def record(*, check=False, saved=False, guided=False):
    name = "guided" if guided else NAME
    path = OUT / (name + ".npz") if check or saved else None
    if guided:
        from chop_mat_trials import SEED, cases

        case = next(cases(1, SEED))
        b = PaddedBench(k=case["stiffness"], mu=case["friction"])
        summary, data = rollout(
            b,
            program(b, revised=True),
            path,
            case["block_mm_deg"],
            case["sticks_mm_deg"],
            guided=True,
        )
        summary["registration"]["source"] = case
    else:
        b = PaddedBench()
        summary, data = rollout(b, program(b), path)
    print("Temporary grasp", summary["temporary_grip"], flush=True)
    return audit(b, name, summary, data, check)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--saved", action="store_true")
    p.add_argument(
        "--guided",
        action="store_true",
        help="Use the revised pinch and a second RGB correction at the rim.",
    )
    args = p.parse_args()
    record(check=args.check, saved=args.saved, guided=args.guided)
