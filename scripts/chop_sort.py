"""Roll apart a nearly touching pair, then pinch, regrasp, toss and serve."""

import argparse
import os
from itertools import pairwise

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco as mj
import numpy as np
from chop_chain import connect
from chop_mat import program, rollout
from chop_mat_model import PaddedBench, pose
from chop_model import OUT, RADIUS
from chop_pickup import audit, tails
from chop_pickup_grip import PalmPads
from chop_pickup_plan import path
from hand import axis
from t800_plan import smooth

NAME = "sorted"
GAP = 8.2  # centerline spacing in mm, for 8 mm diameter shafts
BRIDGE = 820


def spacing(gap=GAP):
    return [[0.0, j * 0.5 * (gap - 42.0), 0.0] for j in (-1, 1)]


def pointing():
    """Index fingertip in the table frame and gravity-compensated joint targets."""
    pads = PalmPads()
    q = np.r_[
        0.24,
        -0.05,
        0.19,
        0.04,
        0.16,
        0.46,
        0.0,
        0.48,
        0.3,
        np.tile([0.05, 0.0, 0.1, 0.1], 2),
        0.05,
        0.08,
        0.065,
        0.2,
        0.15,
    ]
    R = pose(23.0, 0.15)
    finger = pads.pose(q, R)[1]
    pads.m.opt.gravity[:] = -9.81 * R[2]
    mj.mj_forward(pads.m, pads.d)
    target = q + pads.d.qfrc_bias[:22] / pads.m.actuator_gainprm[:22, 0]
    return q, R, finger, target


def spread(b, shift=0.0, lateral=0.0, *, sweep_ms=None):
    """Two strokes of the index finger. All XYZ waypoints describe the hand."""
    q, R, finger, target = pointing()
    # Millimetres relative to the tabletop under the pair midpoint.
    points = np.array(
        [
            [0, 0.0, 4.1, 34.0],
            [380, 0.0, 4.1, 4.75],
            [460, 0.0, 4.1, 4.75],
            [920, -1.25, 4.1 + 51.0, 4.75],
            [1190, -1.25, 4.1 + 51.0, 16.0],
            [1280, -1.25, 4.1 + 51.0, 19.0],
            [1660, 0.0, -4.1, 19.0],
            [1940, 0.0, -4.1, 4.0],
            [2020, 0.0, -4.1, 4.0],
            [2480, -1.25, -4.1 - 48.5, 4.0],
            [2750, -1.25, -4.1 - 48.5, 16.0],
            [2840, -1.25, -4.1 - 48.5, 19.0],
            [3040, -1.25, -4.1 - 48.5, 41.0],
        ]
    )
    clock = np.arange(0, 3041, 20)
    pos = points[0, 1:].copy()
    for start, end in pairwise(points):
        w = smooth((clock - start[0]) / (end[0] - start[0]))
        pos = pos + w[:, None] * (end - start)[1:]
    if sweep_ms is not None:
        # Shift only the lateral ramps. Cross the planned centerline at first
        # contact while already moving away from the other rod. Blend back
        # into the return arc between the strokes.
        end1, end2 = sweep_ms
        a = smooth((clock - 90.0) / (end1 - 90.0))
        pos[:, 1] += 51.0 * (a - smooth((clock - 460.0) / 460.0))
        arc = smooth((clock - 920.0) / 740.0)
        pos[:, 1] -= 51.0 * smooth(194.0 / (end1 - 90.0)) * (1.0 - arc)
        c = smooth((clock - 1640.0) / (end2 - 80.0))
        pos[:, 1] -= 48.5 * (c - smooth((clock - 2020.0) / 460.0))
        pos[:, 1] += 48.5 * smooth(204.0 / (end2 - 80.0)) * arc
    pos += [104.0 + shift, lateral, -4.0]
    rot = np.broadcast_to(b.B @ R, (len(clock), 3, 3))
    arm = path(b.ik, clock, b.c0 + (pos - finger) @ b.B.T * 0.001, rot, b.look)
    return arm, np.tile(target, (6080, 1)), q


def strokes(point, pinch):
    arm, u, _ = point
    press, v = pinch
    w = smooth((np.arange(0, BRIDGE, 2) - 60.0) / (BRIDGE - 120.0))[:, None]
    hand = (1 - w) * u[-1] + w * v[0]
    return {
        "roll": (arm, u),
        "reshape": (connect(arm, press, BRIDGE), hand.repeat(4, 0)),
    }


def sequence(b):
    point = spread(b)
    _, seq, plan, cmd = program(b, revised=True)
    extra = strokes(point, seq["pinch"])
    q = point[2]
    return q, {**extra, **seq}, plan, cmd


def score(b, legs, trial, data):
    """Use the actual free-joint angle and load traces to distinguish rolling and slip."""
    roll = legs["roll"]
    entry = len(legs["reach"]["ctrl"]) if "reach" in legs else 0
    prefix = entry + len(roll["ctrl"]) + len(legs["reshape"]["ctrl"])
    dt = roll["dt"]
    origin = prefix * dt * 1000
    q = data["qpos"][[0, prefix], 58:72].reshape(2, 2, 7)
    pos = (q[:, :, :3] - b.c0) @ b.B * 1000.0
    direction = axis(q[:, :, 3:]) @ b.B
    space = pos[:, 1, 1] - pos[:, 0, 1]
    movement = pos[1] - pos[0]
    loads = roll["normal_n"][:, :2]
    ticks = (np.arange(len(loads)) + entry) * dt * 1e3
    contact = []
    for j in range(2):
        when = ticks[loads[:, j, 2] > 0.005]
        if len(when) == 0:
            raise ValueError("Missing index finger contact")
        contact.append([float(when[0]), float(when[-1])])
    # The local z axes of the two capsules are their longitudinal axes.
    axial = np.sum(roll["qvel"][1:, [63, 69]], axis=0) * dt
    errors = np.abs(np.degrees(np.arctan2(direction[1, :, 1], direction[1, :, 0])))
    index_only = not np.any(np.delete(loads, 2, axis=2) > 0.005)
    start = tails(b, data["qpos"][0])
    picked = trial["pickup"]
    picked["initial_inboard_mm"] = start.tolist()
    picked["total_pull_mm"] = (start + picked["overhang_mm"]).tolist()
    picked["fully_lifted_ms"] += origin
    for key in ("first_pickup_ms", "return_to_edge_ms"):
        trial["temporary_grip"][key] += origin
    pad = np.zeros((prefix + len(data["pad_load"]), 4))
    pad[entry : entry + len(roll["ctrl"])] = roll["pad_load"]
    pad[prefix:] = data["pad_load"]
    data["pad_load"] = pad
    trial["sorting"] = {
        "duration_ms": origin,
        "center_spacing_mm": space.tolist(),
        "initial_surface_gap_mm": float(space[0] - 2 * RADIUS * 1000),
        "lateral_shift_mm": movement[:, 1].tolist(),
        "axial_rotation_deg": np.degrees(axial).tolist(),
        "signed_roll_distance_mm": (-axial * RADIUS * 1000.0).tolist(),
        "absolute_yaw_deg": errors.tolist(),
        "index_only": bool(index_only),
        "index_contact_ms": contact,
        "index_peak_n": loads[:, :, 2].max(0).tolist(),
        "peak_pad_depression_mm": float(-data["qpos"][:prefix, 79:].min() * 1000),
    }
    trial["passed"] &= bool(
        index_only
        and contact[1][1] < contact[0][0]
        and min(start) > 0
        and not loads[0].any()
        and 8.0 <= space[0] < 8.5
        and abs(space[1] - 42.0) < 1.0
        and errors.max() < 0.3
        and np.abs(movement[:, 1]).min() > 15.0
        and not legs["reshape"]["contact"][:, :2].any()
    )


def record(*, check=False, saved=False):
    b = PaddedBench()
    path = OUT / (NAME + ".npz") if check or saved else None
    result, data = rollout(b, sequence(b), path, sticks=spacing(), guided=True)
    print("Sorting", result["sorting"], flush=True)
    return audit(b, NAME, result, data, check)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--saved", action="store_true")
    args = p.parse_args()
    record(check=args.check, saved=args.saved)
