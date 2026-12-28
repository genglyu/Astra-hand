"""Hand a single free coin from one Wave to the other, gated by two RGB wrists.

An image of a coin between fingertips does not prove contact. Before
releasing, require a stable, encoder-estimated receiving aperture around
the known disk and a measurable difference from the empty-hand response.
Contact forces and coin truth are evaluated only after the last command.
"""

import argparse
from contextlib import nullcontext

import mujoco as mj
import numpy as np
from dual_drop import Withheld
from dual_trial import MIRROR, NQ, RANGES, SIDES, archive, local, model, simulate
from dual_vision import Pair, extrinsics, observe
from magic_drop_plan import EDGE
from magic_model import OUT
from pass_plan import plan
from wrist_drop import offscreen
from wrist_profile import DIAMETER, DISK
from wrist_review import pair

NAMES = {"left": "passleft", "right": "passright"}
WINDOWS = ((80, 150), (1080, 1160), (1760, 1840), (2180, 2260), (3930, 4190))
STEPS = ("start", "close", "release", "separate", "hold")
EXTRAS = (0, 520, 1520, 2010, 2540, 2940, 3460, 4520)
# Reference gap measured in the model during the empty-hand pass, verified
# separately at 4, 8 and 16 kHz. Calibrate this on each physical hand.
EMPTY_MM = 27.32
BALANCED_EMPTY_MM = 27.43


class Deferred(Withheld):
    def __init__(self, step, trace):
        super().__init__("Insufficient evidence for " + step)
        self.step = step
        self.trace = trace


def aperture(m, encoders, side):
    if encoders.shape != (NQ,):
        raise ValueError("Encoder channels only")
    d = mj.MjData(m)
    d.qpos[:NQ] = encoders
    mj.mj_kinematics(m, d)
    B = MIRROR if side == "left" else np.eye(3)
    points = []
    for i, k in enumerate(("thumb", "index")):
        b = d.body(side + "_" + k + "_DP")
        points.append(b.xpos * 1e3 + b.xmat.reshape(3, 3) @ B @ EDGE[i])
    return float(np.linalg.norm(points[1] - points[0]))


def aperture_ok(first, last, empty=EMPTY_MM):
    return bool(
        max(abs(first - DIAMETER), abs(last - DIAMETER)) < 0.18
        and abs(first - last) < 0.12
        and last - empty > 0.38
    )


def consistent(m, encoders, readings):
    if not all(readings[k]["phase"] == "pinch" for k in SIDES):
        return {"accepted": False, "reason": "one or both outlines uncertain"}
    xyz = []
    normals = []
    for side, (p, A, _, _) in zip(SIDES, extrinsics(m, encoders), strict=True):
        r = readings[side]
        xyz.append(p + A @ r["center_mm"])
        normals.append(A @ r["normal"])
    distance = float(np.linalg.norm(xyz[0] - xyz[1]))
    angle = float(
        np.degrees(np.arccos(np.clip(abs(normals[0] @ normals[1]), 0.0, 1.0)))
    )
    return {
        "accepted": distance < 1.5 and angle < 6.0,
        "center_difference_mm": distance,
        "normal_angle_deg": angle,
    }


def evaluate(m, r, receiver):
    k = SIDES.index(receiver)
    n = round(0.001 / m.opt.timestep)
    f = r["loads"]
    q = r["qpos"]
    giver = f[:, 1 - k, 1:3]
    taker = f[:, k, 1:3]
    both = np.minimum(giver.min(1), taker.min(1)) > 0.03
    grouped = np.diff(np.r_[0, both.astype(int), 0])
    start = np.flatnonzero(grouped == 1)
    end = np.flatnonzero(grouped == -1)
    if len(start):
        a = np.argmax(end - start)
        joint = [float(start[a] / n), float(end[a] / n)]
    else:
        joint = [0.0, 0.0]
    moved = 1000.0 * np.linalg.norm(q[-1, NQ : NQ + 3] - q[0, NQ : NQ + 3])
    rel = local(q, r["palm"][:, k])
    side_matrix = MIRROR if k else np.eye(3)
    xyz = rel[:, :3] @ side_matrix * 1e3
    delta = np.linalg.norm(xyz - DISK, axis=1)
    maximum = float(np.max(delta[2180 * n :]))
    settled = float(np.linalg.norm(xyz[-300 * n :] - xyz[-1], axis=1).max())
    other = float(f[:, :, [0, 3, 4, 5]].max())
    # Continuous support from gripping pairs. At least one loaded pair
    # must be present after the short initial compression transient.
    gap = int(np.sum(np.maximum(giver.min(1), taker.min(1))[120 * n :] <= 0.01))
    peak = float(f.max())
    hold = float(taker[2220 * n :].min())
    original = float(giver[120 * n : 1650 * n].min())
    clear = not giver[2220 * n :].any()
    sensor = offscreen(m, q, range(1130, 3451))
    passed = bool(
        original > 0.05
        and hold > 0.05
        and clear
        and joint[1] - joint[0] > 100.0
        and gap == 0
        and other < 1.0e-6
        and peak < 3.0
        and not r["other_contacts"]
        and r["overlap_m"].max() * 1e3 < 0.08
        and moved > 80.0
        and maximum < 1.5
        and settled < 0.2
        and sensor["checked_ms"] == sensor["outside_both"]
    )
    return {
        "passed": passed,
        "action": "fingertip transfer",
        "receiver": receiver,
        "head_audit": sensor,
        "shared_load_ms": joint[1] - joint[0],
        "shared_window_ms": joint,
        "unsupported_steps": gap,
        "receiving_pair_min_n": hold,
        "initial_pair_min_n": original,
        "other_digits_or_palm_n": other,
        "peak_digit_n": peak,
        "donor_clear": clear,
        "translation_mm": float(moved),
        "max_center_error_after_transfer_mm": maximum,
        "last_300ms_drift_mm": settled,
        "final_median_thumb_index_n": np.median(taker[-300 * n :], axis=0).tolist(),
    }, {"receiver_local_mm": rel[:, :3] * 1000.0}


def perform(
    receiver="left",
    *,
    saved=None,
    inspect=True,
    angle=9.0,
    compensation=1.0,
    preload=0.38,
    arm_bias=None,
    balanced=False,
    refine=False,
    mask=(),
    override=None,
    **config,
):
    k = SIDES.index(receiver)
    donor = SIDES[1 - k]
    m = model(**config)
    n = round(0.001 / m.opt.timestep)
    d, p, u = plan(
        m,
        receiver,
        angle=angle,
        compensation=compensation,
        preload=preload,
        arm_bias=arm_bias,
        balanced=balanced,
    )
    empty_mm = BALANCED_EMPTY_MM if balanced else EMPTY_MM
    if refine:
        from pass_refine import refit as readout
    else:
        readout = observe
    trials = Pair(lambda: model(True, **config), saved=saved)
    stamps = {t: (i, w) for i, w in enumerate(WINDOWS) for t in w}
    records = {}
    used = {}
    # Simulation halts before a withheld segment. Keep explicit default
    # hand references that cannot squeeze or release until the evidence arrives.
    start = np.repeat(u[:1], len(u), axis=0)
    secured = u.copy()
    secured[:, RANGES[1 - k]] = start[:, RANGES[1 - k]]
    allow = []

    def gate(q, t):
        i, (a, b) = stamps[t]
        who = [donor] if i == 0 else SIDES if i in (1, 2) else [receiver]
        enc = q[:NQ]
        row = {"ms": t}
        for side in who:
            im = trials.read(q, side, t)
            if (side, t) in mask:
                im = np.zeros_like(im)
            if override is not None:
                im = override(side, t, im)
            used[side, t] = im
            row[side] = readout(im, side)
        if i in (1, 2):
            row["comparison"] = consistent(m, enc, row)
        if i >= 2:
            row["span_mm"] = aperture(m, enc, receiver)
        records[t] = row
        if t != b:
            return
        valid = all(
            not np.array_equal(used[side, a], used[side, b])
            and pair(records[a][side], records[b][side], "pinch")
            for side in who
        )
        if i in (1, 2):
            valid &= all(records[j]["comparison"]["accepted"] for j in (a, b))
        if i == 2:
            row["span_confirmed"] = aperture_ok(
                records[a]["span_mm"], records[b]["span_mm"], empty_mm
            )
            valid &= row["span_confirmed"]
        if i > 2:
            valid &= all(abs(records[j]["span_mm"] - DIAMETER) < 0.25 for j in (a, b))
        if not valid:
            raise Deferred(STEPS[i], list(records.values()))
        allow.append(STEPS[i])
        if i == 1:
            np.testing.assert_array_equal(start[: 1240 * n], secured[: 1240 * n])
            return (1240 - b) * n, secured[1240 * n :]
        if i == 2:
            np.testing.assert_array_equal(u[: 1890 * n], secured[: 1890 * n])
            return (1890 - b) * n, u[1890 * n :]

    try:
        r = simulate(
            m, d, p, start, guard={t * n: lambda q, t=t: gate(q, t) for t in stamps}
        )
        np.testing.assert_array_equal(r["ctrl"][:, :44], u)
        if inspect:
            for t in sorted((*stamps, *EXTRAS)):
                for side in SIDES:
                    if (side, t) not in used:
                        trials.read(r["qpos"][t * n], side, t)
    finally:
        trials.close()
    stats, extra = evaluate(m, r, receiver)
    stats.update(
        observations=list(records.values()), approved=allow, empty_span_mm=empty_mm
    )
    return m, r, stats, extra | trials.images


def record(receiver, check=False):
    name = NAMES[receiver]
    with np.load(OUT / (name + ".npz")) if check else nullcontext() as src:
        _, r, info, extra = perform(receiver, saved=src)
    print(receiver, {k: v for k, v in info.items() if k != "observations"}, flush=True)
    return archive(name, model(True), r, info, extra, check)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "receiver", choices=["left", "right", "both"], default="both", nargs="?"
    )
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    for k in ("left", "right") if args.receiver == "both" else [args.receiver]:
        try:
            record(k, args.check)
        except Deferred as e:
            print(e.step, e.trace[-2:])
            raise
