"""The nesting phase of Cups and Balls, with two like balls and two open cups.

The far cup covers the ball atop the near cup. The fingers release, move
down and lift both cups by the lower one. A second ball was under it all along.
"""

import argparse

import numpy as np
from cup_vision import ball, masks, register, wrist_read
from magic_cups_model import (
    FAR,
    HT,
    NEAR,
    ORD,
    ORIGIN,
    PITCH,
    RAD,
    TOP,
    UP,
    G,
    R,
    model,
)
from magic_cups_plan import plan, start
from magic_model import OUT
from magic_record import archive
from magic_vision import Eye, palm_pose
from scipy.spatial.transform import Rotation
from t800_trial import simulate
from wrist_preflight import require_alignment
from wrist_sensor import LOW, RIG, P, Reader, spec

NAME = "cups"
IMAGES = {"lift": 1510, "approach": 2000, "cover": 2700, "regrip": 3600, "reveal": 4100}


def measure(m, r, hits):
    n = round(0.001 / m.opt.timestep)
    q = r["qpos"][:, 58:].reshape(-1, 4, 7)
    pos = (q[:, :, :3] - ORIGIN) @ UP * 1000.0
    # All heights are measured above the table. The cups' body origins
    # sit on the lip plane, not at the center of mass.
    low, high, seen, hidden = pos.transpose(1, 0, 2)
    tilt = np.degrees(
        np.arccos((1.0 - 2.0 * np.sum(q[:, :2, 4:6] ** 2, axis=2)).clip(-1, 1))
    )
    f = r["normal_n"]
    held1 = slice(1190 * n, 2350 * n)
    held2 = slice(3900 * n, 5060 * n)
    both = slice(2860 * n, None)
    delta = high[both] - low[both]
    radius = float(m.geom("seen").size[0] * 1e3)
    lift = float(high[held1, 2].max())
    pair = float(low[held2, 2].max())
    opening = r["contact"][2940 * n : 3260 * n].any(axis=1)
    grip1 = float(np.mean(np.all(f[held1, 1, 1:4] > 0.03, axis=1)))
    grip2 = float(np.mean(np.all(f[held2, 0, 1:4] > 0.03, axis=1)))
    other = float(f[:, :, [0, 4, 5]].max())
    pad = float(f[:, :2].max())
    gap = float(np.abs(delta[:, 2] - PITCH).max())
    center = float(np.linalg.norm(delta[:, :2], axis=1).max())
    error = float(np.linalg.norm(low[-1, :2] - high[0, :2]))
    quiet = float(np.linalg.norm(pos[-350 * n :] - pos[-1], axis=2).max())
    moving = float(np.linalg.norm(seen[:, :2] - low[:, :2], axis=1).max())
    stationary = float(np.linalg.norm(hidden - hidden[0], axis=1).max())
    edge = float(np.abs(seen[:, 2] - low[:, 2] - HT - radius).max())
    first = Rotation.from_quat(q[both, 1, 3:], scalar_first=True)
    ball_in_cover = first.inv().apply(q[both, 2, :3] - q[both, 1, :3]) * 1000.0
    headroom = float(TOP - radius - ball_in_cover[:, 2].max())
    overlap = r["penetration_m"].max(0) * 1e3
    passed = bool(
        lift > 91.0
        and pair > 85.0
        and error < 4.0
        and edge < 1.6
        and moving < 14.0
        and stationary < 0.6
        and tilt.max() < 3.0
        and gap < 2.0
        and center < 1.2
        and headroom > 2.0
        and quiet < 0.18
        and not opening.any()
        and grip1 > 0.95
        and grip2 > 0.95
        and other < 1e-5
        and pad < 7.0
        and not r["contact"][:, 2:].any()
        and not r["contact"][held2, 1].any()
        and not any(hits.values())
        and np.all(overlap < [0.25, 0.24, 0.25, 0.25])
    )
    info = {
        "passed": passed,
        "cup_mass_g": float(m.body("lower").mass[0] * 1e3),
        "ball_mass_g": float(m.body("seen").mass[0] * 1e3),
        "ball_radius_mm": radius,
        "cup_height_mm": HT,
        "lip_flat_to_flat_mm": 2 * R,
        "single_lift_mm": lift,
        "pair_lift_mm": pair,
        "tilt_peak_deg": float(tilt.max()),
        "peak_digit_load_n": pad,
        "first_three_tip_fraction": grip1,
        "second_three_tip_fraction": grip2,
        "regrip_free_interval_ms": float((~opening).sum() / n),
        "peak_palm_ring_pinky_n": other,
        "unwanted_contact_steps": hits,
        "nested_pitch_end_mm": float(delta[-1, 2]),
        "pitch_error_peak_mm": gap,
        "stack_horizontal_error_peak_mm": center,
        "final_base_error_mm": error,
        "settling_motion_mm": quiet,
        "upper_ball_relative_drift_mm": moving,
        "upper_ball_vertical_error_mm": edge,
        "clearance_above_ball_mm": headroom,
        "table_ball_motion_mm": stationary,
        "ball_count": 2,
        "cup_count": 2,
    }
    return info, {"table_mm": pos, "tilt": tilt}


def perform(
    *,
    saved=None,
    register_head=True,
    watch=True,
    near=NEAR,
    far=FAR,
    spin=(0.0, 0.0),
    ball_shift=(0.0, 0.0),
    pad=1.35,
    grip=1.44,
    **kwargs,
):
    m = model(**kwargs)
    n = round(0.001 / m.opt.timestep)
    cmd = {"pad": pad, "grip": grip}
    path, u, hand = plan(m, **cmd)
    # Only initial conditions use the actual offsets or unknown spin.
    d = start(
        m,
        path,
        hand,
        near=near,
        far=far,
        r=kwargs.get("r", RAD),
        spin=spin,
        ball_shift=ball_shift,
    )

    def visual():
        return model(True, **kwargs)

    eye = Eye(m, visual, saved)
    observations = {}
    raw = {}
    cam = None
    check_near, check_far = NEAR, FAR
    hits = {
        "arm_or_hand_table": 0,
        "camera": 0,
        "hidden_ball_not_on_table": 0,
        "upper_ball_other_than_base": 0,
    }
    types = np.zeros(m.ngeom, dtype=int)
    for k, name in enumerate(ORD, 1):
        types[m.geom_bodyid == m.body(name).id] = k
    types[m.geom("table").id] = 5
    types[m.geom_bodyid == m.body(RIG).id] = 6

    def contacts(i, state):
        ij = types[state.contact.geom]
        for key, test in zip(
            hits,
            (
                (ij == 0).any(1) & (ij == 5).any(1),
                (ij == 6).any(1),
                (ij == 4).any(1) & ~(ij == 5).any(1),
                (ij == 3).any(1) & ~(ij == 1).any(1),
            ),
            strict=True,
        ):
            hits[key] += int(test.any())

    def observe(q, key):
        tag = "wrist_" + key
        img = cam.read(q) if cam is not None else saved[tag]
        raw[tag] = img
        h = wrist_read(
            img,
            palm_pose(m, q),
            check_near,
            key,
            origin=LOW if kwargs.get("low") else P,
        )
        observations[key] = {"ms": IMAGES[key], **h}
        if key in ("lift", "regrip", "reveal") and not h["cup"]["accepted"]:
            raise ValueError("Cannot confirm cup silhouette at " + key)
        if key == "reveal" and not h["ball"]["accepted"]:
            raise ValueError("No reliable wrist sighting after lifting both cups")

    try:
        if register_head:
            rgb, rot, org = eye.read(d.qpos, "before")
            entry = register(rgb, rot, org)
            check_near, check_far = [
                np.array(entry[k]["base_m"]) for k in ("near", "far")
            ]
            observations["before"] = entry
            # The head image changes the path, not the initial state.
            path, u, _ = plan(m, near=check_near, far=check_far, **cmd)
            np.testing.assert_array_equal(
                path[0, 0, np.r_[:34, 56:58]], d.qpos[np.r_[:34, 56:58]]
            )
        if watch and saved is None:
            cam = Reader(visual())
        gates = (
            {n * t: lambda q, key=key: observe(q, key) for key, t in IMAGES.items()}
            if watch
            else {}
        )
        trial = simulate(m, ORD, None, u, path, state=d, guard=gates, monitor=contacts)
        if watch:
            rgb, rot, org = eye.read(trial["qpos"][-1], "after")
            observations["after"] = ball(
                masks(rgb)[1], rot, org, check_near + 0.001 * G * RAD
            )
            if not observations["after"]["accepted"]:
                raise ValueError("Ball not confirmed on the table")
    finally:
        if cam:
            cam.close()
        eye.close()
    errors = (
        np.linalg.norm(np.stack([check_near - near, check_far - far]), axis=1) * 1000.0
    )
    info, extra = measure(m, trial, hits)
    info.update(camera=spec(m), readings=observations, registration_mm=errors.tolist())
    if watch:
        for key in ("reveal", "after"):
            j = IMAGES[key] * n if key == "reveal" else -1
            value = observations[key]["ball"] if key == "reveal" else observations[key]
            value["audit_mm"] = float(
                np.linalg.norm(value["world_m"] - trial["qpos"][j, 79:82]) * 1000.0
            )
    extra.update(eye.photos)
    extra.update(raw)
    return m, trial, info, extra


def record(*, check=False, saved=False):
    require_alignment(fresh=not (check or saved))
    src = np.load(OUT / (NAME + ".npz")) if check or saved else None
    try:
        _, trial, stats, extra = perform(saved=src)
    finally:
        if src is not None:
            src.close()
    print(stats, flush=True)
    return archive(NAME, model(True), trial, stats, extra, check)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--saved", action="store_true")
    record(**vars(parser.parse_args()))
