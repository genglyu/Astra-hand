"""Record a one-shot RGB-guided pick, and independently reproduce its drive trace."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import argparse
import hashlib
import json

import mujoco as mj
import numpy as np
from chop_camera import FOV, SIZE, Camera, estimate, free_pose
from chop_design import GRIP, TAIL_GRIP
from chop_model import EDGE, LENGTH, MASS, OUT, RADIUS, WEIGHT
from chop_trial import BALANCED, LANDING, TAIL, Station, evaluate
from PIL import Image
from t800_record import prove

OFFSET = (7.0, -8.0)
TRIAL = OUT / "pick.npz"
CARD = OUT / "pick.json"
COLUMNS = (
    "qpos",
    "ctrl",
    "palm",
    "tips",
    "contact_force",
    "contact_depth",
    "normal_n",
    "penetration_m",
    "torque_nm",
    "center",
    "goal",
    "offset",
    "shift",
    "table",
    "dt",
    "clearance_mm",
    "gap_mm",
    "height_mm",
    "tip_motion_mm",
    "axis_swing_deg",
)


def meta(m, d, grip=GRIP):
    r = evaluate(m, d)
    r.update(
        model="T800 Pro + Sharpa Wave 01",
        mujoco=mj.__version__,
        gravity=m.opt.gravity.tolist(),
        fixed_pelvis=True,
        actuators=m.nu,
        free_bodies=m.njnt - 58,
        prop_equality_constraints=m.neq,
        controller_sensors=m.nsensor,
        input="one calibrated left head RGB frame at reset, known plane and edge length, then joint servo",
        duration_s=len(d["ctrl"]) * d["dt"],
        step_s=m.opt.timestep,
        hand_target_hz=500,
        stick_length_mm=LENGTH * 1000,
        stick_diameter_mm=RADIUS * 2000,
        stick_mass_g=MASS * 1000,
        cube_edge_mm=EDGE * 1000,
        cube_mass_g=WEIGHT * 1000,
        grip_sha256=hashlib.sha256(grip.read_bytes()).hexdigest(),
        control_sha256=hashlib.sha256(d["ctrl"].tobytes()).hexdigest(),
        camera_fovy_deg=FOV,
        camera_resolution=list(SIZE),
    )
    return r


PLANS = {"pick": {}, "landing": LANDING, "balanced": BALANCED, "tail": TAIL}


def paths(profile):
    return OUT / (profile + ".npz"), OUT / (profile + ".json")


def photograph(profile):
    return OUT / ("tail_head.png" if profile == "tail" else "head.png")


def execute(scene, profile, read):
    shift = (read["center"] - scene.prior)[:2]
    d = scene.run(OFFSET, shift, read.get("yaw_deg", 0.0))
    r = meta(scene.m, d, TAIL_GRIP if profile == "tail" else GRIP)
    if profile != "pick":
        r[profile] = json.loads(json.dumps(PLANS[profile]))
    if profile == "tail":
        r.update(
            yaw_command_deg=read["yaw_deg"],
            contour_rms_px=read["error_px"],
            advanced_mm=float(scene.ctrl["advance_mm"]),
            inclination_rad=float(scene.ctrl["tilt"]),
        )
    return d, r


def record(profile="pick"):
    from t800_trial import initial

    trial, card = paths(profile)
    scene = Station(visual=True, **PLANS[profile])
    if profile in ("pick", "tail"):
        cam = Camera(scene.m)
        try:
            fit, photo = scene.locate(OFFSET, cam)
        finally:
            cam.close()
        if profile == "tail":
            fit = free_pose(
                photo["rgb"], photo["rotation"], photo["camera"], scene.prior, scene.Z
            )
    else:
        # Reuse exactly the same image for all paired controllers.
        reset = initial(scene.m, scene.opening(OFFSET), scene.plan)
        eye = reset.body("LINK_O2S_LEFT_RGB")
        photo = {
            "rgb": np.array(Image.open(OUT / "head.png")),
            "rotation": eye.xmat.reshape(3, 3).copy(),
            "camera": eye.xpos.copy(),
        }
        fit = estimate(
            photo["rgb"], photo["rotation"], photo["camera"], scene.prior, scene.Z
        )
    if fit is None:
        raise RuntimeError("Initial block silhouette failed validation")
    d, r = execute(scene, profile, fit)
    if not r["passed"] or r["max_rotation_deg"] > 20.0:
        raise RuntimeError(r)
    prove(scene.m, d["qpos"], d["ctrl"])
    OUT.mkdir(exist_ok=True, parents=True)
    if profile in ("pick", "tail"):
        Image.fromarray(photo["rgb"]).save(photograph(profile))
    np.savez_compressed(
        trial,
        **{k: d[k] for k in COLUMNS},
        eye_R=photo["rotation"],
        eye_org=photo["camera"],
        observation=fit["uv"],
        outline=fit["outline"],
    )
    card.write_text(json.dumps(r, indent=2) + "\n")
    print(
        "Recorded",
        trial,
        "and verified all poses from the 58 actuator commands.",
        flush=True,
    )


def check(full=False, profile="pick"):
    from t800_trial import initial

    trial, card = paths(profile)
    scene = Station(visual=True, **PLANS[profile])
    r = json.loads(card.read_text())
    with np.load(trial) as z:
        img = np.array(Image.open(photograph(profile)))
        d = initial(scene.m, scene.opening(OFFSET), scene.plan)
        np.testing.assert_array_equal(d.qpos, z["qpos"][0])
        optical = d.body("LINK_O2S_LEFT_RGB")
        np.testing.assert_array_equal(optical.xmat.reshape(3, 3), z["eye_R"])
        np.testing.assert_array_equal(optical.xpos, z["eye_org"])
        detect = free_pose if profile == "tail" else estimate
        read = detect(img, z["eye_R"], z["eye_org"], scene.prior, scene.Z)
        assert read is not None
        shift = (read["center"] - scene.prior)[:2]
        np.testing.assert_array_equal(shift, z["shift"])
        np.testing.assert_array_equal(read["outline"], z["outline"])
        np.testing.assert_array_equal(read["uv"], z["observation"])
        assert (
            detect(np.zeros_like(img), z["eye_R"], z["eye_org"], scene.prior, scene.Z)
            is None
        )
        mask = img.copy()
        mask[:, : round(float(read["uv"][0]))] = 0
        assert detect(mask, z["eye_R"], z["eye_org"], scene.prior, scene.Z) is None
        assert (
            r["passed"] and r["gravity"] == [0.0, 0.0, -9.81] and r["free_bodies"] == 3
        )
        assert r["sticks_on_table_n"] == r["direct_hand_on_cube_n"] == 0.0
        assert (
            r["peak_speed_fraction"] < 1.0
            and r["above_1mm_ms"] > 1800.0
            and r["goal_error_mm"] < 1.0
        )
        assert r["destination_table_ms"] <= r["last_grip_ms"]
        assert r["control_sha256"] == hashlib.sha256(z["ctrl"].tobytes()).hexdigest()
        prove(scene.m, z["qpos"], z["ctrl"])
        if full:
            fresh, report = execute(scene, profile, read)
            assert report == r
            for k in COLUMNS:
                np.testing.assert_array_equal(fresh[k], z[k])
    print(
        "Verified photograph, rejection, drives, free chopsticks, pickup and landing.",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    p.add_argument("--full", action="store_true")
    group = p.add_mutually_exclusive_group()
    for name in ("landing", "balanced", "tail"):
        group.add_argument(
            "--" + name,
            action="store_const",
            dest="profile",
            const=name,
            default="pick",
        )
    opts = p.parse_args()
    if opts.check:
        check(opts.full, opts.profile)
    else:
        record(opts.profile)
