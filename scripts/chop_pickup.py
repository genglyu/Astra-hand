"""Reproduce and audit table-to-hand pickup, optional toss and monocular transfer."""

import argparse
import hashlib
import json
import os
from itertools import pairwise

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco as mj
import numpy as np
from chop_camera import Camera, free_pose
from chop_flick import impulse, measure
from chop_model import LENGTH, OUT, RADIUS
from chop_pickup_plan import OFFSET, Bench
from chop_repeat import landing
from chop_trial import advance, evaluate
from hand import axis
from t800_record import prove
from t800_trial import HAND, check_commands, limits

NAMES = ("selfserve", "flick")


def script(b, flick=False):
    opening, seq = b.sequence()
    if flick:
        seq["flick"] = impulse(b, seq["pickup"])
        seq["turn"] = seq.pop("turn")
    return opening, seq, b.transfer(seq["turn"][0]), b.close()


def calibration(m, q, side="left"):
    """O2S optical frame from the robot's encoders alone."""
    pose = mj.MjData(m)
    pose.qpos[:58] = q[:58]
    mj.mj_kinematics(m, pose)
    eye = pose.body(f"LINK_O2S_{side.upper()}_RGB")
    return eye.xmat.reshape(3, 3).copy(), eye.xpos.copy()


def camera_frame(b, state, saved=None):
    if saved is not None:
        # Recompute calibration from the moving head. Only the saved RGB image
        # is needed for the offline path. No segmentation or depth is used.
        R, org = calibration(b.m, state.qpos)
        with np.load(saved) as z:
            np.testing.assert_array_equal(z["R"], R)
            np.testing.assert_array_equal(z["org"], org)
            return z["photo"], R, org
    camera = Camera(b.visual())
    try:
        return camera.image(state.qpos)
    finally:
        camera.close()


def phase(m, d):
    speed = float(np.max(abs(d["qvel"][:, :58]) / limits(m)))
    soft = check_commands(
        [m.joint(k).name for k in HAND], d["ctrl"][:, :22], d["local"]
    )
    q = d["qpos"][:, :58]
    excess = max(
        0.0, float(np.maximum(q - m.jnt_range[:58, 1], m.jnt_range[:58, 0] - q).max())
    )
    sat = int(d["clip_count"].sum())
    depth = 1000 * d["penetration_m"].max(0)
    ok = (
        not (soft or sat or d["unexpected"] or d["normal_n"][:, 2].any())
        and speed < 1
        and excess < 1.0e-5
        and np.all(depth < [0.5, 0.6, 0.2, 0.4])
    )
    return {
        "physical_limits_ok": bool(ok),
        "duration_ms": len(d["ctrl"]) * d["dt"] * 1000,
        "peak_speed_fraction": speed,
        "limit_errors": int(soft),
        "torque_clipping": sat,
        "joint_limit_violation_rad": excess,
        "unexpected_contacts": int(d["unexpected"]),
        "penetration_mm": depth.tolist(),
        "peak_finger_load_n": d["normal_n"][:, :2].max(0).tolist(),
        "direct_hand_on_cube_n": float(d["normal_n"][:, 2].max()),
    }


def tails(b, q):
    sticks = q[58:72].reshape(2, 7)
    end = sticks[:, :3] - axis(sticks[:, 3:]) * (LENGTH / 2 - RADIUS)
    return ((end - b.edge) @ b.B[:, 0] - RADIUS) * 1000


def grip_summary(b, legs):
    drag = legs["slide"] if "slide" in legs else legs["pinch"]
    shift = legs["reposition"]
    take = legs["pickup"]
    turn = legs["turn"]
    first = tails(b, drag["qpos"][0])
    overhang = -tails(b, take["qpos"][0])
    final = take["qpos"][-1, [60, 67]]
    lift = (final - drag["qpos"][0, [60, 67]]) * 1000
    holds = take["normal_n"][:, :2].sum(2) > 0.005
    support = take["contact_force"][:, 2:4] > 0.001
    table_clear = np.flatnonzero(support.any(1))
    off = 1 + int(table_clear[-1]) if len(table_clear) else 0
    index_and_ring = drag["normal_n"][:, [0, 1], [4, 2]].max(0)
    before = drag["normal_n"][0].max() == 0 and (first > 0).all()
    rest = (shift["contact_force"][:, 2:4] > 0.001).all() and not shift["contact"][
        :, :2
    ].any()
    secure = (
        off < len(holds)
        and holds[off:].all()
        and np.all(turn["normal_n"][:, :2].sum(2) > 0.005)
    )
    ok = bool(
        before
        and rest
        and secure
        and min(index_and_ring) > 0.1
        and min(lift) > 80
        and min(overhang) > 75
        and max(overhang) < 102
        and not turn["contact_force"][:, :4].any()
    )
    return {
        "passed": ok,
        "both_start_inboard": bool(before),
        "initial_inboard_mm": first.tolist(),
        "overhang_mm": overhang.tolist(),
        "slide_mm": (overhang + first).tolist(),
        "ring_index_peak_n": index_and_ring.tolist(),
        "both_supported_during_reposition": bool(rest),
        "fully_lifted_ms": (len(drag["ctrl"]) + len(shift["ctrl"]) + off)
        * take["dt"]
        * 1e3,
        "shaft_center_rise_mm": lift.tolist(),
        "grip_to_turn": bool(secure),
        "wrist_reorientation_deg": float(
            np.degrees(
                np.arccos(np.clip((np.trace(b.R.T @ b.workR) - 1) / 2, -1.0, 1.0))
            )
        ),
    }


def finish(b, st, plan, cmd, read, offset, *, verify=None):
    arm = b.aim(plan, read)
    gate = None if verify is None else verify(read)
    leg = advance(b.m, arm, cmd, state=st, guard=gate)
    leg.update(
        center=b.food,
        offset=offset[:2],
        shift=(read["center"] - b.food)[:2],
        goal=b.goal,
        table=b.edge,
    )
    stats = evaluate(b.m, leg, continuation=True)
    stats.update(landing(leg))
    return leg, stats


def rollout(
    b, program, saved=None, offset=OFFSET, sticks=((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
):
    q, seq, plan, cmd = program
    st = b.initial(seq["slide"][0], q, offset, sticks)
    assert not st.qvel.any()
    legs = {}
    for key, (arm, u) in seq.items():
        legs[key] = advance(b.m, arm, u, state=st)
    photo, R, org = camera_frame(b, st, saved)
    read = free_pose(photo, R, org, b.food, b.Z)
    if read is None:
        raise ValueError("The left RGB image did not yield a reliable block pose")
    legs["transfer"], result = finish(b, st, plan, cmd, read, offset)
    return collect(b, legs, st, offset, photo, R, org, read, result)


def collect(b, legs, st, offset, photo, R, org, read, result):
    phases = {k: phase(b.m, d) for k, d in legs.items()}
    pickup = grip_summary(b, legs)
    ok = pickup["passed"] and all(p["physical_limits_ok"] for p in phases.values())
    ok = (
        ok
        and result["passed"]
        and result["held_to_table"]
        and result["max_rotation_deg"] < 20.0
    )
    trial = {
        "pickup": pickup,
        "transfer": result,
        "phases": phases,
        "gravity_m_s2": b.m.opt.gravity.tolist(),
        "table_slide_mu": float(b.m.geom("table").friction[0]),
        "stick_mass_g": float(1000 * b.m.body("near").mass[0]),
        "exposure_ms": sum(
            v["duration_ms"] for k, v in phases.items() if k != "transfer"
        ),
        "camera": {
            "input_offset_mm_deg": list(offset),
            "left_rgb_estimate_mm_deg": np.r_[
                (read["center"] - b.food)[:2] * 1e3, read["yaw_deg"]
            ].tolist(),
            "silhouette_error_px": float(read["error_px"]),
        },
    }
    if "flick" in legs:
        f = trial["flick"] = measure(b, legs["flick"])
        ok = (
            ok
            and f["clear_of_table_and_block"]
            and f["last_200ms_in_hand"]
            and f["free_ms"] >= 35.0
            and min(f["common_rise_mm"]) > 1.0
            and f["vertical_error_um"] < 2.0
        )
    for a, d in pairwise(legs.values()):
        np.testing.assert_array_equal(a["qpos"][-1], d["qpos"][0])

    def stack(key):
        return np.concatenate([d[key] for d in legs.values()])

    q = np.concatenate([d["qpos"][:-1] for d in legs.values()] + [st.qpos[None]])
    u = stack("ctrl")
    trial.update(
        passed=bool(ok),
        steps=len(u),
        duration_ms=len(u) * b.m.opt.timestep * 1e3,
        control_sha256=hashlib.sha256(u.tobytes()).hexdigest(),
        state_sha256=hashlib.sha256(q.tobytes()).hexdigest(),
    )
    data = {
        "qpos": q,
        "ctrl": u,
        "dt": b.m.opt.timestep,
        "center": b.food,
        "goal": b.goal,
        "table": b.edge,
        "B": b.B,
        "Z": b.Z,
        "offset": np.asarray(offset[:2]) * 0.001,
        "photo": photo,
        "R": R,
        "org": org,
        "contact_force": stack("contact_force"),
        "finger_force": stack("normal_n"),
        "in_contact": stack("contact"),
    }
    if b.facets is not None:
        data["facets_mm"] = b.facets
    return trial, data


def record(name="selfserve", *, check=False, saved=False):
    path = OUT / (name + ".npz")
    b = Bench()
    trial, data = rollout(
        b, script(b, name == "flick"), path if saved or check else None
    )
    return audit(b, name, trial, data, check)


def audit(b, name, trial, data, check):
    path = OUT / (name + ".npz")
    report = path.with_suffix(".json")
    # A new simulator gets only zero velocity, the first configuration and
    # motor commands. Verify every free body and robot joint at all 2 kHz steps.
    prove(b.visual(), data["qpos"], data["ctrl"])
    if not trial["passed"]:
        raise ValueError(trial)
    if check:
        with np.load(path) as source:
            for k, v in data.items():
                np.testing.assert_array_equal(v, source[k])
        assert json.loads(report.read_text()) == trial
    else:
        OUT.mkdir(exist_ok=True, parents=True)
        temp = path.with_suffix(".part.npz")
        np.savez_compressed(temp, **data)
        temp.replace(path)
        report.write_text(json.dumps(trial, indent=2, allow_nan=False) + "\n")
    print(
        name,
        trial["steps"],
        "steps verified, clearance {:.2f} mm".format(trial["transfer"]["clearance_mm"]),
        "goal error {:.2f} mm".format(trial["transfer"]["goal_error_mm"]),
        flush=True,
    )
    return trial


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--flick",
        action="store_true",
        help="Release both sticks briefly, then catch and use them.",
    )
    p.add_argument(
        "--check",
        action="store_true",
        help="Repeat with saved RGB and compare to the reference.",
    )
    p.add_argument(
        "--saved",
        action="store_true",
        help="Use the recorded RGB exposure without GPU rendering.",
    )
    args = p.parse_args()
    record("flick" if args.flick else "selfserve", check=args.check, saved=args.saved)
