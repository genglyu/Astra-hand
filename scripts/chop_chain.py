"""Repeated pick, lift, transfer and release with one uninterrupted MuJoCo state."""

import argparse
import hashlib
import json
from dataclasses import dataclass, replace

import numpy as np
from chop_camera import Camera, free_pose
from chop_design import TAIL_GRIP
from chop_model import OUT
from chop_plan import DURATION, retarget, smooth
from chop_record import OFFSET
from chop_trial import TAIL, Station, advance, evaluate, motion, reference
from scipy.interpolate import BPoly, CubicHermiteSpline
from scipy.spatial.transform import Rotation
from t800_record import prove
from t800_trial import HAND, check_commands, initial, limits

STEPS = 2


@dataclass(frozen=True)
class Cycle:
    name: str
    count: int
    duration: int
    pause: int
    reach_mm: tuple
    bias_mrad: tuple
    gain: float
    finish_deg: float
    first_limit_deg: float | None = None
    drop_adjust_mm: tuple = ()
    lower_mm: float = 0.0
    thumb_mrad: float = 0.0


CHAIN = Cycle(
    "chain", 3, DURATION, 760, (-0.35, 1.0, 0.6), (22.0, 8.0, 8.0, 5.0), 0.02, 2.0
)
BRISK = Cycle(
    "brisk", 4, 3920, 360, (0.0, 1.2, 0.65), (19.0, 4.0, 10.0, 4.0), 0.0, 3.0, 1.0
)
# Planar offsets tuned from placement errors on the calibration trajectory,
# expressed before rotating the hand about the block during transport.
PLACED = replace(
    BRISK,
    name="placed",
    drop_adjust_mm=((0.10, 0.48), (0.77, 0.69), (1.55, 0.18), (3.95, -0.90)),
    lower_mm=1.2,
    thumb_mrad=8.0,
)


def retime(plan, u):
    """Monotone resampling, preserving the shape of the arm path in joint space.

    Shorten approach, closure, release and withdrawal. Preserve nearly all of
    the transfer time. Recompute velocities and feedforward accelerations.
    """
    old = np.array(
        [0, 180, 620, 820, 1210, 1380, 1750, 2370, 3030, 3350, 3500, 3700, 4060, 4420]
    )
    new = np.array(
        [0, 134, 574, 730, 1010, 1120, 1460, 2060, 2680, 2970, 3070, 3190, 3520, 3920]
    )
    rate = [
        1.6,
        1.0,
        1.0,
        1.48,
        1.42,
        1.12,
        1.02,
        1.03,
        1.05,
        1.17,
        1.65,
        1.3,
        1.03,
        1.0,
    ]
    warp = CubicHermiteSpline(new * 0.001, old * 0.001, rate)
    t = np.arange(0, BRISK.duration + 1) * 0.001
    times = warp(t)
    assert np.all(np.diff(times) > 0.0) and abs(times[-1] - DURATION * 0.001) < 1e-9
    arm = CubicHermiteSpline(np.arange(0, DURATION + 1) * 0.001, plan[0], plan[1])
    velocity = arm(times, 1) * warp(t, 1)[:, None]
    acceleration = (
        arm(times, 2) * warp(t, 1)[:, None] ** 2 + arm(times, 1) * warp(t, 2)[:, None]
    )
    actions = np.vstack([u[::4], u[-1:]])
    pos = np.clip(times[:-1:2] * 500.0, 0.0, len(actions) - 1.001)
    i = pos.astype(int)
    w = (pos - i)[:, None]
    return np.stack([arm(times), velocity, acceleration]), (
        (1 - w) * actions[i] + w * actions[i + 1]
    ).repeat(4, axis=0)


def connect(left, right, span):
    """Match the position, velocity and acceleration at each end of the handoff."""
    spline = BPoly.from_derivatives([0.0, span * 0.001], [left[:, -1], right[:, 0]])
    clock = np.arange(span + 1) * 0.001
    return np.stack([spline(clock, i) for i in range(3)])


def fingers(scene, j, cycle):
    if j == 0:
        return scene.fingers
    # The new setpoint remains active while the arm returns to the camera pose.
    t = np.arange(0, DURATION, 2)
    w = (j - 1 + smooth((t - 10.0) / 530.0)).repeat(4)
    change = np.zeros(22)
    change[[9, 13, 1, 3]] = np.array(cycle.bias_mrad) * 0.001
    u = motion(
        scene.ctrl, (0.96 + cycle.gain * j, 0.13, 0.15, 0.009), True, TAIL["trim"]
    )
    return np.clip(u + w[:, None] * change, scene.ctrl["lo"], scene.ctrl["hi"])


def command(scene, plan, prior, goal, fit, j, cycle):
    shift = (fit["center"] - prior)[:2]
    x, y, z = cycle.reach_mm
    correction = 0.001 * (scene.Z[:2, 1] * (y * j) + scene.Z[:2, 0] * (x * j))
    bias = scene.reach + correction
    finish = cycle.finish_deg if j else None
    # A large initial heading can hide the target from the next silhouette
    # fit or force a fast return. Unwind it smoothly during the first transfer.
    limit = cycle.first_limit_deg
    if j == 0 and limit is not None and abs(fit["yaw_deg"]) > limit:
        finish = float(np.copysign(limit, fit["yaw_deg"]))
    drop = np.asarray(scene.drop)
    if cycle.drop_adjust_mm:
        drop = drop + 0.001 * np.asarray(cycle.drop_adjust_mm[j])
    arm = retarget(
        scene.m,
        plan,
        shift + bias,
        drop + bias,
        scene.lower + cycle.lower_mm * 0.001,
        scene.elevation + (z * j) * 0.001,
        yaw=fit["yaw_deg"],
        pickup=prior,
        block_shift=shift,
        travel=goal - prior,
        release_yaw=finish,
    )
    u = fingers(scene, j, cycle)
    if cycle.duration == DURATION:
        return arm, u
    arm, u = retime(arm, u)
    if j and cycle.thumb_mrad:
        # A small closing pulse offsets the loss of load on descent. It is
        # timed from the motion plan, independent of the contact measurements.
        t = np.arange(0, cycle.duration, 2)
        w = smooth((t - 2450) / 310) * (1.0 - smooth((t - 3080) / 185))
        u[:, 3] += 0.001 * cycle.thumb_mrad * w.repeat(4)
        u = np.clip(u, scene.ctrl["lo"], scene.ctrl["hi"])
    return arm, u


def check_bridge(m, d):
    u = d["ctrl"][:, :22]
    q = d["qpos"][:, :58]
    excess = np.maximum(q - m.jnt_range[:58, 1], m.jnt_range[:58, 0] - q)
    speed = np.max(np.abs(d["qvel"][:, :58]) / limits(m))
    depth = d["penetration_m"].max(0) * 1000
    drift = np.linalg.norm(np.ptp(d["qpos"][:, -7:-4], axis=0)) * 1000
    load = d["normal_n"][:, :2].sum(2).min(0)
    errors = check_commands([m.joint(i).name for i in HAND], u, d["local"])
    assert not errors and excess.max() < 1.0e-5 and speed < 1.0
    assert not d["unexpected"] and not d["clip_count"].any()
    assert (depth < [0.5, 0.6, 0.2, 0.4]).all() and drift < 0.1
    assert load.min() > 0.005 and not d["normal_n"][:, 2].any()
    assert d["contact_force"][:, :4].max() < 1.0e-5
    assert d["contact_force"][:, 4].min() > 0.001
    return {
        "peak_speed_fraction": float(speed),
        "penetration_mm": depth.tolist(),
        "min_held_n": load.tolist(),
        "cube_drift_mm": float(drift),
    }


def record(check=False, cycle=CHAIN):
    trial = OUT / (cycle.name + ".npz")
    summary = OUT / (cycle.name + ".json")
    archive = None
    if check:
        with np.load(trial) as z:
            archive = dict(z)
    scene = Station(visual=True, **TAIL)
    plans = (scene.plan, reference(TAIL_GRIP, reverse=True))
    m = scene.m
    state = initial(m, scene.opening(OFFSET), plans[0])
    camera = None if check else Camera(m)
    images, extrinsics, origins = [], [], []
    legs, bridges, trace = [], [], []
    previous, hand = None, None

    def run(plan, targets):
        d = advance(m, plan, targets, state=state)
        if trace:
            np.testing.assert_array_equal(trace[-1][0][-1], d["qpos"][0])
        trace.append((d["qpos"], d["ctrl"], d["contact_force"], d["normal_n"][:, :2]))
        return d

    try:
        for j in range(cycle.count):
            side = j % 2
            prior, goal = (
                (scene.goal, scene.prior) if side else (scene.prior, scene.goal)
            )
            nominal = plans[side]
            if j:
                start = (
                    retime(nominal, scene.fingers)[0]
                    if cycle.duration == BRISK.duration
                    else nominal
                )
                bridge = run(
                    connect(previous, start, cycle.pause),
                    np.tile(hand[-1], (STEPS * cycle.pause, 1)),
                )
                bridges.append(check_bridge(m, bridge))
            eye = state.body("LINK_O2S_LEFT_RGB")
            R = eye.xmat.reshape(3, 3).copy()
            org = eye.xpos.copy()
            if check:
                rgb = archive["rgb"][j]
                saved_R, saved_org = archive["R"][j], archive["org"][j]
            else:
                rgb, saved_R, saved_org = camera.image(state.qpos)
            np.testing.assert_array_equal(R, saved_R)
            np.testing.assert_array_equal(org, saved_org)
            fit = free_pose(rgb, R, org, prior, scene.Z)
            if fit is None:
                raise RuntimeError(f"Cannot localize cube before transfer {j + 1}")
            images.append(rgb)
            extrinsics.append(R)
            origins.append(org)
            previous, hand = command(scene, nominal, prior, goal, fit, j, cycle)
            d = run(previous, hand)
            # Object state is only used to score an already executed command.
            d.update(
                center=prior,
                offset=1000 * (d["qpos"][0, -7:-5] - prior[:2]),
                shift=(fit["center"] - prior)[:2],
                goal=goal,
                table=scene.table,
            )
            result = evaluate(m, d, continuation=bool(j))
            cube = Rotation.from_quat(d["qpos"][0, -4:], scalar_first=True)
            yaw = (cube * Rotation.from_matrix(scene.Z).inv()).as_euler(
                "ZYX", degrees=True
            )[0]
            result.update(
                photo_ms=j * (cycle.duration + cycle.pause),
                yaw_command_deg=fit["yaw_deg"],
                yaw_error_deg=float(fit["yaw_deg"] - yaw),
                contour_rms_px=fit["error_px"],
            )
            if not result["passed"] or result["max_rotation_deg"] > 20:
                raise RuntimeError(result)
            legs.append(result)
            print(
                f"Trip {j + 1}, estimated yaw {fit['yaw_deg']:.2f}°, "
                f"rise {result['rise_mm']:.2f} mm, "
                f"placement error {result['goal_error_mm']:.2f} mm",
                flush=True,
            )
    finally:
        if camera is not None:
            camera.close()

    q = np.concatenate([part[0][:-1] for part in trace] + [trace[-1][0][-1:]])
    u, force, normal = [np.concatenate([part[k] for part in trace]) for k in (1, 2, 3)]
    duration = cycle.duration * cycle.count + cycle.pause * (cycle.count - 1)
    assert len(u) == STEPS * duration
    assert abs(state.time - 0.001 * duration) < 1.0e-9
    assert np.array_equal(u[:, :22], u[::4, :22].repeat(4, axis=0))
    # A single fresh rollout must reproduce every generalized coordinate at
    # every 0.5 ms sample, including the frames across segment boundaries.
    prove(m, q, u)
    arrays = {
        "qpos": q,
        "ctrl": u,
        "contact_force": force,
        "normal_n": normal,
        "dt": m.opt.timestep,
        "rgb": np.stack(images),
        "R": np.stack(extrinsics),
        "org": np.stack(origins),
        "center": scene.prior,
        "table": scene.table,
        "goal": scene.goal,
    }
    info = {
        "passed": True,
        "duration_ms": duration,
        "transfers": cycle.count,
        "bridge_ms": cycle.pause,
        "gravity": m.opt.gravity.tolist(),
        "impratio": float(m.opt.impratio),
        "steps": len(u),
        "actuators": m.nu,
        "controller": "one left-eye image per approach, timed hand targets, joint servos",
        "control_sha256": hashlib.sha256(u.tobytes()).hexdigest(),
        "state_sha256": hashlib.sha256(q.tobytes()).hexdigest(),
        "legs": legs,
        "bridges": bridges,
    }
    if check:
        assert (
            info == json.loads(summary.read_text()) and arrays.keys() == archive.keys()
        )
        for key, value in arrays.items():
            np.testing.assert_array_equal(value, archive[key])
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(trial, **arrays)
        summary.write_text(json.dumps(info, indent=2) + "\n")
    print(f"Verified {len(u)} steps from a single initial state.", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--check", action="store_true", help="Use saved exposures and compare the trace"
    )
    options = p.add_mutually_exclusive_group()
    options.add_argument("--brisk", action="store_true", help="Two full round trips")
    options.add_argument(
        "--placed",
        action="store_true",
        help="Adjust the release position and support during descent",
    )
    args = p.parse_args()
    record(args.check, PLACED if args.placed else BRISK if args.brisk else CHAIN)
