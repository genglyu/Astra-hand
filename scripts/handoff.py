"""Matched handoffs with a fixed donor role and a moving receiving arm."""

import argparse

import numpy as np
from dual_pass import BALANCED_EMPTY_MM, aperture_ok, consistent
from dual_trial import (
    NQ,
    SIDES,
    Amendment,
    FingerOffset,
    local,
    motion,
    physical,
    simulate,
)
from handoff_control import robot, sense, solve, stereo
from handoff_grip import LAST, RimCatch
from handoff_scene import CONDITIONS, END, Measurements, case, start
from magic_drop_plan import change
from pass_plan import MEETING
from pass_refine import refit
from t800_dual import AL, AR
from wrist_profile import DISK
from wrist_review import pair

MODES = ("replay", "gate", "encoder", "fusion")
TIMES = ((360, 420), (1440, 1500), (1880, 1960), (2560, 2640))
TICKS = np.arange(END + 1)
DEV_SEED = 370433


def observation(enc, images, mode, stage):
    obs = sense(enc)
    center = obs["finger_center"]
    datum = {
        "mid_mm": center.tolist(),
        "right_span": obs["right_span"],
        "left_span": obs["left_span"],
        "slot": obs["slot"].tolist(),
    }
    if images:
        if mode == "gate":
            for k in SIDES:
                datum[k] = refit(images[k], k)
            datum["comparison"] = consistent(robot(), enc, datum)
        else:
            estimate = stereo(enc, images)
            datum["stereo"] = estimate
            if estimate["ok"]:
                center = np.array(estimate["world_mm"]) * 0.90 + center * 0.10
    datum["center_mm"] = center.tolist()
    datum["alignment_mm"] = float(np.linalg.norm(center - obs["slot"]))
    datum["other_center_mm"] = float(np.linalg.norm(center - obs["left_center"]))
    return datum


def route(path, start_pose, end_pose, x, old, stage):
    q = path.copy()
    if stage == 0:
        q[:, AL] = start_pose + change(TICKS, 520, 1330, start_pose, x)
    else:
        q[:, AL] += change(TICKS, 1580, 1810, old, x)
    if stage == 0:
        q[:, AL] += change(TICKS, 3740, 4760, MEETING[:7], end_pose)
    return q


def measure(m, r):
    n = round(0.001 / m.opt.timestep)
    w = r["loads"]
    f = w[:, :, 1:3].min(2)
    both = f.min(1) > 0.03
    ids = np.flatnonzero(np.diff(np.r_[0, both.astype(int), 0]))
    longest = float(np.diff(ids.reshape(-1, 2)).max() / n) if len(ids) else 0.0
    coin = 1000 * r["qpos"][:, NQ : NQ + 3]
    held = local(r["qpos"], r["palm"][:, 1])[:, :3] * 1000
    drift = float(np.linalg.norm(held[-300 * n :] - held[-1], axis=1).max())
    min_loaded = float(f[3050 * n :, 1].min())
    min_donor = float(f[120 * n : 2380 * n, 0].min())
    extra = float(w[:, :, [0, 3, 4, 5]].max())
    moved = float(np.linalg.norm(coin[-1] - coin[1950 * n]))
    unsupported = int((f[120 * n :].max(1) <= 0.01).sum())
    unloaded = not w[3050 * n :, 0].any()
    peak = float(w.max())
    error = float(
        np.linalg.norm(held[3050 * n :] - DISK @ np.diag([1, -1, 1]), axis=1).max()
    )
    off = float(np.linalg.norm(coin[-1] - coin[0]))
    dropped = bool(coin[-1, 2] < coin[0, 2] - 200)
    check = physical(m, r)
    carried = bool(
        min_loaded > 0.05
        and unloaded
        and moved > 65
        and drift < 0.2
        and unsupported == 0
    )
    strict = bool(
        carried
        and min_donor > 0.05
        and longest > 100
        and peak < 3
        and extra < 1e-6
        and check["actuator_checks"]
        and not check["other_contacts"]
        and error < 1.5
        and max(check["peak_overlap_mm"].values()) < 0.08
    )
    return {
        "carried": carried,
        "strict": strict,
        "dropped": dropped,
        "free_steps": unsupported,
        "longest_shared_ms": longest,
        "max_finger_n": peak,
        "unplanned_digit_n": extra,
        "min_donor_n": min_donor,
        "min_receiver_n": min_loaded,
        "separated": unloaded,
        "carry_mm": moved,
        "final_motion_mm": off,
        "max_rel_mm": error,
        "last_300_ms_drift_mm": drift,
        **{
            k: check[k]
            for k in (
                "speed_fraction",
                "fastest_joint",
                "torque_clips",
                "soft_limit_errors",
                "joint_limit_excess_rad",
                "other_contacts",
                "peak_overlap_mm",
                "control_sha256",
                "state_sha256",
                "actuator_checks",
            )
        },
    }


def trial(z, mode, dt=0.000125, *, store=False, donor="follow", clearance=170):
    if mode not in MODES:
        raise ValueError(mode)
    m, d, goals, fingers, show = start(z, dt, clearance=clearance)
    if donor not in ("old", "fingers", "follow"):
        raise ValueError(donor)
    initial = goals[0, AL].copy()
    initial_overlaps = {
        f"{c.geom1}:{c.geom2}": -float(c.dist * 1000)
        for c in d.contact
        if c.dist < -1.0e-8
    }
    n = round(0.001 / dt)
    approach = MEETING[:7].copy()
    path = route(goals, initial, show, approach, None, 0)
    waiting = fingers.copy()
    waiting[2040 * n :, 22:] = fingers[2040 * n, 22:]
    waiting[2690 * n :, :22] = fingers[2690 * n, :22]
    catch = fingers.copy()
    catch[2690 * n :, :22] = fingers[2690 * n, :22]
    active = fingers if mode == "replay" else waiting
    camera = Measurements(z, dt)
    logs = {}
    attempts = {}
    frames = {}
    refused = None
    guard = {}
    grip = None
    if donor != "old":
        reset, _ = camera.read(d.qpos, 0)
        grip = RimCatch(reset)
        if grip.active:
            if donor == "follow":
                path[:, AR] += grip.follow(TICKS)
            active[: 2 * n, :9] += grip.command(0, reset)

            def close(q, t):
                enc, _ = camera.read(q, t)
                return FingerOffset(2 * n, 2 * n, grip.command(t + 2, enc))

            for t in range(0, LAST, 2):
                guard[t * n] = lambda q, j=t: close(q, j)

    def decision(q, t, stage):
        nonlocal approach, active, path, refused
        who = (
            SIDES
            if mode == "fusion" and stage >= 1 or mode == "gate" and stage >= 2
            else ()
        )
        enc, images = camera.read(q, t, who)
        datum = observation(enc, images, mode, stage)
        logs[t] = datum
        for k, v in images.items():
            frames[k, t] = v
        a, b = TIMES[stage]
        if t != b:
            return

        def halt(reason):
            nonlocal refused
            refused = {"time": t, "reason": reason}
            guard.clear()
            cut = t + 40
            stop = motion(path)
            # Keep the independent head turn moving at a refusal.
            assert np.all(stop[1:, cut, :71] == 0)
            stop[:, cut:, :71] = stop[:, cut : cut + 1, :71]
            revised = active[cut * n : cut * n + 1].repeat((END - cut) * n, axis=0)
            return Amendment(40 * n, revised, stop)

        if who and any(np.array_equal(frames[k, a], frames[k, b]) for k in who):
            return halt("duplicate camera frame")
        if mode == "gate":
            if not all(logs[j]["comparison"]["accepted"] for j in (a, b)):
                return halt("independent wrist fits")
            if not all(pair(logs[a][k], logs[b][k], "pinch") for k in SIDES):
                return halt("unstable contours")
        else:
            if not all(abs(logs[t]["right_span"] - 28) < 0.35 for t in (a, b)):
                return halt("donor aperture")
            if who and not all(logs[j]["stereo"]["ok"] for j in (a, b)):
                return halt("wrist fit")
            if (
                np.linalg.norm(np.subtract(logs[a]["center_mm"], datum["center_mm"]))
                > 0.55
            ):
                return halt("moving rim")
        if stage in (0, 1):
            point = np.mean([logs[k]["center_mm"] for k in (a, b)], axis=0)
            target, report = solve(enc, point, approach)
            attempts[b] = report | {"changes_rad": (target - approach).tolist()}
            if not report["reachable"] or (
                stage == 1 and max(abs(target - approach)) > 0.08
            ):
                return halt("IK")
            path = route(path, initial, show, target, approach, stage)
            approach = target
            return Amendment(50 * n, active[(t + 50) * n :], motion(path))
        if stage == 2:
            if mode != "gate" and max(logs[j]["alignment_mm"] for j in (a, b)) > 0.85:
                return halt("misaligned")
            active = catch
            return 80 * n, catch[2040 * n :]
        if not aperture_ok(logs[a]["left_span"], datum["left_span"], BALANCED_EMPTY_MM):
            return halt("no receiving grasp")
        if mode != "gate" and max(logs[j]["other_center_mm"] for j in (a, b)) > 0.85:
            return halt("grip centers")
        active = fingers
        return 50 * n, fingers[2690 * n :]

    if mode != "replay":
        for i, times in enumerate(TIMES):
            if mode == "gate" and i < 2:
                continue
            for t in times:
                guard[t * n] = lambda q, j=t, k=i: decision(q, j, k)
    try:
        r = simulate(m, d, motion(path), active, guard=guard)
    finally:
        camera.close()
    stats = measure(m, r)
    q = r["qpos"]
    xyz = 1000 * q[:, NQ : NQ + 3]
    for t, obs in logs.items():
        obs["offline_estimation_error_mm"] = float(
            np.linalg.norm(xyz[t * n] - obs["center_mm"])
        )
    reference = np.zeros(NQ)
    reference[AL] = MEETING[:7]
    nominal_center = sense(reference)["slot"]

    def mismatch(t):
        return float(np.linalg.norm(sense(q[t * n, :NQ])["slot"] - xyz[t * n]))

    rel = local(q[::n], r["palm"][::n, 0])[:, :3] * 1000
    row = {
        "mode": mode,
        "donor": donor,
        "clearance": clearance,
        "grip": grip.log if grip else [],
        "capture_peak_n": float(r["loads"][: 120 * n, 0, 1:3].max()),
        "initial_drop_mm": float(xyz[0, 2] - xyz[: 180 * n, 2].min()),
        "dt": dt,
        "refusal": refused,
        "initial_overlap_mm": initial_overlaps,
        "initial_aperture_mm": sense(q[0, :NQ])["right_span"],
        "initial_coin_from_slot_mm": float(np.linalg.norm(xyz[0] - nominal_center)),
        "initial_coin_in_hand_mm": float(np.linalg.norm(rel[0] - DISK)),
        "donor_hold_mm": float(np.linalg.norm(rel[420] - DISK)),
        "started_held": bool(
            np.min(r["loads"][350 * n : 420 * n, 0, 1:3]) > 0.05
            and np.linalg.norm(rel[420] - DISK) < 5
        ),
        "failed_before_approach": bool(
            np.any(r["loads"][120 * n : 420 * n, 0, 1:3].min(1) < 0.01)
        ),
        "final_hold_right": bool(np.min(r["loads"][-300 * n :, 0, 1:3]) > 0.05),
        "final_hold_left": bool(np.min(r["loads"][-300 * n :, 1, 1:3]) > 0.05),
        "donor_shift_world_mm": float(np.linalg.norm(xyz[420 * n] - nominal_center)),
        "late_motion_mm": float(np.linalg.norm(xyz[1500 * n] - xyz[420 * n])),
        "in_hand_change_mm": float(np.linalg.norm(rel[420] - rel[0])),
        "pre_align_mm": mismatch(1500),
        "pre_close_mm": mismatch(1960),
        "ik": attempts,
        "observations": logs,
        **stats,
    }
    row["strict"] = (
        row["strict"]
        and not initial_overlaps
        and row["started_held"]
        and refused is None
    )
    if store:
        return row, r, frames
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=MODES)
    p.add_argument("domain", choices=CONDITIONS)
    p.add_argument("index", type=int)
    p.add_argument("--seed", type=int, default=DEV_SEED)
    p.add_argument("--donor", choices=("old", "fingers", "follow"), default="follow")
    args = p.parse_args()
    sample = case(args.seed, args.domain, args.index)
    print(trial(sample, args.mode, donor=args.donor))
