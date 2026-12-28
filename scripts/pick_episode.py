"""S2 task execution and independent scoring, one initialization per mission."""

import argparse
import time
from pathlib import Path

import numpy as np
from hand_stack import Executive, Mission, Veto
from pick_device import Device
from pick_reach import Solver
from pick_servo import Guidance
from pick_skill import Motion, Pick
from pick_world import NQ, ROOT
from table_vision import DECK, locate

WEIGHTS = ROOT / "models/pinch.npz"
MISSION = Mission()


def execute(
    io,
    ik,
    net,
    mission,
    *,
    adapt=True,
    observer=None,
    which=None,
    offset=None,
    on_held=None,
    nudge=None,
    guidance="predict",
    timing=None,
):
    run = Executive(mission)
    motion = Motion(io)
    tried = set()
    try:
        io.gate.require({"arm", "hand", "rgb", "encoders"})
        io.gate.deadline = mission.horizon_ms
        if on_held and mission.turns != 5:
            io.gate.stop("unsupported_turn_count")
        motion.hold(60)
        while True:
            run.enter(io.tick, "seek")
            sight = motion.scan()
            if sight is None:
                run.enter(io.tick, "unavailable", reason="no_stable_rgb")
                break
            start = time.perf_counter()
            p = ik.plan(sight, tried, which, offset)
            elapsed = (time.perf_counter() - start) * 1e3
            if (
                nudge
                and mission.move_pen
                and run.nudges < mission.nudges
                and (
                    p is None
                    or (offset is None and p.offset != 0.0 and run.nudges == 0)
                )
            ) and nudge(io, ik, sight, run):
                continue
            if p is None:
                run.enter(
                    io.tick,
                    "unavailable",
                    reason="no_approved_path",
                    rejected=dict(ik.rejected),
                )
                break
            if not io.gate.sight(sight, io.tick):
                raise Veto("expired_target")
            run.enter(
                io.tick,
                "approach",
                observed=[sight.x, sight.y, sight.heading],
                exposure=sight.t,
                shape=float(p.shape.yaw),
                hand=p.hand,
                rotation=float(p.angle),
                offset_mm=float(p.offset),
                fit_ms=elapsed,
                rejected=dict(ik.rejected),
                interpolation_error_mm=float(p.tilt),
            )
            skill = Pick(io, p, net, adapt=adapt, observer=observer)
            # Reconfirm the reservation from a fresh exposure before motion.
            io.engage("approach", p.side, skill.open)
            now, rings = io.snap()
            motion.hold(24)
            actual = locate(rings, now)
            if (
                not io.gate.sight(actual, io.tick)
                or np.linalg.norm(actual.center() - sight.center()) > 0.0025
                or np.cos(actual.heading - sight.heading) < 0.999
            ):
                run.enter(io.tick, "recover", reason="target_changed")
                if run.tries >= mission.pickups:
                    run.enter(io.tick, "unavailable", reason="retries_exhausted")
                    break
                continue
            entry = run.events[-1]
            if guidance != "fixed":
                skill.guide = Guidance(
                    io,
                    ik,
                    p,
                    actual,
                    predict=guidance != "last",
                    long=guidance == "long",
                    loose=guidance == "loose",
                    **(timing or {}),
                )
            if not skill.ready():
                entry["servo"] = skill.guide.info()
                run.enter(io.tick, "recover", reason="unsettled")
                tried.add((p.side, p.shape.yaw))
                skill.withdraw()
                if run.tries >= mission.pickups:
                    run.enter(io.tick, "unavailable", reason="retries_exhausted")
                    break
                continue
            run.enter(io.tick, "close")
            before = skill.close()
            if skill.guide is not None:
                entry["servo"] = skill.guide.info()
            passed = False
            # Only proceed to a short proof lift when a grasp is plausible.
            if before > 0.03:
                run.enter(io.tick, "probe", confidence=before)
                proof = skill.proof()
                if proof > 0.70:
                    run.enter(io.tick, "lift", confidence=proof)
                    passed = skill.lift()
            if passed:
                run.enter(
                    io.tick, "held", hand=p.hand, confidence=skill.servo.confidence()
                )
                if on_held is None:
                    run.enter(io.tick, "done")
                    break
                if on_held(io, run, skill):
                    break
            reason = {
                "close": "empty",
                "probe": "insecure",
                "lift": "lost",
                "place": "repositioned",
            }.get(run.state, "downstream")
            if skill.guide is not None and skill.guide.aborted:
                reason = "interrupted_descent"
            run.enter(
                io.tick,
                "recover",
                reason=reason,
                confidence=skill.servo.confidence(),
                detected=skill.loss_time,
            )
            if not getattr(skill, "parked", False):
                skill.withdraw()
            if run.tries >= mission.pickups:
                run.enter(io.tick, "unavailable", reason="retries_exhausted")
                break
            if reason == "repositioned" or getattr(skill, "parked", False):
                tried.clear()
            else:
                tried.add((p.side, p.shape.yaw))
    except Veto as e:
        io.gate.latched = io.gate.latched or str(e)
        run.fail(io.tick, str(e))
    return run


def tracking_stats(log, q, run, disturbance=()):
    """First approach only. Motion onset and object truth are scoring-only."""
    steps = np.asarray(log.servo)
    if not len(steps):
        return None
    movement = next((a for a in run.events if a["state"] == "approach"), None)
    if movement is None:
        return None
    nominal = movement["observed"][:2]
    end = next(
        (
            a["t"] + (190 if a["state"] == "close" else 0)
            for a in run.events
            if a["state"] in ("close", "recover")
        ),
        len(q) - 1,
    )
    lock = movement.get("servo", {}).get("lock_at")
    if lock is not None:
        end = lock - 10
    end = min(end, len(q) - 1)
    steps = steps[(steps[:, 0] >= movement["t"]) & (steps[:, 0] <= end)]
    if not len(steps):
        return None
    times = steps[:, 0].astype(int)
    onset = min([int(k[0]) for k in disturbance], default=end)
    base = q[min(onset, end), NQ : NQ + 2]
    displacement = 1000.0 * (q[: end + 1, NQ : NQ + 2] - base)
    measured = np.flatnonzero(np.linalg.norm(displacement, axis=1) > 0.5)
    measured = measured[measured >= onset]
    correction = 1.0e3 * steps[:, 11:13]
    encoder = 1.0e3 * steps[:, 23:25]

    def delay(x):
        if not len(measured):
            return None
        first = int(measured[0])
        start = max(0, np.searchsorted(times, onset) - 1)
        # Same threshold for commanded and actual endpoints, for two
        # consecutive 8 ms records, in the direction of the observed motion.
        vector = x - x[start]
        moved = (np.linalg.norm(vector, axis=1) > 1.0) & (times >= first)
        moved &= (vector * displacement[times]).sum(1) > 0.0
        chosen = np.flatnonzero(moved[:-1] & moved[1:])
        return int(times[chosen[0]] - first) if len(chosen) else None

    error = np.linalg.norm(
        1.0e3 * (q[times, NQ : NQ + 2] - (nominal + steps[:, 11:13])), axis=1
    )
    moving = (
        np.linalg.norm(
            q[times, NQ : NQ + 2] - q[np.maximum(0, times - 12), NQ : NQ + 2], axis=1
        )
        > 0.0003
    )
    future = np.minimum(end, times + 38)
    horizon_error = 1.0e3 * np.linalg.norm(
        q[future, NQ : NQ + 2] - (nominal + steps[:, 11:13]), axis=1
    )
    return {
        "target_max_mm": float(np.linalg.norm(displacement, axis=1).max()),
        "applied_max_mm": float(np.linalg.norm(correction, axis=1).max()),
        "reaction_ms": delay(correction),
        "wrist_ms": delay(encoder),
        "early": bool(np.any(np.linalg.norm(correction[times < onset], axis=1) > 1.0)),
        "moving_samples": int(moving.sum()),
        "tracking_mae_mm": float(error[moving].mean()) if moving.any() else None,
        "ahead_mae_mm": float(horizon_error[moving].mean()) if moving.any() else None,
        "peak_age_ms": int(steps[:, 2].max()),
        "at_descent_mm": float(error[-1]),
    }


def score(io, run):
    log = io.audit
    q = np.asarray(log.q)
    t = io.tick
    depth = np.max(log.depth, axis=0) if t else np.zeros(4)
    vmax = (
        np.max(abs(np.asarray(log.v)[:, :NQ]) / io.speed, axis=0) if t else np.zeros(NQ)
    )
    led = [v for v in run.events if v["state"] == "held"]
    hit = np.asarray(log.hits)
    last = t if not led else led[-1]["t"]
    j = max(0, last - 300)
    choices = [v for v in run.events if v["state"] == "approach"]
    side = (
        int(led[-1]["hand"] == "left")
        if led
        else 0
        if not choices
        else int(choices[-1]["hand"] == "left")
    )
    xyz = 1e3 * q[:, NQ : NQ + 3]
    rise = xyz[j : last + 1, 2].min() - DECK * 1e3 - 6.0
    supported = hit[j:last, side] if t else np.zeros(1, dtype=int)
    holding = float((((supported & 1) > 0) & ((supported & 6) > 0)).mean())
    drift = float(np.linalg.norm(np.ptp(xyz[j : last + 1], axis=0)))
    a = q[j : last + 1, NQ + 3 : NQ + 7]
    tilt = float(
        np.rad2deg(
            np.arcsin(abs(1 - 2 * (a[:, 1] ** 2 + a[:, 2] ** 2)).clip(0.0, 1.0))
        ).max()
    )
    safe = bool(
        depth.max() < 1.3
        and depth[3] < 0.12
        and vmax.max() <= 1.0
        and not io.drive.clips
        and run.state != "veto"
    )
    physical = bool(
        last >= 300 and rise > 70 and holding > 0.9 and drift < 4 and tilt < 12
    )
    declared = bool(led)
    outcome = {
        "result": run.state,
        "events": run.events,
        "tries": run.tries,
        "elapsed_ms": t,
        "success": bool(declared and physical and safe),
        "declared": declared,
        "held": physical,
        "safe": safe,
        "reason": run.events[-1].get("reason", "") if run.events else "no_event",
        "min_rise_mm": float(rise),
        "holding": holding,
        "drift_mm": drift,
        "tilt_deg": tilt,
        "peak_z_mm": float(xyz[:, 2].max() - DECK * 1000.0),
        "start_mm": xyz[0].tolist(),
        "last_mm": xyz[-1].tolist(),
        "speed": float(vmax.max()),
        "fastest": io.model.joint(int(vmax.argmax())).name,
        "depth_mm": depth.tolist(),
        "other_contacts": [list(k) for k in sorted(log.bad)],
        "clips": io.drive.clips,
        "limited": io.command_projection,
        "drop_ms": io.drop_start,
        "tracking": tracking_stats(log, q, run, io.disturbance),
    }
    if choices:
        outcome.update(hand=choices[-1]["hand"], shape=choices[-1]["shape"])
    return outcome


def trial(io, ik, net, case, *, mission=MISSION, binary=False, save=None, **kwargs):
    io.start(case, binary=binary, raw=save is not None)
    run = execute(io, ik, net, mission, **kwargs)
    io.verify()
    row = score(io, run)
    row["case"] = case
    row["binary"] = binary
    if save is not None:
        save.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(save, **io.audit.data())
    return row


def single(x=0.38, y=-0.22, deg=90.0, com=14.0, perturb="", seed=19, drop=False):
    return {
        "xy": [x, y],
        "yaw": float(np.deg2rad(deg)),
        "z": [14.0, com, 0.7],
        "noise": seed,
        "perturb": perturb,
        "drop": drop,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, default=WEIGHTS)
    args = p.parse_args()
    io = Device()
    ik = Solver(io.model)
    net = dict(np.load(args.weights))
    try:
        tests = [
            single(),
            single(0.49, -0.26, 0, com=-14.0),
            single(0.56, 0.25, 155.0, perturb="miscalibration"),
            single(drop=True),
            single(0.58, -0.45, 23),
        ]
        for case in tests:
            row = trial(io, ik, net, case)
            events = [
                (r["state"], r.get("reason", ""), round(r.get("confidence", -1.0), 2))
                for r in row["events"]
            ]
            print(case["xy"], events, flush=True)
            print(
                {
                    k: row[k]
                    for k in (
                        "success",
                        "held",
                        "speed",
                        "fastest",
                        "depth_mm",
                        "limited",
                        "last_mm",
                        "min_rise_mm",
                        "drift_mm",
                        "clips",
                        "other_contacts",
                    )
                },
                flush=True,
            )
    finally:
        io.close()
