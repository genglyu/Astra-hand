"""A reset-free, RGB-driven table entry. Run the full controller or verify recorded inputs."""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from demo import check_commands
from scipy.spatial.transform import Rotation
from skill_drive import Drive, Eyes, FingerLoop, Frame, Reply
from skill_policy import Policy
from skill_world import OUT, Sample, build, desk
from t800_record import prove
from t800_trial import HAND, limits


def sha(data):
    return hashlib.sha256(np.ascontiguousarray(data)).hexdigest()


def actuator_check(m, tape):
    q, v, u = (tape[k] for k in ("qpos", "qvel", "ctrl"))
    if m.nu == 73:
        from dual_trial import HANDS, RANGES, velocity_limits

        speeds = velocity_limits(m)
        hands = zip(HANDS, RANGES, strict=True)
    else:
        assert m.nu == 58
        speeds = limits(m)
        hands = [(HAND, slice(0, 22))]
    ratio = float(np.max(abs(v) / speeds))
    lo, hi = m.jnt_range[: m.nu].T
    excess = float(max(0, np.max(q[:, : m.nu] - hi), np.max(lo - q[:, : m.nu])))
    bad = sum(
        check_commands([m.joint(j).name for j in h], u[:, g], q[:, h]) for h, g in hands
    )
    return ratio, excess, bad


def evaluate(sample, m, tape, log, times, clips):
    """Ground truth is confined to post-run metrics."""
    n = round(0.001 / tape["dt"])
    q = tape["qpos"]
    f = tape["force"]
    i = m.nu
    xyz = desk(q[:, i : i + 3]) - [0, 0, sample.height]
    tilt = np.degrees(
        np.arccos(
            np.clip(
                Rotation.from_quat(q[:, i + 3 : i + 7], scalar_first=True).as_matrix()[
                    :, 2, 2
                ],
                -1,
                1,
            )
        )
    )
    u = tape["ctrl"]
    ratio, excess, bad = actuator_check(m, tape)
    depth = tape["depth_mm"].max(0)
    rim = "slide_goal_mm" in log
    channels = [1, 2, 4] if rim else [1, 2]
    force = f[:, channels].max()
    card = sample.kind == "card"
    reason = []
    if log["outcome"] != "confirmed":
        reason.append(log["outcome"])
    if ratio > 1.0 or excess > 1e-5 or bad or clips:
        reason.append("actuator_limits")
    # Middle-finger contact is only allowed for a push, before the wrist turn.
    extra = False
    if f.shape[1] == 5:
        k = times.get("turn", len(f) // n) * n if rim else 0
        extra = bool(np.any(f[k:, 4]) or np.any(tape["depth_mm"][k:, 4]))
    if depth[3] > 0 or f[:, 3].max() > 0 or extra:
        reason.append("unexpected_contact")
    if (
        force > 2.75
        or depth[channels].max() > (0.055 if card else 0.16)
        or depth[0] > (0.05 if card else 0.13)
    ):
        reason.append("contact_limit")
    result = {
        "initial_mm": xyz[0].tolist(),
        "final_mm": xyz[-1].tolist(),
        "final_lift_mm": float(xyz[-1, 2] - xyz[0, 2]),
        "tilt_final_deg": float(tilt[-1]),
        "tilt_peak_deg": float(tilt.max()),
        "peak_digit_n": float(force),
        "overlap_mm": depth.tolist(),
        "speed_ratio": ratio,
        "excess_rad": excess,
        "soft_errors": bad,
        "torque_clips": clips,
        "max_hinge_deg": float(np.degrees(np.abs(q[:, i + 7 :]).max(initial=0))),
        "control_sha256": sha(u),
        "state_sha256": sha(q),
        "camera_sha256": sha(tape["rgb"]),
    }
    if "registration_mm" in log:
        reg = np.asarray(log["registration_mm"])
        result.update(
            height_error_mm=float(reg[2] - sample.height),
            camera_offset_error_mm=float(np.linalg.norm(reg[:2] - sample.eye[:2])),
        )
    if "start_mm" in log:
        result["start_error_mm"] = float(np.linalg.norm(xyz[0, :2] - log["start_mm"]))
    if "turn" in times:
        a = times.get("probe", times["drag"]) * n
        b = times["withdraw"] * n
        t = times["turn"] * n
        slide = f[a:b, 2]
        if rim:
            # Separate all loading windows, excluding only alignment and the
            # planned lift for a fresh view. Each push must have stable contact.
            windows = log["push_windows_ms"]
            pads = [f[left * n : right * n][:, [2, 4]] for left, right in windows]
            contacts = [pad.reshape(-1, n, 2).mean(1) for pad in pads]
            slide = np.concatenate(pads).sum(1)
            touch = np.concatenate(contacts) > 0.02
            result["push_ms"] = touch.sum(0).tolist()
            result["push_together_ms"] = int(touch.all(1).sum())
            result["stroke_duty"] = [
                float(np.mean(pair.sum(1) > 0.02)) for pair in contacts
            ]
            if min(result["push_ms"]) < 30 or min(result["stroke_duty"]) < 0.85:
                reason.append("incomplete_push")
            if len(windows) > 1:
                pause = f[windows[0][1] * n : windows[1][0] * n]
                clear = (
                    pause.reshape(-1, n, len(channels) + 2)[:, :, 1:].max(axis=(1, 2))
                    == 0
                )
                result["unloaded_ms"] = int(clear.sum())
                if result["unloaded_ms"] < 120:
                    reason.append("no_intermediate_release")
        edge = xyz[t, :2]
        duty = float(np.mean(slide.reshape(-1, n).mean(1) > 0.02))
        result.update(
            edge_mm=edge.tolist(),
            edge_error_mm=float(
                np.linalg.norm(edge - log.get("slide_goal_mm", log["goal_mm"]))
            ),
            travel_mm=float(np.linalg.norm(xyz[0, :2] - edge)),
            drag_duty_ms=duty,
            drag_duty_raw=float(np.mean(slide > 0.005)),
        )
        if duty < 0.85 or f[:b, 1].max() > 0.0:
            reason.append("drag_unstable")
        if np.any(f[t : times.get("pinch", len(f) // n) * n, 1:3]):
            reason.append("no_clean_release")
    if "present" in times:
        held = slice(times["proof"] * n, None)
        duty = float(np.mean(f[held, 1:3].min(1) > 0.02))
        settled = float(np.max(np.linalg.norm(xyz[-500 * n :] - xyz[-1], axis=1)))
        goal = np.r_[log["goal_mm"], sample.thickness * 0.5] + [-45, 0, 75]
        error = float(np.linalg.norm(xyz[-1] - goal))
        # During withdrawal and presentation the commanded palm rotation is fixed.
        start = times["present"] * n
        drift = float(
            np.linalg.norm(
                xyz[-1] - xyz[start] - [-33, log.get("recenter_mm", 0.0), 63]
            )
        )
        result.update(
            both_duty=duty,
            settling_mm=settled,
            final_error_mm=error,
            carry_drift_mm=drift,
        )
        if duty < 0.995 or f[-500 * n :, 0].max() > 0 or result["final_lift_mm"] < 68:
            reason.append("not_held")
        if settled > 1.5 or drift > 2.0 or tilt[-1] > 8 or error > 2.5:
            reason.append("unstable_pose")
    result.update(passed=not reason, failures=reason)
    return result


def stream(policy, execute):
    task = policy.run()
    digest = hashlib.sha256()
    times = {}
    tick = 0
    try:
        block = next(task)
        while True:
            times.setdefault(block.stage, tick)
            for v in block.path:
                digest.update(np.ascontiguousarray(v))
            if block.finger_target is not None:
                digest.update(np.ascontiguousarray(block.finger_target))
            if block.left_brake is not None:
                digest.update(np.asarray(block.left_brake, dtype=float))
            reply = execute(block)
            tick = reply.tick
            block = task.send(reply)
    except StopIteration:
        times["end"] = tick
    return times, digest.hexdigest()


def run(sample, eyes, *, mode="predict"):
    policy = Policy(mode)
    device = Drive(sample, policy.plan.robot, eyes, middle=mode == "push")
    times, reference = stream(policy, device.execute)
    tape = device.trace.finish(device.d)
    scores = evaluate(sample, device.m, tape, policy.log, times, device.clips)
    report = {
        "sample": asdict(sample),
        "policy": policy.log,
        "times_ms": times,
        "reference_sha256": reference,
        "score": scores,
    }
    return report, tape


def decide(mode, q, n, camera_ms, rgb, fault=None, *, commands=None):
    """Rerun decisions with only the robot's encoder history and its RGB frames."""
    return replay(Policy(mode), q, n, camera_ms, rgb, fault, commands=commands)


def replay(policy, q, n, camera_ms, rgb, fault=None, *, commands=None, dual=False):
    """Regenerate each setpoint. No free-joint coordinates may enter."""
    from t800_dual import RH

    assert q.ndim == 2 and q.shape[1] == (73 if dual else 58)
    frames = dict(zip(camera_ms.tolist(), rgb, strict=True))
    tick = 0

    fingers = FingerLoop(
        q[0], RH if dual else HAND, prepare_brake="left_brake" in policy.log
    )

    def execute(block):
        nonlocal tick
        if commands is not None:
            for j, nominal in enumerate(block.path[1]):
                step = (tick + j * 2) * n
                commands.append(
                    fingers.advance(
                        q[step], nominal, block.finger_target, block.left_brake
                    )
                )
        tick += len(block.path[1]) * 2
        shown = tuple(
            Frame(t, q[n * t].copy(), frames[t])
            for t in [tick - d for d in block.photos]
        )
        reply = Reply(tick, shown, q[(tick - 2) * n].copy())
        return reply if fault is None else fault(block.stage, reply)

    stamps, reference = stream(policy, execute)
    return policy, stamps, reference


def verify(report, tape):
    """Two independent checks. Policy sees no plant, motor replay sees no decisions."""
    sample = Sample(**report["sample"])
    score = report["score"]
    for k, key in (("qpos", "state"), ("ctrl", "control"), ("rgb", "camera")):
        assert sha(tape[k]) == score[key + "_sha256"]
    n = round(0.001 / tape["dt"])
    q = tape["qpos"][:, :58]
    commands = []
    policy, stamps, reference = decide(
        report["policy"]["mode"],
        q.copy(),
        n,
        tape["camera_ms"],
        tape["rgb"],
        commands=commands,
    )
    np.testing.assert_array_equal(
        np.repeat(commands, n * 2, axis=0), tape["ctrl"][:, :22]
    )
    tick = stamps["end"]
    assert reference == report["reference_sha256"] and stamps == report["times_ms"]
    assert policy.log == report["policy"] and len(q) == n * tick + 1
    m = build(sample)
    prove(m, tape["qpos"], tape["ctrl"])
    assert score == evaluate(sample, m, tape, policy.log, stamps, score["torque_clips"])


def save(path, report, tape):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix(".json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    if tape is not None:
        np.savez_compressed(path.with_suffix(".npz"), **tape)


def automatic(seed, slippery=False):
    """Sample one scene. Only the plant receives the result, including the type."""
    from skill_trials import cases

    regime = "slippery" if slippery else "random"
    index = int(np.random.default_rng([seed, 311]).integers(2))
    sample = list(cases(seed, {regime: 1}))[index][1]
    return f"{regime}_{seed}", sample


def auto_record(key, report):
    from skill_trials import compact

    policy = report["policy"]
    return compact(key, report) | {
        "detected": policy.get("detected"),
        "observations": len(policy["images"]),
        "rim_push": "slide_goal_mm" in policy,
        "relock": policy.get("relock"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("card", "coin", "auto"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--mode", choices=("fixed", "predict", "guard", "push"))
    parser.add_argument("--seed", type=int, default=0, help="first auto scene seed")
    parser.add_argument("--count", type=int, default=1, help="consecutive auto seeds")
    parser.add_argument("--slippery", action="store_true", help="low-grip auto scenes")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    auto = args.kind == "auto"
    if args.count < 1 or args.seed < 0:
        parser.error("Use a positive count and nonnegative seed")
    if not auto and (args.count != 1 or args.seed or args.slippery):
        parser.error("--count, --seed and --slippery select auto scenes")
    mode = args.mode or ("push" if auto else "predict")
    if auto:
        root = args.out or OUT / "auto" / mode
        jobs = [
            automatic(seed, args.slippery)
            for seed in range(args.seed, args.seed + args.count)
        ]
    else:
        root = args.out or (OUT if mode == "predict" else OUT / mode) / "demo"
        jobs = [(args.kind, Sample(kind=args.kind))]
    eyes = None if args.check else Eyes()
    records = []
    try:
        for key, sample in jobs:
            path = root / key
            if args.check:
                report = json.loads(path.with_suffix(".json").read_text())
                assert (
                    report["sample"] == asdict(sample)
                    and report["policy"]["mode"] == mode
                )
                with np.load(path.with_suffix(".npz")) as src:
                    verify(report, dict(src))
            else:
                report, tape = run(sample, eyes, mode=mode)
                save(path, report, tape)
                verify(report, tape)
                del tape
            records.append((key, report))
            if args.count == 1:
                print(
                    path,
                    report["policy"].get("detected"),
                    json.dumps(report["score"], indent=2),
                )
            else:
                print(
                    key,
                    report["policy"].get("detected"),
                    report["score"]["passed"],
                    report["score"]["failures"],
                    flush=True,
                )
    finally:
        if eyes is not None:
            eyes.close()
    if args.count > 1:
        text = "".join(
            json.dumps(auto_record(key, report), allow_nan=False, separators=(",", ":"))
            + "\n"
            for key, report in records
        )
        index = root / f"{jobs[0][0]}_to_{args.seed + args.count - 1}.jsonl"
        if args.check:
            assert index.read_text() == text
        else:
            index.write_text(text)
        print(index)


if __name__ == "__main__":
    main()
