"""Execute or reproduce a reset-free trajectory from the desk to an old left rim grip."""

from dataclasses import asdict

import mujoco as mj
import numpy as np
from dual_trial import MIRROR
from mujoco.rollout import Rollout
from pass_plan import MEETING
from scipy.spatial.transform import Rotation
from skill_drive import Drive
from skill_entry import actuator_check, evaluate, replay, sha, stream
from skill_handoff import WRIST_STAGES, Approach, Exchange
from skill_receive import kinematic, pose
from skill_world import Sample, build, initial
from t800_dual import AL, NQ
from wrist_coin import PINCH_NORMAL


def target():
    """Absolute target implied by the old left wrist and nominal disk frame."""
    m = kinematic()
    d = mj.MjData(m)
    d.qpos[AL] = MEETING[:7]
    mj.mj_kinematics(m, d)
    center, rot = pose(d, "left")
    return center, rot @ MIRROR @ PINCH_NORMAL


def prefix(tape, ms):
    """The first pickup must pass its original test before the handoff."""
    k = ms * round(0.001 / tape["dt"])
    start = {key: tape[key][:k] for key in ("qvel", "ctrl", "force", "depth_mm")}
    for key in ("force", "depth_mm"):
        start[key] = start[key][:, :5]
    start.update(
        dt=tape["dt"],
        qpos=tape["qpos"][: k + 1],
        rgb=tape["rgb"][tape["camera_ms"] < ms],
    )
    return start


def longest(mask):
    edges = np.diff(np.r_[0, mask.astype(int), 0])
    a, b = np.where(edges == 1)[0], np.where(edges == -1)[0]
    if not len(a):
        return 0, 0
    k = (b - a).argmax()
    return int(a[k]), int(b[k])


def score(sample, m, tape, log, times, clips):
    n = round(0.001 / tape["dt"])
    end = times["end"]
    start = times.get("transfer", end)
    q, f = tape["qpos"], tape["force"]
    assert q.shape == (end * n + 1, NQ + 7) and f.shape == (end * n, 7)
    pickup = evaluate(
        sample, m, prefix(tape, start), log["pickup"], times, clips["pickup"]
    )
    failures = []
    if not pickup["passed"]:
        failures.extend("pickup_" + key for key in pickup["failures"])
    if log["outcome"] != "confirmed" and log["outcome"] != "pickup_stopped":
        failures.append(log["outcome"])
    speed, excess, bad = actuator_check(m, tape)
    if speed > 1 or excess > 1e-5 or bad or clips["all"]:
        failures.append("actuator_limits")
    depth = tape["depth_mm"]
    # No left engagement before commanded closure. The middle finger is
    # permitted solely during the original tabletop push.
    k = times.get("rim", end) * n
    turn = times.get("turn", end) * n
    if any(
        (
            np.any(f[:, 3]),
            np.any(depth[:, 3]),
            np.any(f[:k, 5:]),
            np.any(depth[:k, 5:]),
            np.any(f[turn:, 4]),
            np.any(depth[turn:, 4]),
            np.any(f[start * n :, 0]),
            np.any(depth[start * n :, 0]),
        )
    ):
        failures.append("unexpected_contact")
    peak = float(f[:, [1, 2, 4, 5, 6]].max())
    overlap = depth.max(0)
    if peak > 2.75 or overlap[0] > 0.13 or max(overlap[1:]) > 0.16:
        failures.append("contact_limit")
    result = {
        "pickup": pickup,
        "speed_ratio": speed,
        "excess_rad": excess,
        "soft_errors": bad,
        "peak_digit_n": peak,
        "overlap_mm": overlap.tolist(),
        "steps": len(f),
        "peak_receiver_n": float(f[:, 5:7].max()),
        "peak_right_after_lift_n": float(f[start * n :, 1:3].max(initial=0)),
        "frames": len(tape["rgb"]),
        "clips": clips["all"],
        "state_sha256": sha(q),
        "control_sha256": sha(tape["ctrl"]),
        "camera_sha256": sha(tape["rgb"]),
    }
    if "transfer" in times:
        right = f[:, 1:3].min(1)
        left = f[:, 5:7].min(1)
        shared = longest(np.minimum(right, left) > 0.03)
        unheld = int(np.sum(np.maximum(right, left)[times["proof"] * n :] <= 0.02))
        common = (shared[1] - shared[0]) / n
        result.update(
            unsupported_steps=unheld,
            shared_window_ms=[t / n for t in shared],
            shared_ms=common,
        )
        if unheld:
            failures.append("unsupported")
        if "open" in times and (
            common < 100 or not shared[0] < times["open"] * n < shared[1]
        ):
            failures.append("poor_transfer")
        if "back" in times:
            alone = slice(times["back"] * n, None)
            result["left_min_n"] = float(left[alone].min())
            result["right_max_n"] = float(f[alone, 1:3].max())
            if result["left_min_n"] <= 0.03 or result["right_max_n"] > 0:
                failures.append("not_left_only")
        if "restore" in times:
            center, normal = target()
            xyz = q[:, NQ : NQ + 3] * 1000
            basis = Rotation.from_quat(q[-1, NQ + 3 :], scalar_first=True).as_matrix()
            angle = float(
                np.rad2deg(np.arccos(np.clip(abs(basis[:, 2] @ normal), 0, 1)))
            )
            err = float(np.linalg.norm(xyz[-1] - center))
            jitter = float(np.linalg.norm(xyz[-300 * n :] - xyz[-1], axis=1).max())
            shift = float(np.linalg.norm(xyz[-1] - xyz[times["restore"] * n]))
            arm = float(np.max(np.abs(q[-1, AL] - MEETING[:7])))
            result.update(
                target_mm=center.tolist(),
                final_mm=xyz[-1].tolist(),
                error_mm=err,
                normal_deg=angle,
                settling_mm=jitter,
                solo_travel_mm=shift,
                left_arm_error_rad=arm,
            )
            if err > 2.5 or angle > 8 or jitter > 0.35 or shift < 45 or arm > 0.002:
                failures.append("off_target")
    result.update(passed=not failures, failures=failures)
    return result


def cycle_score(sample, m, tape, log, times, clips):
    """Score both transfers. A good return can never rescue a failed first pass."""
    from magic_drop_plan import GRIP
    from pass_plan import controls, frames
    from skill_return import start_pose
    from t800_dual import AR, HEAD, LH, NATIVE, RH

    if "ret_wait" not in times:
        return score(sample, m, tape, log, times, clips)
    n = round(0.001 / tape["dt"])
    end = times["end"]
    t0 = times["ret_wait"]
    k = t0 * n
    q, f, depth = (tape[name] for name in ("qpos", "force", "depth_mm"))
    assert q.shape == (end * n + 1, NQ + 7) and f.shape == depth.shape == (end * n, 7)
    before = {name: tape[name][:k] for name in ("qvel", "ctrl", "force", "depth_mm")}
    before.update(
        qpos=q[: k + 1],
        camera_ms=tape["camera_ms"][tape["camera_ms"] < t0],
        rgb=tape["rgb"][tape["camera_ms"] < t0],
        dt=tape["dt"],
    )
    first = score(
        sample,
        m,
        before,
        log | {"outcome": "confirmed"},
        {name: t for name, t in times.items() if t < t0} | {"end": t0},
        {"pickup": clips["pickup"], "all": clips["handoff"]},
    )
    failures = ["handoff_" + key for key in first["failures"]]
    if log["outcome"] != "confirmed":
        failures.append(log["outcome"])
    speed, excess, bad = actuator_check(m, tape)
    if speed > 1 or excess > 1e-5 or bad or clips["all"]:
        failures.append("actuator_limits")
    rim = times.get("ret_rim", end) * n
    for data in (f, depth):
        if np.any(data[k:, [0, 3, 4]]) or np.any(data[k:rim, 1:3]):
            failures.append("return_unexpected_contact")
            break
    peak = float(f[:, [1, 2, 4, 5, 6]].max())
    overlap = depth.max(0)
    if peak > 2.75 or overlap[0] > 0.13 or max(overlap[1:]) > 0.16:
        failures.append("contact_limit")
    right, left = f[:, 1:3].min(1), f[:, 5:7].min(1)
    unheld = int(np.sum(np.maximum(right, left)[times["proof"] * n :] <= 0.02))
    shared = longest(np.minimum(right, left)[k:] > 0.03)
    common = (shared[1] - shared[0]) / n
    if unheld:
        failures.append("unsupported")
    if "ret_open" in times and (
        common < 100 or not k + shared[0] < times["ret_open"] * n < k + shared[1]
    ):
        failures.append("poor_return")
    result = {
        "handoff": first,
        "steps": len(f),
        "frames": len(tape["rgb"]),
        "wrist_pairs": int(np.sum(tape["camera_ms"] >= t0)),
        "speed_ratio": speed,
        "excess_rad": excess,
        "soft_errors": bad,
        "clips": clips["all"],
        "peak_digit_n": peak,
        "overlap_mm": overlap.tolist(),
        "peak_receiver_n": float(f[k:, 1:3].max()),
        "unsupported_steps": unheld,
        "shared_window_ms": [(k + t) / n for t in shared],
        "shared_ms": common,
        "state_sha256": sha(q),
        "control_sha256": sha(tape["ctrl"]),
        "camera_sha256": sha(tape["rgb"]),
    }
    if "ret_away" in times:
        alone = slice(times["ret_away"] * n, None)
        result.update(
            right_min_n=float(right[alone].min()), left_max_n=float(f[alone, 5:7].max())
        )
        if result["right_min_n"] <= 0.03 or result["left_max_n"] > 0:
            failures.append("not_right_only")
    if "ready" in times:
        a = times["ready"] * n
        assert end * n - a == 200 * n
        center, normal = target()
        xyz = q[:, NQ : NQ + 3] * 1e3
        axes = Rotation.from_quat(q[a:, NQ + 3 :], scalar_first=True).as_matrix()[
            :, :, 2
        ]
        angle = float(np.max(np.rad2deg(np.arccos(np.clip(abs(axes @ normal), 0, 1)))))
        err = float(np.max(np.linalg.norm(xyz[a:] - center, axis=1)))
        jitter = float(np.max(np.linalg.norm(xyz[-300 * n :] - xyz[-1], axis=1)))
        # All 29 body joints plus all 44 hand commands must match the old start
        # throughout its 200 ms stationary hold. Loaded finger angles need not
        # equal the idealized free-space initialization.
        _, parked, hold, open_left, _ = start_pose()
        left_axes, _ = frames(kinematic())
        q0 = np.zeros(NQ)
        q0[AL], q0[AR], q0[HEAD] = parked, MEETING[7:], [0.16, 0.0]
        q0[RH], q0[LH] = GRIP, controls(left_axes[2] @ MIRROR)[2]
        joint = float(np.max(np.abs(q[a:, NATIVE] - q0[NATIVE])))
        hand = float(np.max(np.abs(tape["ctrl"][a:, :44] - np.r_[hold, open_left])))
        result.update(
            target_mm=center.tolist(),
            final_mm=xyz[-1].tolist(),
            error_mm=err,
            normal_deg=angle,
            settling_mm=jitter,
            body_error_rad=joint,
            hand_command_error_rad=hand,
            right_finger_error_rad=float(np.max(np.abs(q[a:, RH] - q0[RH]))),
            left_finger_error_rad=float(np.max(np.abs(q[a:, LH] - q0[LH]))),
        )
        if err > 2.5 or angle > 8 or jitter > 0.35:
            failures.append("return_off_target")
        if joint > 0.002 or hand > 1e-13:
            failures.append("start_reference")
    elif log["outcome"] == "confirmed":
        raise AssertionError("missing hold at the old start")
    result.update(passed=not failures, failures=failures)
    return result


def policy_for(
    correct,
    early,
    cycle,
    resume=None,
    refine=False,
    fusion=False,
    balance=False,
    orient=False,
):
    if resume:
        from skill_continue import EarlyNext, NextPass

        policy = (EarlyNext if early else NextPass)(correct, mode=resume)
    elif cycle:
        from skill_return import EarlyReturn, Return

        policy = (EarlyReturn if early else Return)(correct)
    else:
        if refine or fusion or balance or orient:
            raise ValueError("These options apply only to the return")
        return (Approach if early else Exchange)(correct)
    if refine:
        policy.log["refine"] = True
    if fusion:
        policy.log["fusion"] = True
    if balance:
        policy.log["balance"] = True
    if orient:
        policy.log["orient"] = True
    return policy


def continuation(log):
    if "demo" not in log:
        return None
    if "left_brake" in log:
        return "brake"
    if log.get("use_donor_hold"):
        return "hold"
    if log.get("track_left"):
        return "track"
    return "wait" if log.get("allow_settling") else "original"


def recorded_policy(report):
    log = report["policy"]
    return policy_for(
        log["correct"],
        "standoff_mm" in log,
        "return" in log,
        continuation(log),
        log.get("refine", False),
        log.get("fusion", False),
        log.get("balance", False),
        log.get("orient", False),
    )


def assess(sample, m, tape, log, times, clips):
    if "demo" in log:
        from skill_continue import continuation_score

        return continuation_score(sample, m, tape, log, times, clips)
    fn = cycle_score if "return" in log else score
    return fn(sample, m, tape, log, times, clips)


def drive(sample, eyes, policy, *, cycle, prepare_brake):
    """Integrate one uninterrupted policy. Scoring starts after this function."""
    dev = Drive(
        sample, policy.plan.robot, eyes, middle=True, prepare_brake=prepare_brake
    )
    clips = {}

    def execute(block):
        if block.stage == "transfer":
            clips["pickup"] = dev.clips
        if block.stage == "ret_wait":
            clips["handoff"] = dev.clips
        if block.stage == "demo_align":
            clips["return"] = dev.clips
        if cycle:
            eyes.both = (
                block.stage.startswith(("ret_", "demo_")) or block.stage == "ready"
            )
        eyes.wrist = block.stage in WRIST_STAGES or (cycle and eyes.both)
        return dev.execute(block, policy.expose if cycle and eyes.both else None)

    times, digest = stream(policy, execute)
    clips.update(all=dev.clips)
    clips.setdefault("pickup", dev.clips)
    return dev, times, digest, clips


def run(
    sample,
    eyes,
    *,
    correct=True,
    early=False,
    cycle=False,
    resume=None,
    refine=False,
    fusion=False,
    balance=False,
    orient=False,
):
    cycle = cycle or resume is not None
    policy = policy_for(correct, early, cycle, resume, refine, fusion, balance, orient)
    dev, times, digest, clips = drive(
        sample, eyes, policy, cycle=cycle, prepare_brake=resume == "brake"
    )
    tape = dev.trace.finish(dev.d)
    report = {
        "sample": asdict(sample),
        "times_ms": times,
        "policy": policy.log,
        "reference_sha256": digest,
        "clips": clips,
        "score": assess(sample, dev.m, tape, policy.log, times, clips),
    }
    return report, tape


def verify(report, tape):
    """Robot-only decision replay, then a separate replay with the 73 motor channels."""
    sample = Sample(**report["sample"])
    q = tape["qpos"]
    n = round(0.001 / tape["dt"])
    commands = []
    policy, times, digest = replay(
        recorded_policy(report),
        q[:, :NQ].copy(),
        n,
        tape["camera_ms"],
        tape["rgb"],
        commands=commands,
        dual=True,
    )
    assert times == report["times_ms"] and digest == report["reference_sha256"]
    assert policy.log == report["policy"]
    np.testing.assert_array_equal(
        np.repeat(commands, 2 * n, axis=0), tape["ctrl"][:, :44]
    )
    m = build(sample, dual=True)
    d = initial(m, sample, policy.plan.robot)
    np.testing.assert_array_equal(q[0], d.qpos)
    with Rollout() as lab:
        state, _ = lab.rollout(m, d, np.r_[0.0, d.qpos, d.qvel], tape["ctrl"])
    np.testing.assert_array_equal(state[0, :, 1 : m.nq + 1], q[1:])
    np.testing.assert_array_equal(state[0, :, m.nq + 1 : m.nq + 1 + NQ], tape["qvel"])
    assert report["score"] == assess(
        sample, m, tape, policy.log, times, report["clips"]
    )


def faults(report, tape):
    """Intervene only at a decision boundary. Never reuse later frames."""
    from dataclasses import replace

    results = {}
    cases = [
        ("align_left", "wrist", "align_left_rgb"),
        ("trim", "wrist", "trim_rgb"),
        ("rim", "wrist", "rim_rgb"),
        ("rim", "encoders", "rim_gap"),
        ("back", "wrist", "back_rgb"),
        ("restore", "wrist", "restore_rgb"),
    ]
    if "precheck" in report["times_ms"]:
        cases.append(("precheck", "wrist", "precheck_rgb"))
    cycle = "return" in report["policy"]
    if cycle:
        cases.extend(
            [
                ("ret_align", "wrist", "ret_align_rgb"),
                ("ret_rim", "wrist", "ret_rim_rgb"),
                ("ret_rim", "encoders", "ret_rim_gap"),
                ("ready", "wrist", "ready_rgb"),
                ("ready", "frozen", "ready_rgb"),
            ]
        )
    if "demo" in report["policy"]:
        for stage in (
            "demo_align",
            "demo_fit",
            "demo_rim",
            "demo_settle",
            "demo_open",
            "demo_show",
        ):
            if stage in report["times_ms"]:
                cases.append((stage, "wrist", stage + "_rgb"))
        cases.append(("demo_rim", "encoders", "demo_rim_gap"))
    for stage, field, expected in cases:
        q = tape["qpos"][:, :NQ].copy()
        n = round(0.001 / tape["dt"])
        applied = None

        def fault(label, reply, stage=stage, field=field, q=q, n=n):
            nonlocal applied
            assert applied is None, "an unapproved motion followed a fault"
            if label != stage:
                return reply
            applied = reply.tick
            frames = list(reply.frames)
            if field == "wrist":
                frames[-1] = replace(frames[-1], rgb=np.zeros_like(frames[-1].rgb))
            elif field == "frozen":
                frames[-1] = replace(frames[-1], rgb=frames[0].rgb)
            else:
                from t800_dual import LH, RH

                joints = RH if stage == "ret_rim" else LH
                for frame in frames:
                    frame.q[joints] = q[report["times_ms"][stage] * n, joints]
            return replace(reply, frames=tuple(frames))

        policy, stamps, _ = replay(
            recorded_policy(report),
            q,
            n,
            tape["camera_ms"],
            tape["rgb"],
            fault,
            dual=True,
        )
        assert applied == stamps["end"] and policy.log["outcome"] == expected, (
            stage,
            field,
            policy.log["outcome"],
        )
        results[stage + "_" + field] = {
            "ms": applied,
            "outcome": expected,
            "opened": "open" in stamps,
        }
        if cycle:
            results[stage + "_" + field]["left_opened"] = "ret_open" in stamps
        if "demo" in report["policy"]:
            results[stage + "_" + field]["last_opened"] = "demo_open" in stamps
    return results


def audit(report, tape, eyes):
    from skill_audit import reconstruct

    verify(report, tape)
    checks = reconstruct(report, tape, eyes, dual=True)
    extra = {}
    if "demo" in report["policy"]:
        from skill_continue import match_demo

        extra["demo_references"] = match_demo()
    return {
        **extra,
        "reconstructed": checks,
        "faults": faults(report, tape)
        if report["policy"]["outcome"] == "confirmed"
        else {},
    }


def main():
    import argparse
    import json
    from pathlib import Path

    from skill_entry import save
    from skill_handoff import PairEyes
    from skill_receive import empty
    from skill_trials import cases
    from skill_world import OUT

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument(
        "--audit",
        action="store_true",
        help="reconstruct contacts and frames and inject sensor faults",
    )
    p.add_argument(
        "--record", type=Path, help="verify any saved exchange .json/.npz pair"
    )
    p.add_argument(
        "--still",
        action="store_true",
        help="hold the receiver still during the optical correction",
    )
    p.add_argument(
        "--empty",
        action="store_true",
        help="calibrate the left aperture without a disk, or the right with --return",
    )
    p.add_argument(
        "--seed", type=int, help="draw a random coin, otherwise use the nominal setup"
    )
    p.add_argument(
        "--index",
        type=int,
        default=0,
        help="condition number in the selected seed and friction regime",
    )
    p.add_argument("--slippery", action="store_true")
    p.add_argument(
        "--orient",
        action="store_true",
        help="use both wrist views to tilt the receiving right hand",
    )
    p.add_argument(
        "--balance",
        action="store_true",
        help="blend the loaded left hand to the old donor preload while the right approaches",
    )
    p.add_argument(
        "--fusion",
        action="store_true",
        help="fit simultaneous wrist outlines jointly if the standard return gate is uncertain",
    )
    p.add_argument(
        "--refine",
        action="store_true",
        help="use the existing constrained silhouette fit on uncertain return images",
    )
    p.add_argument(
        "--return",
        dest="cycle",
        action="store_true",
        help="return the coin to the old right rim grip and test the first 200 ms",
    )
    p.add_argument(
        "--early",
        action="store_true",
        help="estimate receiver offset before the left thumb enters the pinch",
    )
    p.add_argument(
        "--continue",
        dest="resume",
        choices=("original", "wait", "track", "hold", "brake"),
        help="continue from the donor hold into the old left-hand pass",
    )
    p.add_argument("--out", type=Path, default=OUT / "exchange/demo")
    p.add_argument(
        "--report",
        type=Path,
        help="write the full report and optional audit to a separate JSON",
    )
    args = p.parse_args()
    if args.index < 0 or (args.index and args.seed is None):
        p.error("--index requires a nonnegative number and --seed")
    if args.resume:
        args.cycle = True
    if (args.refine or args.fusion or args.balance or args.orient) and not args.cycle:
        p.error("the return options require --return or --continue")
    if args.empty:
        if (
            args.refine
            or args.fusion
            or args.balance
            or args.orient
            or (args.resume and args.resume != "brake")
            or args.check
            or args.audit
            or args.record
            or args.still
            or args.early
            or args.seed is not None
            or args.slippery
        ):
            p.error("--empty does not use a recording or sample")
        if args.resume == "brake":
            from skill_gap import empty as empty_brake

            record = [empty_brake(dt) for dt in (250, 125, 62.5)]
        elif args.cycle:
            from skill_return import empty_right

            record = [empty_right(dt) for dt in (250, 125, 62.5)]
        else:
            record = [empty(dt) for dt in (250, 125, 62.5)]
        print(json.dumps(record, indent=2))
    else:
        if args.record and (
            args.still
            or args.slippery
            or args.early
            or args.cycle
            or args.seed is not None
        ):
            p.error("--record uses the recorded mode and initial state")
        if (
            args.seed is not None
            and args.seed < 0
            or args.slippery
            and args.seed is None
        ):
            p.error("use --seed with a nonnegative integer")
        name = "slippery" if args.slippery else "random"
        sample = (
            Sample(kind="coin")
            if args.seed is None
            else dict(cases(args.seed, {name: args.index + 1}))[
                f"{name}_coin_{args.index:02d}"
            ]
        )
        key = "nominal" if args.seed is None else f"{name}_{args.seed}"
        key += f"_{args.index:02d}" if args.index else ""
        key += "_early" if args.early else ""
        key += "_still" if args.still else "_servo"
        key += "_return" if args.cycle else ""
        key += "_refined" if args.refine else ""
        key += "_fusion" if args.fusion else ""
        key += "_balanced" if args.balance else ""
        key += "_oriented" if args.orient else ""
        key += "_" + args.resume if args.resume else ""
        path = args.record or args.out / key
        if args.check or args.record:
            report = json.loads(path.with_suffix(".json").read_text())
            cycle = "return" in report["policy"]
            if not args.record:
                assert args.resume == continuation(report["policy"])
                assert args.refine == report["policy"].get("refine", False)
                assert args.fusion == report["policy"].get("fusion", False)
                assert args.balance == report["policy"].get("balance", False)
                assert args.orient == report["policy"].get("orient", False)
                assert args.cycle == cycle and args.early == (
                    "standoff_mm" in report["policy"]
                )
        else:
            cycle = args.cycle
        if cycle:
            from skill_return import BothEyes

            eyes = BothEyes()
        else:
            eyes = PairEyes()
        try:
            if args.check or args.record:
                if not args.record:
                    assert report["sample"] == asdict(sample) and report["policy"][
                        "correct"
                    ] == (not args.still)
                with np.load(path.with_suffix(".npz")) as src:
                    tape = dict(src)
            else:
                report, tape = run(
                    sample,
                    eyes,
                    correct=not args.still,
                    early=args.early,
                    cycle=cycle,
                    resume=args.resume,
                    refine=args.refine,
                    fusion=args.fusion,
                    balance=args.balance,
                    orient=args.orient,
                )
                save(path, report, tape)
            record = {"report": report}
            if args.audit:
                record["audit"] = audit(report, tape, eyes)
            else:
                verify(report, tape)
            print(path, report["policy"]["outcome"])
            print(json.dumps(report["score"], indent=2))
        finally:
            eyes.close()
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
