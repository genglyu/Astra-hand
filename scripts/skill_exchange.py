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
from skill_handoff import WRIST_STAGES, Exchange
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


def run(sample, eyes, *, correct=True):
    policy = Exchange(correct)
    dev = Drive(sample, policy.plan.robot, eyes, middle=True)
    clips = {}

    def execute(block):
        if block.stage == "transfer":
            clips["pickup"] = dev.clips
        eyes.wrist = block.stage in WRIST_STAGES
        return dev.execute(block)

    times, digest = stream(policy, execute)
    clips.update(all=dev.clips)
    clips.setdefault("pickup", dev.clips)
    tape = dev.trace.finish(dev.d)
    report = {
        "sample": asdict(sample),
        "times_ms": times,
        "policy": policy.log,
        "reference_sha256": digest,
        "clips": clips,
        "score": score(sample, dev.m, tape, policy.log, times, clips),
    }
    return report, tape


def verify(report, tape):
    """Robot-only decision replay, then a separate replay with the 73 motor channels."""
    sample = Sample(**report["sample"])
    q = tape["qpos"]
    n = round(0.001 / tape["dt"])
    commands = []
    policy, times, digest = replay(
        Exchange(report["policy"]["correct"]),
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
    assert report["score"] == score(sample, m, tape, policy.log, times, report["clips"])


def faults(report, tape):
    """Intervene only at a decision boundary. Never reuse later frames."""
    from dataclasses import replace

    results = {}
    for stage, field, expected in (
        ("align_left", "wrist", "align_left_rgb"),
        ("trim", "wrist", "trim_rgb"),
        ("rim", "wrist", "rim_rgb"),
        ("rim", "encoders", "rim_gap"),
        ("back", "wrist", "back_rgb"),
        ("restore", "wrist", "restore_rgb"),
    ):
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
            else:
                from t800_dual import LH

                for frame in frames:
                    frame.q[LH] = q[report["times_ms"]["rim"] * n, LH]
            return replace(reply, frames=tuple(frames))

        policy, stamps, _ = replay(
            Exchange(report["policy"]["correct"]),
            q,
            n,
            tape["camera_ms"],
            tape["rgb"],
            fault,
            dual=True,
        )
        assert applied == stamps["end"] and policy.log["outcome"] == expected
        results[stage + "_" + field] = {
            "ms": applied,
            "outcome": expected,
            "opened": "open" in stamps,
        }
    return results


def audit(report, tape, eyes):
    from skill_audit import reconstruct

    verify(report, tape)
    checks = reconstruct(report, tape, eyes, dual=True)
    return {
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
        help="calibrate the left aperture without a disk",
    )
    p.add_argument(
        "--seed", type=int, help="draw a random coin, otherwise use the nominal setup"
    )
    p.add_argument("--slippery", action="store_true")
    p.add_argument("--out", type=Path, default=OUT / "exchange/demo")
    p.add_argument(
        "--report",
        type=Path,
        help="write the full report and optional audit to a separate JSON",
    )
    args = p.parse_args()
    if args.empty:
        if (
            args.check
            or args.audit
            or args.record
            or args.still
            or args.seed is not None
            or args.slippery
        ):
            p.error("--empty does not use a recording or sample")
        record = [empty(dt) for dt in (250, 125, 62.5)]
        print(json.dumps(record, indent=2))
    else:
        if args.record and (args.still or args.slippery or args.seed is not None):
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
            else dict(cases(args.seed, {name: 1}))[name + "_coin_00"]
        )
        key = "nominal" if args.seed is None else f"{name}_{args.seed}"
        path = args.record or args.out / (key + ("_still" if args.still else "_servo"))
        eyes = PairEyes()
        try:
            if args.check or args.record:
                report = json.loads(path.with_suffix(".json").read_text())
                if not args.record:
                    assert report["sample"] == asdict(sample) and report["policy"][
                        "correct"
                    ] == (not args.still)
                with np.load(path.with_suffix(".npz")) as src:
                    tape = dict(src)
            else:
                report, tape = run(sample, eyes, correct=not args.still)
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
