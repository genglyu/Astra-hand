"""Resume the four motion phases of the balanced left-hand pass, without a reset."""

from functools import lru_cache

import numpy as np
from dual_pass import BALANCED_EMPTY_MM, WINDOWS, aperture, aperture_ok, consistent
from dual_trial import MIRROR, SIDES, motion
from dual_vision import observe
from magic_drop_plan import GRIP, change
from pass_plan import DURATION, MEETING, controls, frames, receive, retract
from skill_drive import Block
from skill_handoff import Approach, finger_ok
from skill_policy import require
from skill_receive import kinematic
from skill_return import Return, planar, start_pose, unpack
from t800_dual import AL, AR, HEAD, LH, NQ, RH
from wrist_coin import unit
from wrist_profile import DIAMETER
from wrist_review import pair


@lru_cache
def references():
    """Generate the old motor references only. No free joint or object pose."""
    m = kinematic()
    left, right = frames(m)
    end, first, hold, _, _ = start_pose()
    show = retract(m, "left", left, unit(np.r_[0.14, 0.98, 0.16]), 93.0)
    clk = np.arange(DURATION + 1)
    q = np.zeros((DURATION + 1, NQ))
    q[:, AL] = (
        first
        + change(clk, 200, 1070, first, MEETING[:7])
        + change(clk, 2940, 3960, MEETING[:7], show)
    )
    q[:, AR] = MEETING[7:] + change(clk, 2350, 3210, MEETING[7:], end)
    q[:, HEAD] = (
        [0.16, 0.0]
        + change(clk, 200, 1130, np.r_[0.16, 0.0], np.r_[-0.14, -0.88])
        + change(clk, 3450, 4450, np.r_[-0.14, -0.88], np.r_[0.16, 0.22])
    )
    t = clk[:-1:2]
    take, opened = receive(m, t, left[2] @ MIRROR, balanced=True)
    release = controls(right[2])[1]
    give = hold + change(t, 1890, 2190, hold, release)
    q[:, RH] = GRIP
    q[:, LH] = opened
    return motion(q), np.c_[give, take]


def match_demo():
    """Offline check against the earlier script on its own disposable model."""
    from dual_trial import model
    from pass_plan import plan
    from skill_entry import sha

    m = model()
    _, arm, hand = plan(m, receiver="left", balanced=True)
    ours, commands = references()
    np.testing.assert_array_equal(ours, arm)
    np.testing.assert_array_equal(
        commands.repeat(round(0.002 / m.opt.timestep), axis=0), hand
    )
    return {
        "duration_ms": DURATION,
        "motion_sha256": sha(arm),
        "hand_500hz_sha256": sha(commands),
    }


class NextPass(Return):
    def __init__(self, correct=True, *, mode="original"):
        super().__init__(correct)
        if mode not in ("original", "wait", "track", "hold", "brake"):
            raise ValueError("Unknown pass mode")
        self.settle = mode != "original"
        self.adjust = mode in ("track", "hold", "brake")
        self.rebalance = mode in ("hold", "brake")
        self.brake = None
        if mode == "brake":
            from skill_gap import Settings

            self.brake = Settings()
            self.log["left_brake"] = self.brake._asdict()

    def expose(self, frame, stage, *, pixels=planar):
        if not stage.startswith("demo_"):
            return super().expose(frame, stage, pixels=pixels)
        dual = stage in ("demo_align", "demo_fit", "demo_rim", "demo_settle")
        sides = SIDES if dual else ("left",)
        rgb = pixels(frame)
        reading = {side: observe(rgb[side], side) for side in sides}
        row = {
            "stage": stage,
            "ms": frame.t,
            "reading": reading,
            "gap_mm": aperture(kinematic(), frame.q, "left"),
        }
        if dual:
            row["comparison"] = consistent(kinematic(), frame.q, reading)
            if stage in ("demo_align", "demo_fit") and self.adjust:
                from pass_stereo import fit

                row["fit"] = fit(kinematic(), frame.q, rgb, reading)
        return row

    def gate(self, reply, stage, i):
        sides = SIDES if i < 3 else ("left",)
        images = [unpack(frame) for frame in reply.frames]
        rows = self.measurements(reply, stage)
        self.log["demo"].extend(rows)
        for side in sides:
            require(
                not np.array_equal(images[0][side], images[1][side])
                and pair(rows[0]["reading"][side], rows[1]["reading"][side], "pinch"),
                stage + "_rgb",
            )
        if i < 3:
            require(
                all(row["comparison"]["accepted"] for row in rows), stage + "_stereo"
            )
        if i == 1 and self.adjust:
            require(all(r["fit"]["accepted"] for r in rows), stage + "_shape")
            a, b = (np.array(r["fit"]["slot_error_mm"]["left"]) for r in rows)
            require(np.linalg.norm(a - b) < 0.45, stage + "_drift")
            self.log[stage + "_mm"] = (0.5 * (a + b)).tolist()
        gaps = [r["gap_mm"] for r in rows]
        if i == 2:
            if stage == "demo_settle":
                require(finger_ok(gaps), stage + "_gap")
            elif not aperture_ok(*gaps, empty=BALANCED_EMPTY_MM):
                # A pair straddling the expected size while still closing can
                # be re-observed once at rest. Never release on stale open data.
                require(
                    self.settle
                    and 27.5 < min(gaps)
                    and max(gaps) < 28.5
                    and gaps[0] >= gaps[1],
                    stage + "_gap",
                )
                return False
        if i > 2:
            require(max(abs(g - DIAMETER) for g in gaps) < 0.25, stage + "_gap")
        return True

    def task(self):
        self.log["demo"] = []
        if self.settle:
            self.log["allow_settling"] = True
        if self.adjust:
            self.log["track_left"] = True
        if self.rebalance:
            self.log["use_donor_hold"] = True
        yield from super().task()
        arm, u = references()
        # The last 200 ms already used the old references and its first
        # right-wrist gate. Start the moving phase at t = 200 ms exactly.
        a = 200
        for i, (stage, b) in enumerate(
            (
                ("demo_align", 1240),
                ("demo_rim", 1890),
                ("demo_open", 2300),
                ("demo_show", DURATION),
            ),
            1,
        ):
            r = yield Block(
                stage,
                (arm[:, a : b + 1], u[a // 2 : b // 2]),
                tuple(b - x for x in WINDOWS[i]),
                left_brake=self.brake if i in (2, 3) else None,
            )
            if not self.gate(r, stage, i):
                assert i == 2 and b == 1890
                hold = (
                    arm[:, b : b + 1].repeat(151, axis=1),
                    np.tile(u[b // 2 - 1], (75, 1)),
                )
                r = yield Block("demo_settle", hold, (100, 40), left_brake=self.brake)
                self.gate(r, "demo_settle", i)
            if i == 1 and self.adjust:
                from skill_exchange import target
                from skill_receive import reach
                from t800_plan import smooth

                left, _ = frames(kinematic())
                goal = target()[0] + left @ MIRROR @ np.array(self.log["demo_align_mm"])
                aim = reach("left", goal, left, MEETING[:7])
                # Keep the donor still and recheck before admitting the
                # closing trajectory. Remove this shift after separation.
                rec = self.plan
                rec.last = arm[0, b].copy()
                rec.hands = u[b // 2 - 1].copy()
                r = yield rec.move("demo_fit", 380, 140, al=aim, look=True)
                self.gate(r, "demo_fit", i)
                require(
                    np.linalg.norm(self.log["demo_fit_mm"]) < 0.65, "demo_misaligned"
                )
                q = arm[0].copy()
                fraction = 1 - smooth((np.arange(DURATION + 1) - 2360) / 560)
                q[:, AL] += np.outer(fraction, aim - MEETING[:7])
                arm = motion(q)
            if i == 3 and self.rebalance:
                # The receiver is now the sole holder. After the old optical
                # and aperture gate, release the receiver closing bias smoothly
                # to the same load-compensated setpoint used by the donor.
                from t800_plan import smooth

                left, _ = frames(kinematic())
                hold = controls(left[2] @ MIRROR, grip=0.38)[0]
                u = u.copy()
                gain = smooth((np.arange(b, DURATION, 2) - b) / 420)
                u[b // 2 :, 22:] += np.outer(gain, hold - u[b // 2, 22:])
            a = b


class EarlyNext(NextPass, Approach):
    """Run the same continuation with the first receiver observing earlier."""


def carried(m, q):
    """Receiver-local displacement of the free coin. Post-run evidence only."""
    import mujoco as mj
    from t800_dual import LEFT_PALM
    from wrist_profile import DISK

    d = mj.MjData(m)
    b = d.body(LEFT_PALM)
    offsets = np.empty((len(q), 3))
    for i, state in enumerate(q):
        d.qpos[:] = state
        mj.mj_kinematics(m, d)
        xyz = (state[NQ : NQ + 3] - b.xpos) * 1000
        offsets[i] = MIRROR @ b.xmat.reshape(3, 3).T @ xyz - DISK
    return offsets


def continuation_score(sample, m, tape, log, times, clips):
    """Keep all three contacts as distinct events in one physical timeline."""
    from skill_entry import actuator_check, sha
    from skill_exchange import cycle_score, longest

    if "demo_align" not in times:
        return cycle_score(sample, m, tape, log, times, clips)
    n = round(0.001 / tape["dt"])
    start = times["demo_align"]
    end = times["end"]
    split = start * n
    base = times["ready"] * n
    assert base + 200 * n == split
    q, f, depth = (tape[k] for k in ("qpos", "force", "depth_mm"))
    assert len(q) == len(f) + 1 == end * n + 1
    before = {k: tape[k][:split] for k in ("qvel", "ctrl", "force", "depth_mm")}
    seen = tape["camera_ms"] < start
    before.update(
        qpos=q[: split + 1],
        camera_ms=tape["camera_ms"][seen],
        rgb=tape["rgb"][seen],
        dt=tape["dt"],
    )
    first = cycle_score(
        sample,
        m,
        before,
        log | {"outcome": "confirmed"},
        {k: v for k, v in times.items() if v < start} | {"end": start},
        clips | {"all": clips["return"]},
    )
    failures = ["prior_" + k for k in first["failures"]]
    if log["outcome"] != "confirmed":
        failures.append(log["outcome"])
    speed, excess, bad = actuator_check(m, tape)
    if speed > 1 or excess > 1e-5 or bad or clips["all"]:
        failures.append("actuator_limits")
    rim = times.get("demo_rim", end) * n
    for data in (f, depth):
        if np.any(data[base:, [0, 3, 4]]) or np.any(data[base:rim, 5:7]):
            failures.append("demo_unexpected_contact")
            break
    peak = float(f[:, [1, 2, 4, 5, 6]].max())
    overlap = depth.max(0)
    if peak > 2.75 or overlap[0] > 0.13 or max(overlap[1:]) > 0.16:
        failures.append("contact_limit")
    right, left = f[:, 1:3].min(1), f[:, 5:7].min(1)
    unheld = int(np.sum(np.maximum(right, left)[times["proof"] * n :] <= 0.02))
    shared = longest(np.minimum(right, left)[base:] > 0.03)
    common = (shared[1] - shared[0]) / n
    if unheld:
        failures.append("unsupported")
    if "demo_open" in times and (
        common <= 100
        or not base + shared[0] < times["demo_open"] * n < base + shared[1]
    ):
        failures.append("poor_pass")
    donor = float(right[base + 120 * n : base + 1650 * n].min())
    if donor <= 0.05:
        failures.append("weak_donor")
    demo_overlap = float(depth[base:].max())
    result = {
        "return": first,
        "steps": len(f),
        "frames": len(tape["rgb"]),
        "duration_ms": end - times["ready"],
        "extra_hold_ms": 150 if "demo_settle" in times else 0,
        "extra_fit_ms": 520 if "demo_fit" in times else 0,
        "speed_ratio": speed,
        "excess_rad": excess,
        "soft_errors": bad,
        "clips": clips["all"],
        "peak_digit_n": peak,
        "overlap_mm": overlap.tolist(),
        "demo_overlap_mm": demo_overlap,
        "within_old_0.08_mm": demo_overlap < 0.08,
        "peak_receiver_n": float(f[base:, 5:7].max()),
        "unsupported_steps": unheld,
        "shared_window_ms": [(base + t) / n for t in shared],
        "shared_ms": common,
        "donor_min_n": donor,
        "state_sha256": sha(q),
        "control_sha256": sha(tape["ctrl"]),
        "camera_sha256": sha(tape["rgb"]),
    }
    if "demo_open" in times:
        opened = times["demo_open"]
        alone = slice((opened + 330) * n, None)
        result.update(
            left_min_n=float(left[alone].min()), right_max_n=float(f[alone, 1:3].max())
        )
        if result["left_min_n"] <= 0.05 or result["right_max_n"] > 0:
            failures.append("not_left_only")
    if "demo_show" in times:
        assert (
            end - times["ready"]
            == DURATION + result["extra_hold_ms"] + result["extra_fit_ms"]
        )
        # Use the old release-relative windows. Preserve the extra physical
        # steps in the shared grip if the controller asked for a new view.
        offsets = carried(m, q[(times["demo_open"] + 290) * n :])
        error = float(np.max(np.linalg.norm(offsets, axis=1)))
        jitter = float(
            np.max(np.linalg.norm(offsets[-300 * n :] - offsets[-1], axis=1))
        )
        distance = float(
            np.linalg.norm(q[-1, NQ : NQ + 3] - q[base, NQ : NQ + 3]) * 1e3
        )
        result.update(error_mm=error, settling_mm=jitter, translation_mm=distance)
        if error >= 1.5 or jitter >= 0.2 or distance <= 80:
            failures.append("demo_off_target")
    result.update(passed=not failures, failures=failures)
    return result


def compact(report):
    """Keep the verified prefix digest, sensor checks and pass criteria for each mode."""
    from skill_exchange import continuation

    log = report["policy"]
    t = report["times_ms"]
    score = report["score"].copy()
    first = score.pop("return")
    return {
        "mode": continuation(log),
        "outcome": log["outcome"],
        "sample": report["sample"],
        "prefix": {
            key: first[key]
            for key in ("state_sha256", "camera_sha256", "control_sha256")
        },
        "times_ms": {k: v for k, v in t.items() if v >= t["ready"]},
        "reference_sha256": report["reference_sha256"],
        "released": "demo_open" in t,
        "offset_mm": log.get("demo_align_mm"),
        "residual_mm": log.get("demo_fit_mm"),
        "gaps_mm": {
            stage: [f["gap_mm"] for f in log["demo"] if f["stage"] == stage]
            for stage in t
            if stage.startswith("demo_")
        },
        "score": score,
    }
