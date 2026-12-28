"""Complete the original outgoing right-hand rim pose through two real transfers."""

from dataclasses import replace
from functools import lru_cache

import numpy as np
from dual_pass import aperture, consistent
from dual_trial import MIRROR
from dual_vision import observe
from pass_plan import MEETING, controls, frames, receive, retract
from pass_stereo import fit
from skill_handoff import Approach, Exchange, PairEyes, crop, finger_ok
from skill_policy import require
from skill_receive import RIGHT_CENTER, kinematic, reach, receive_path
from wrist_profile import CHAMFER, DIAMETER, DISK, disk
from wrist_review import pair
from wrist_sensor import CAM, LEFT_CAM


class BothEyes(PairEyes):
    """Pack two synchronized 640x400 native views without resampling or compression."""

    both = False

    def read(self, sample, q):
        rgb = super().read(sample, q)
        if not self.both:
            return rgb
        assert self.wrist
        self.reader.camera = CAM
        try:
            right = self.reader.read(q)
        finally:
            self.reader.camera = LEFT_CAM
        return np.concatenate([crop(rgb), right], axis=0).transpose(1, 0, 2).copy()


def unpack(frame):
    left, right = np.split(frame.rgb.transpose(1, 0, 2), 2, axis=0)
    return {"left": left, "right": right}


def planar(frame):
    """Pack each native channel contiguously for the repeated color tests."""
    return {
        key: np.ascontiguousarray(value.transpose(2, 0, 1)).transpose(1, 2, 0)
        for key, value in unpack(frame).items()
    }


@lru_cache
def start_pose():
    """Recreate the references used by pass_plan.plan, without its object initializer."""
    m = kinematic()
    left, right = frames(m)
    axis = right @ disk()[:, 2]
    approach = retract(m, "right", right, -axis, 90)
    parked = retract(m, "left", left, axis, 90)
    hold = controls(right[2], grip=0.38)[0]
    open_left = controls(left[2] @ MIRROR)[1]
    grab = receive(m, np.arange(0, 2300, 2), right[2], balanced=True)[0]
    return approach, parked, hold, open_left, grab


def receiver_angle(axes, readings):
    """Tilt just the right pinch diameter, about the measured center.

    Keep the reference when the mismatch fits within the rim bevel. Cap
    tip displacement at the same 1.5 mm used to admit the optical fit.
    This function receives only a robot frame and accepted optical estimates.
    """
    diameter, transverse, normal = (axes @ disk()).T
    tilt = []
    for row in readings:
        axis = np.asarray(row["fit"]["normal_world"])
        if axis @ normal < 0:
            axis = -axis
        tilt.append(np.arctan2(axis @ diameter, axis @ normal))
    require(len(tilt) == 2 and abs(tilt[1] - tilt[0]) < np.deg2rad(2), "ret_tilt_drift")
    estimate = np.mean(tilt)
    radius = DIAMETER / 2
    cross = radius * np.sin(estimate)
    bound = np.arcsin(1.5 / radius)
    angle = 0.0 if abs(cross) <= CHAMFER else np.clip(estimate, -bound, bound)
    return transverse * angle, {
        "observed_deg": np.rad2deg(tilt).tolist(),
        "rim_error_mm": float(cross),
        "applied_deg": float(np.rad2deg(angle)),
    }


def tilted_reach(axes, xyz, delta, readings):
    from dual_trial import velocity_limits
    from scipy.spatial.transform import Rotation
    from t800_dual import AR

    rotvec, stats = receiver_angle(axes, readings)
    rotated = Rotation.from_rotvec(rotvec).as_matrix() @ axes
    if stats["applied_deg"] == 0:
        goal = xyz + axes @ (RIGHT_CENTER - DISK + delta)
    else:
        # The incoming pinch rotates about the estimated disk, not the palm.
        goal = xyz + axes @ delta + rotated @ (RIGHT_CENTER - DISK)
    start = MEETING[7:]
    aim = reach("right", goal, rotated, start)
    # Peak derivative of the quintic ramp is 15/8. The entry is 380 ms,
    # and return to the original posture takes 420 ms.
    speed = 1.875 * abs(aim - start) / 0.380
    ratio = float(np.max(speed / velocity_limits(kinematic())[AR]))
    stats["estimated_speed_ratio"] = ratio
    require(ratio < 0.95, "ret_tilt_speed")
    return aim, stats


class Return(Exchange):
    def expose(self, frame, stage, *, pixels=planar):
        read = observe
        if self.log.get("refine") and stage != "ready":
            # Reuse the old constrained RGB fit only after the ordinary
            # detector rejects a possible grasp. Keep the old donor gate.
            from pass_refine import refit

            read = refit
        images = pixels(frame)
        solo = stage in ("ret_away", "ret_back", "ready")
        sides = ("right",) if solo else ("right", "left")
        m = kinematic()
        obs = {side: read(images[side], side) for side in sides}
        row = {
            "stage": stage,
            "ms": frame.t,
            "reading": obs,
            "gap_mm": aperture(m, frame.q, "right"),
        }
        if not solo:
            row["comparison"] = consistent(m, frame.q, obs)
            row["fit"] = fit(m, frame.q, images, obs)
        return row

    def measurements(self, reply, stage):
        # The independent replay constructs packets without precomputed data.
        # It must regenerate each observation, including after fault injection.
        rows = reply.measurements or tuple(self.expose(f, stage) for f in reply.frames)
        assert len(rows) == 2 and all(
            row["stage"] == stage and row["ms"] == f.t and f.t <= reply.tick - 40
            for f, row in zip(reply.frames, rows, strict=True)
        )
        return [row | {"used_ms": reply.tick} for row in rows]

    def observe(self, reply, stage, *, solo=False):
        inputs = [unpack(f) for f in reply.frames]
        sides = ("right",) if solo else ("right", "left")
        evidence = self.measurements(reply, stage)
        if self.log.get("fusion") and not solo:
            from skill_fusion import retry

            retry(kinematic(), reply.frames, inputs, evidence)
        self.log["return"].extend(evidence)
        for side in sides:
            a, b = (e["reading"][side] for e in evidence)
            require(
                not np.array_equal(inputs[0][side], inputs[1][side])
                and pair(a, b, "pinch"),
                stage + "_rgb",
            )
        widths = [e["gap_mm"] for e in evidence]
        if stage in ("ret_align", "ret_aim"):
            require(min(widths) > 35, stage + "_not_open")
        else:
            require(finger_ok(widths), stage + "_gap")
        if solo:
            return None
        require(
            all(e["comparison"]["accepted"] and e["fit"]["accepted"] for e in evidence),
            stage + "_stereo",
        )
        a, b = [np.array(e["fit"]["slot_error_mm"]["right"]) for e in evidence]
        require(np.linalg.norm(a - b) < 0.45, stage + "_drift")
        return 0.5 * (a + b)

    def task(self):
        from skill_exchange import target

        self.log["return"] = []
        yield from super().task()
        rec = self.plan
        approach, parked, hold, open_left, grab = start_pose()
        donor = None
        if self.log.get("balance"):
            # Grip transfer is complete. Remove the closing bias from the
            # receiver during the existing approach, before the next release.
            left_axes, _ = frames(kinematic())
            donor = controls(left_axes[2] @ MIRROR, grip=0.38)[0]
        yield rec.move("ret_wait", 940, 160, ar=approach, right=grab[0], left=donor)
        r = yield rec.move("ret_align", 880, 140, ar=MEETING[7:], look=True)
        delta = self.observe(r, "ret_align")
        self.log["return_shift_mm"] = delta.tolist()
        _, right = frames(kinematic())
        xyz, _ = target()
        # reach() indexes the face-grip reference. Convert the desired shift
        # back to that reference before solving IK for the right rim grip.
        if self.log.get("orient"):
            aim, stats = tilted_reach(right, xyz, delta, self.log["return"][-2:])
            self.log["tilt"] = stats
        else:
            goal = xyz + right @ (RIGHT_CENTER - DISK + delta)
            aim = reach("right", goal, right, MEETING[7:])
        r = yield rec.move("ret_aim", 380, 140, ar=aim, look=True)
        residual = self.observe(r, "ret_aim")
        self.log["return_residual_mm"] = residual.tolist()
        require(np.linalg.norm(residual) < 0.65, "return_misaligned")
        r = yield rec.move("ret_rim", 500, 300, right=receive_path(grab), look=True)
        residual = self.observe(r, "ret_rim")
        require(np.linalg.norm(residual) < 1.0, "return_off_center")
        r = yield rec.move(
            "ret_open", 320, 100, left=open_left, right=grab[940:1150], look=True
        )
        self.observe(r, "ret_open")
        r = yield rec.move("ret_away", 880, 180, al=parked, head=[0.16, 0.0], look=True)
        self.observe(r, "ret_away", solo=True)
        r = yield rec.move("ret_back", 420, 400, ar=MEETING[7:], right=hold, look=True)
        self.observe(r, "ret_back", solo=True)
        # First 200 ms of the old donor's hold. Reuse its actual 80/150 ms
        # sample times and require two distinct right images before proceeding.
        ready = rec.move("ready", 160, 40)
        r = yield replace(ready, photos=(120, 50))
        self.observe(r, "ready", solo=True)


class EarlyReturn(Return, Approach):
    """The same return using the standoff view on the first approach."""


def empty_right(step_us=125):
    """Check the receiving right hand with no disk, no desk and the left parked."""
    from copy import copy

    import mujoco as mj
    from dual_trial import simulate
    from skill_plan import HEAD as LOOK
    from skill_receive import Receiver
    from t800_dual import AL, AR, HEAD, LH, RH

    m = copy(kinematic())
    m.opt.timestep = step_us * 1e-6
    m.opt.iterations = 50
    m.opt.impratio = 14
    m.opt.integrator = mj.mjtIntegrator.mjINT_IMPLICIT
    n = round(0.001 / m.opt.timestep)
    rec = Receiver(np.zeros(58))
    rec.last[:] = 0
    approach, parked, _, open_left, grab = start_pose()
    left, right = frames(kinematic())
    rec.last[HEAD] = LOOK
    rec.last[AL], rec.last[AR] = parked, approach
    rec.last[LH], rec.last[RH] = controls(left[2] @ MIRROR)[2], controls(right[2])[2]
    rec.hands = np.r_[grab[0], open_left]
    d = mj.MjData(m)
    d.qpos[:] = rec.last
    mj.mj_forward(m, d)
    assert not d.ncon
    blocks = [
        rec.move("ret_wait", 940, 160),
        rec.move("ret_align", 880, 140, ar=MEETING[7:]),
        rec.move("ret_aim", 380, 140),
        rec.move("ret_rim", 500, 300, right=receive_path(grab)),
    ]
    arm = np.concatenate(
        [b.path[0][:, :-1] for b in blocks] + [blocks[-1].path[0][:, -1:]], axis=1
    )
    u = np.concatenate([b.path[1] for b in blocks]).repeat(2 * n, axis=0)
    result = simulate(m, d, arm, u, objects=[])
    assert not result["clip_count"] and not result["other_contacts"]
    return {
        "step_us": step_us,
        "gap_mm": {
            str(t): aperture(m, result["qpos"][(2640 + t) * n], "right")
            for t in (540, 600, 640, 700, 760, 798)
        },
    }
