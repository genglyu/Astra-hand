"""Optically gated face-to-rim transfer after a continuous dual-Wave pickup."""

import numpy as np
from dual_pass import aperture
from dual_trial import MIRROR
from dual_vision import observe
from pass_plan import MEETING
from scipy.ndimage import label
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from skill_drive import Eyes
from skill_plan import gap, pinch
from skill_policy import Policy, Stop, require
from skill_receive import Receiver, kinematic, reach, receive_path, right_reply, single
from skill_world import Sample, build, world
from wrist_coin import DIRECTIONS, PINCH_NORMAL, brass
from wrist_profile import CHAMFER, DIAMETER, DISK, LOW, SIZE, THICKNESS, UV, F, R
from wrist_sensor import LEFT_CAM, Reader

WRIST_STAGES = {"precheck", "align_left", "trim", "rim", "open", "back", "restore"}


def crop(rgb):
    return rgb[: SIZE[1], : SIZE[0]]


class PairEyes(Eyes):
    """Start overhead, then use the receiver's native 640x400 wrist RGB."""

    def __init__(self):
        super().__init__(dual=True)
        self.wrist = False
        self.reader = None

    def read(self, sample, q):
        if not self.wrist:
            return super().read(sample, q)
        if self.reader is None:
            canonical = Sample(kind="coin")
            self.reader = Reader(
                build(canonical, visual=True, dual=True), camera=LEFT_CAM
            )
        m = self.reader.m
        m.geom_pos[m.geom("surface").id] = world([185, 0, sample.height - 14])
        if self.reader.r._gl_context:
            self.reader.r._gl_context.make_current()
        # Pad camera packets to the logger's shape. Never upscale or fill
        # missing image content. The observer uses the native pixels only.
        out = np.zeros((640, 800, 3), dtype=np.uint8)
        crop(out)[:] = self.reader.read(q)
        return out

    def close(self):
        if self.reader:
            self.reader.close()
        super().close()


def arc(rgb, clearance=0.0):
    """Robustly fit visible supports of a beveled disk under thumb occlusion.

    This model applies only near the planned common grip. The receiving wrist
    determines the expected coin normal. Truncated supports are one-sided.
    """
    cc, _ = label(brass(rgb[::-1]))
    sizes = np.bincount(cc.ravel())[1:]
    if np.count_nonzero(sizes > 120) != 1:
        return None
    v, u = np.nonzero(cc == 1 + sizes.argmax())
    pts = np.c_[u + 0.5, v + 0.5] - UV
    center = DISK + PINCH_NORMAL * clearance
    scale = ((DISK - LOW) @ R[:, 2]) / ((center - LOW) @ R[:, 2])
    if not (
        2700 * scale**2 <= len(u) <= 4950 * scale**2
        and np.min(np.ptp(pts, axis=0)) > 50 * scale
        and np.all(abs(pts) < UV - 3)
    ):
        return None
    edge = pts[ConvexHull(pts).vertices]
    supports = (edge @ DIRECTIONS.T).max(0) + 0.26
    planes = np.c_[DIRECTIONS, -supports / F] @ R.T
    axial = abs(planes @ PINCH_NORMAL)
    radial = np.sqrt(np.maximum((planes**2).sum(1) - axial**2, 0))
    radius = (
        0.5 * DIAMETER * radial
        + 0.5 * THICKNESS * axial
        - CHAMFER * np.minimum(axial, radial)
    )

    def error(x):
        delta = center + x - LOW
        residual = (planes @ delta + radius) * (F / (delta @ R[:, 2]))
        return np.r_[residual, x @ PINCH_NORMAL]

    fit = least_squares(error, np.zeros(3), loss="cauchy", f_scale=0.46, max_nfev=40)
    errors = fit.fun[:-1]
    valid = np.abs(errors) <= 0.8
    if (
        not fit.success
        or valid.sum() < 34
        or np.min(errors) < -1
        or np.linalg.norm(fit.x) > (6 if clearance else 2.5)
    ):
        return None
    return {
        "center_mm": (center + fit.x).tolist(),
        "directions": int(valid.sum()),
        "pixels": len(u),
        "rms_px": float(np.sqrt(np.mean(errors[valid] ** 2))),
    }


def finger_ok(gaps):
    # At 700 and 760 ms the empty slot is <27.0 mm. Demand at least
    # 0.7 mm of obstruction at both samples and a stable closing response.
    return min(gaps) > 27.70 and max(gaps) < 28.16 and abs(gaps[1] - gaps[0]) < 0.12


class Exchange:
    def __init__(self, correct=True):
        self.correct = correct
        self.pickup = Policy("push")
        self.plan = Receiver(self.pickup.plan.robot)
        self.log = {"pickup": self.pickup.log, "correct": correct, "wrist": []}

    def examine(self, reply, stage, *, solo=False, clearance=0.0):
        centers = []
        widths = []
        for f in reply.frames:
            rgb = crop(f.rgb)
            observation = observe(rgb, "left") if solo else arc(rgb, clearance)
            reading = aperture(kinematic(), f.q, "left")
            self.log["wrist"].append(
                {
                    "stage": stage,
                    "ms": f.t,
                    "used_ms": reply.tick,
                    "reading": observation,
                    "gap_mm": reading,
                }
            )
            widths.append(reading)
            if observation and (not solo or observation["phase"] == "pinch"):
                centers.append(np.array(observation["center_mm"]))
        require(
            len(centers) == 2 and np.linalg.norm(centers[0] - centers[1]) < 0.55,
            stage + "_rgb",
        )
        if stage in ("precheck", "align_left", "trim"):
            require(min(widths) > 35, stage + "_not_open")
        else:
            require(finger_ok(widths), stage + "_gap")
        return np.mean(centers, axis=0) - (DISK + clearance * PINCH_NORMAL)

    def task(self):
        rec = self.plan
        task = self.pickup.run()
        block = next(task)
        while True:
            reply = yield rec.pickup(block)
            try:
                block = task.send(right_reply(reply))
            except StopIteration:
                break
        require(self.pickup.log["outcome"] == "confirmed", "pickup_stopped")
        require(self.pickup.log["detected"] == "coin", "need_coin")
        yield from self.align()
        reply = yield rec.move("rim", 500, 300, left=receive_path(rec.grab), look=True)
        shift = self.examine(reply, "rim")
        require(np.linalg.norm(shift) < 1.6, "rim_offset")
        reply = yield rec.move(
            "open",
            320,
            100,
            right=pinch(2.1, 2.5).cmd,
            left=rec.grab[940:1150],
            look=True,
        )
        self.examine(reply, "open")
        reply = yield rec.move("back", 760, 100, ar=rec.away, look=True)
        self.examine(reply, "back", solo=True)
        yield rec.move("clear", 740, 100, ar=rec.clear)
        reply = yield rec.move("restore", 1260, 560, al=MEETING[:7], look=True)
        self.examine(reply, "restore", solo=True)

    def align(self):
        rec = self.plan
        reply = yield rec.move("transfer", 2100, 280, ar=rec.joint[7:])
        self.log["right_gap_mm"] = gap(single(reply.q))
        require(1.55 < self.log["right_gap_mm"] < 2.4, "face_gap")
        reply = yield rec.move("align_left", 1040, 200, al=rec.joint[:7], look=True)
        shift = self.examine(reply, "align_left")
        self.log["shift_mm"] = shift.tolist()
        require(np.linalg.norm(shift) < 2, "outside_receiver")
        if self.correct:
            delta = 0.85 * rec.left @ MIRROR @ shift
            aim = reach("left", rec.a + delta, rec.left, rec.joint[:7])
        else:
            aim = rec.joint[:7]
        # Identical observation times and gates in the paired no-correction run.
        reply = yield rec.move("trim", 360, 160, al=aim, look=True)
        shift = self.examine(reply, "trim")
        self.log["residual_mm"] = shift.tolist()
        require(np.linalg.norm(shift) < 2, "trim_missed")

    def run(self):
        try:
            yield from self.task()
        except Stop as exc:
            self.log["outcome"] = str(exc)
        else:
            self.log["outcome"] = "confirmed"


class Approach(Exchange):
    """Read the receiving camera from a standoff before entering the pinch."""

    clearance = 40.0

    def __init__(self, correct=True):
        super().__init__(correct)
        self.log["standoff_mm"] = self.clearance

    def align(self):
        rec = self.plan
        basis = rec.left @ MIRROR
        hover = rec.a - self.clearance * (basis @ PINCH_NORMAL)
        wait = reach("left", hover, rec.left, rec.joint[:7])
        reply = yield rec.move("transfer", 2100, 280, ar=rec.joint[7:], al=wait)
        self.log["right_gap_mm"] = gap(single(reply.q))
        require(1.55 < self.log["right_gap_mm"] < 2.4, "face_gap")
        reply = yield rec.move("precheck", 100, 40, look=True)
        shift = self.examine(reply, "precheck", clearance=self.clearance)
        self.log["early_mm"] = shift.tolist()
        require(np.linalg.norm(shift) < 4.5, "missed_corridor")
        center = rec.a + basis @ shift
        approach = reach("left", center, rec.left, rec.joint[:7])
        reply = yield rec.move("align_left", 680, 160, al=approach, look=True)
        shift = self.examine(reply, "align_left")
        self.log["shift_mm"] = shift.tolist()
        require(np.linalg.norm(shift) < 2, "outside_receiver")
        aim = (
            reach("left", center + 0.85 * basis @ shift, rec.left, rec.joint[:7])
            if self.correct
            else approach
        )
        reply = yield rec.move("trim", 360, 160, al=aim, look=True)
        shift = self.examine(reply, "trim")
        self.log["residual_mm"] = shift.tolist()
        require(np.linalg.norm(shift) < 2, "trim_missed")
