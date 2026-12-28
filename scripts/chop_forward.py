"""Use the shafts as a reach extension. Audit their actual direction in robot coordinates."""

import argparse

import mujoco as mj
import numpy as np
from chop_model import OUT
from chop_pickup import audit
from chop_pickup_grip import yaw
from chop_plan import retarget
from chop_wrist import Raised, run
from hand import axis
from t800_model import PALM

NAME = "forward"


class Forward(Raised):
    turn_ms = 2960
    photo_before_turn = True

    def __init__(self, *, azimuth=36.0, departure=-20.0, **kw):
        super().__init__(**kw)
        # One physically stationary table throughout the whole trial.
        # Place the block farther forward on the matte inset of the worktop.
        self.Z = yaw(180.0 + azimuth)
        self.food[:2] = [0.608, -0.470]
        self.goal[:2] = [0.645, -0.386]
        self.focus = self.ik.p.point(self.food)
        self.angles = np.deg2rad([departure, -46.0])
        self.start, self.end = [
            float(
                np.degrees(
                    np.arcsin(-np.cos(a) * self.F[0, 1] + np.sin(a) * self.F[2, 1])
                )
            )
            for a in self.angles
        ]

    def slope(self, target):
        return self.angles[0 if target == self.start else 1]

    def aim(self, plan, read):
        delta = (read["center"] - self.food)[:2]
        return retarget(
            self.m,
            plan,
            delta + self.Z[:2, :2] @ [-0.001, 0.0],
            drop=self.Z[:2, :2] @ [-0.0068, -0.0056],
            elevation=0.0055,
            yaw=read["yaw_deg"],
            pickup=self.food,
            block_shift=delta,
            travel=self.goal - self.food,
            release_yaw=10.0,
        )


def geometry(m, q):
    d = mj.MjData(m)
    d.qpos[:58] = q[:58]
    mj.mj_kinematics(m, d)
    palm = d.body(PALM).xpos
    elbow = d.body("LINK_ELBOW_PITCH_R").xpos
    base = d.body("LINK_BASE").xpos
    rods = q[58:72].reshape(2, 7)
    direction = axis(rods[:, 3:])
    end = rods[:, :3] + direction * 0.098
    start = rods[:, :3] - direction * 0.098
    forward = (end - start)[:, :2]
    distance = lambda x: np.linalg.norm((x - base)[..., :2], axis=-1)
    return {
        "shaft_depression_deg": np.degrees(np.arcsin(-direction[:, 2])).tolist(),
        "shaft_forward_mm": (forward[:, 0] * 1000).tolist(),
        "tip_beyond_palm_x_mm": (1000 * (end[:, 0] - palm[0])).tolist(),
        "tip_beyond_palm_radial_mm": (1000 * (distance(end) - distance(palm))).tolist(),
        "tip_beyond_handle_radial_mm": (
            1000 * (distance(end) - distance(start))
        ).tolist(),
        "elbow_mm": (elbow * 1000).tolist(),
        "palm_mm": (palm * 1000).tolist(),
        "tips_mm": (end * 1000).tolist(),
        "handles_mm": (start * 1000).tolist(),
    }


def record(*, check=False, saved=False):
    b = Forward()
    archive = OUT / (NAME + ".npz") if check or saved else None
    result, data = run(b, archive)
    at = round(result["exposure_ms"])
    q = data["qpos"]
    result["reach"] = {
        str(t): geometry(b.m, q[2 * (at + t)]) for t in (0, 800, 1300, 1820, 2740, 3450)
    }
    samples = [geometry(b.m, x) for x in q[(at + 800) * 2 : (at + 3450) * 2 + 1 : 10]]
    result["reach_check"] = {
        "min_palm_extension_mm": min(min(s["tip_beyond_palm_x_mm"]) for s in samples),
        "min_radial_extension_mm": min(
            min(s["tip_beyond_palm_radial_mm"]) for s in samples
        ),
        "min_forward_mm": min(min(s["shaft_forward_mm"]) for s in samples),
        "max_inclination_error_deg": max(
            max(abs(np.array(s["shaft_depression_deg"]) - 45.0)) for s in samples
        ),
    }
    r = result["reach_check"]
    print("Reach", r, flush=True)
    result["passed"] &= bool(
        r["min_palm_extension_mm"] > 95.0
        and r["min_radial_extension_mm"] > 40.0
        and r["min_forward_mm"] > 60.0
        and r["max_inclination_error_deg"] < 8.0
    )
    return audit(b, NAME, result, data, check)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--saved", action="store_true")
    record(**vars(p.parse_args()))
