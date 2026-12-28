"""Turn the thumb side upwards, rotate further on approach, and check the lift."""

import argparse

import mujoco as mj
import numpy as np
from chop_chain import connect
from chop_confirm import CHECK_MS, Confirm
from chop_design import axisup, derive
from chop_mat import rollout
from chop_mat_model import PaddedBench
from chop_model import OUT
from chop_pickup import audit
from chop_pickup_grip import yaw
from chop_pickup_plan import OFFSET, path
from chop_plan import retarget
from chop_scan import (
    GEOMETRY,
    PAIR,
    REACH_MS,
    park,
    scan,
    sequence,
    sticks,
    sweep_times,
)
from scipy.optimize import brentq
from t800_model import PALM
from t800_plan import smooth

NAME = "raised"
TURN_MS = 2580


def radial(m, q):
    """Elevation of palm +Y (ulnar towards radial) in the world frame."""
    d = mj.MjData(m)
    d.qpos[:58] = q[:58]
    mj.mj_kinematics(m, d)
    return float(np.degrees(np.arcsin(np.clip(d.body(PALM).xmat[7], -1.0, 1.0))))


class Raised(PaddedBench):
    turn_ms = TURN_MS

    def __init__(self, *, start=45.0, end=60.0, azimuth=-38.0, **opts):
        super().__init__(**(GEOMETRY | opts))
        self.start, self.end = start, end
        self.Z = yaw(azimuth) @ self.Z

    def slope(self, target):
        self.s.measure(self.x)
        return brentq(
            lambda a: np.degrees(np.arcsin(axisup(self.s, a)[1])) - target, -0.9, 1.2
        )

    def turn(self, app):
        a0, a1 = self.slope(self.start), self.slope(self.end)
        c0, c1 = [
            derive(self.s, self.x, tilt=a, alignment=self.ctrl["Z"]) for a in (a0, a1)
        ]
        ticks = np.arange(0, 4421, 20)
        x = smooth((ticks - 1820.0) / 1100.0)
        down = smooth((ticks - 180.0) / 650.0)
        drop = smooth((ticks - 2730.0) / 720.0)
        clear = smooth((ticks - 3760.0) / 620.0)
        z = (
            78.0 * smooth((ticks - 1300.0) / 690.0)
            - 78.84 * drop
            + 59.0 * clear
            + 62.0 * (1.0 - down)
        )
        # Rotate around the first virtual tip. Keep the line between the
        # pair horizontal so both tips arrive at the same working height.
        slope = a0 + (a1 - a0) * smooth((ticks - 15.0) / 780.0)
        up = -np.cos(slope)[:, None] * self.F[0] + np.sin(slope)[:, None] * self.F[2]
        local = np.stack(
            [np.cross(self.F[1], up), np.broadcast_to(self.F[1], up.shape), up], axis=1
        )
        tip = self.x[22:25] + 98.0 * self.F[0]
        delta = (
            -local @ tip
            - [0.0, 17.0, 4.5]
            + (down - x)[:, None] * [0.7, 5.3, 3.4]
            + x[:, None] * [2.8, 9.88, 3.4]
        )
        delta[:, 2] += z
        pos = (
            self.food + x[:, None] * (self.goal - self.food) + delta @ self.Z.T * 0.001
        )
        rot = self.Z @ local
        self.workR = rot[0]
        self.carry = path(self.ik, ticks, pos, rot, self.focus)
        bridge = connect(app[0], self.carry, self.turn_ms)
        fade = smooth((np.arange(0, self.turn_ms, 2) - 80.0) / (self.turn_ms - 200.0))[
            :, None
        ]
        hand = app[1][-1] * (1.0 - fade) + c0["u"] * fade
        self.ctrl = c1
        cmd = super().close(ring_gain=0.33)
        w = 1.0 - smooth((np.arange(0, 4420, 2) - 15.0) / 780.0)
        cmd += w[:, None].repeat(4, axis=0) * (c0["u"] - c1["u"])
        self.fingers = cmd.clip(c1["lo"], c1["hi"])
        return bridge, hand.clip(c0["lo"], c0["hi"]).repeat(4, 0)

    def transfer(self, turn):
        return self.carry

    def close(self):
        return self.fingers

    def aim(self, plan, read):
        delta = (read["center"] - self.food)[:2]
        # Biases selected once from the development trial. Final yaw offsets
        # the measured tendency of the block to twist between the tips.
        return retarget(
            self.m,
            plan,
            delta + self.Z[:2, :2] @ [-0.001, 0.0],
            drop=self.Z[:2, :2] @ [-0.004, 0.0],
            yaw=read["yaw_deg"],
            pickup=self.food,
            block_shift=delta,
            travel=self.goal - self.food,
            release_yaw=10.0,
        )


def run(b, archive=None):
    home = park(b)
    state = b.initial(home[0], home[1], OFFSET, sticks(PAIR))
    reading, images = scan(b, state, archive)
    print("Initial RGB", reading, flush=True)
    plan = sequence(b, home, reading["center_mm"], reading["spacing_mm"])
    verify = Confirm(b, archive)
    result, data = rollout(
        b,
        plan,
        archive,
        guided=True,
        initial=state,
        verify=verify,
        photo_before_turn=getattr(b, "photo_before_turn", False),
    )
    result["scan"] = dict(
        reading,
        time_ms=0,
        input_mm_deg=list(PAIR),
        lateral_ramp_end_ms=list(
            sweep_times(reading["center_mm"][1], reading["spacing_mm"])
        ),
    )
    result["passed"] &= bool(not data["in_contact"][: REACH_MS * 2, :2].any())
    data.update(images)
    data.update(verify.images)
    q = data["qpos"]
    start = round(result["exposure_ms"])
    idx = 2 * (start + CHECK_MS)
    check = verify.record
    result["confirmation"] = dict(
        check,
        time_ms=start + CHECK_MS,
        error_mm=float(np.linalg.norm(q[idx, 72:75] * 1000 - check["center_mm"])),
        actual_rise_mm=float((q[idx, 74] - q[2 * start, 74]) * 1e3),
    )
    result["radial_elevation_deg"] = {
        str(t): radial(b.m, q[2 * (t + start)])
        for t in (0, 400, 800, 1250, CHECK_MS, 2740, 3450)
    }
    print("Palm +Y", result["radial_elevation_deg"], flush=True)
    print("Stereo", result["confirmation"], flush=True)
    result["passed"] &= bool(
        check["accepted"]
        and abs(result["radial_elevation_deg"]["0"] - b.start) < 2.0
        and abs(result["radial_elevation_deg"]["1250"] - b.end) < 2.0
    )
    return result, data


def record(*, check=False, saved=False):
    b = Raised()
    archive = OUT / (NAME + ".npz") if check or saved else None
    trial, data = run(b, archive)
    return audit(b, NAME, trial, data, check)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--saved", action="store_true")
    record(**vars(p.parse_args()))
