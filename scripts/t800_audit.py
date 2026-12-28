"""Rebuild every T800 pen decision from saved images and joint encoders only."""

import argparse
import json

import mujoco as mj
import numpy as np
from spin import HOLD, PERIOD, SETTLE, cases, initial
from spin_camera import LAGS_MS
from t800_camera import crop_frame
from t800_loop import Segment, stats
from t800_model import CACHE, OUT, build
from t800_plan import sample_plan
from t800_record import prove
from t800_trial import evaluate, simulate


class Recorded(Segment):
    def __init__(self, m, images, mono):
        super().__init__(not mono)
        self.images = images
        self.m = m
        self.fk = mj.MjData(m)
        self.i = 0
        self.log = []
        self.focal = 600.0 / np.tan(np.deg2rad(36.0))

    def sense(self, t, buffer, stop):
        frames = {}
        stamps = t - LAGS_MS
        rows = []
        for j, stamp in enumerate(stamps):
            # Do not forward the free-joint entries even for the FK calculation.
            self.fk.qpos[:58] = buffer[stamp, :58]
            mj.mj_kinematics(self.m, self.fk)
            pair = [
                crop_frame(self.fk, side, self.focal)[:3]
                for side in (("left", "right") if self.stereo else ("left",))
            ]
            rot, org, pc = map(np.stack, zip(*pair))
            rgb = self.images[self.i, j]
            assert rgb.shape == (len(pair), 360, 480, 3)
            frames[stamp] = (rgb, rot, org, pc, self.focal)
            rows.append((rot, org, pc, self.focal))
        drive, log = self.decide(t, frames, stop)
        log.update(
            dict(zip(("rot", "org", "principal", "focal"), map(np.stack, zip(*rows))))
        )
        log.update(exposure_ms=stamps, tick_ms=t)
        self.i += 1
        self.log.append(log)
        return drive


def check(path=OUT / "loop_stereo100", full=False):
    report = json.loads(path.with_suffix(".json").read_text())
    n = report["goal"]
    with np.load(path.with_suffix(".npz")) as z:
        trace = dict(z)
    m = build("pen", False, dual=False)
    ticks = SETTLE + np.arange(1, n + 1) * PERIOD
    np.testing.assert_array_equal(ticks, trace["tick_ms"])
    np.testing.assert_array_equal(ticks[:, None] - LAGS_MS, trace["exposure_ms"])
    controller = Recorded(m, trace["rgb"], report["observation"] == "mono")
    nt = int(ticks[-1]) + HOLD
    plan = sample_plan(m, "pen", nt, report["plan_scale"])
    q0 = initial(2, cases(1, 87152, True)[0][None])[0, 1:30]
    d = simulate(m, "pen", q0, np.empty((nt, 22)), plan, controller=controller)
    r = evaluate(m, "pen", d, {"goal": n})
    logs = {
        k: np.array([entry[k] for entry in controller.log]) for k in controller.log[0]
    }
    stats(r, d, logs)
    for k, recorded in trace.items():
        if k in ("rgb", "processing_ms"):
            continue
        np.testing.assert_array_equal(d[k], recorded, err_msg=k)
    for k in r:
        if k == "camera":
            for key, value in r[k].items():
                if key != "decision_ms_p50_p95_max":
                    assert value == report[k][key], key
        else:
            assert r[k] == report[k], k
    if full:
        prove(build("pen", True, dual=False), trace["qpos"], trace["ctrl"])
    if report["observation"] == "stereo":
        assert r["passed"] and r["camera"]["wrong_side"] == 0
        assert r["camera"]["above_5mm_or_3deg"] == 0
    print(
        path.name,
        "matched RGB, FK, decisions, all drives and states,",
        r["valid_turns"],
        "turns.",
        flush=True,
    )
    return r


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("modes", nargs="*", default=["stereo"])
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--scratch", action="store_true")
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    for mode in args.modes:
        if mode not in ("stereo", "mono", "gap", "middle", "blackout"):
            parser.error("Unknown mode")
        check((CACHE if args.scratch else OUT) / f"loop_{mode}{args.n}", args.full)
