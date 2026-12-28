"""Simulate one four-transfer trial, verify command replay, and optionally orbit the result."""

import argparse
import json
from itertools import pairwise
from pathlib import Path

import numpy as np
from chop_camera import SIZE, Camera
from chop_chain import STEPS
from chop_cues import ACTIONS, WINDOW, decisions, pulses
from chop_design import TAIL_GRIP
from chop_model import OUT
from chop_record import OFFSET
from chop_repeat import run
from chop_trial import TAIL, Station, reference
from chop_yaw import crop_bounds
from t800_record import prove


class SavedExposures:
    """Re-fit saved RGB crops and re-check extrinsics against robot kinematics."""

    def __init__(self, scene, trials, i):
        import mujoco as mj

        self.scene = scene
        self.robot = mj.MjData(scene.m)
        self.index = 0
        self.row = trials[i]
        self.observations = self.row["reference"]["observations"]
        offset = sum(len(t["reference"]["observations"]) for t in trials[:i])
        with np.load(OUT / "cues_images.npz") as z:
            self.frames = z["rgb"][offset : offset + len(self.observations)].copy()

    def image(self, q):
        import mujoco as mj

        s = self.scene
        j = self.index
        self.index += 1
        prior = s.goal if j % 2 else s.prior
        self.robot.qpos[:58] = q[:58]
        mj.mj_kinematics(s.m, self.robot)
        eye = self.robot.body("LINK_O2S_LEFT_RGB")
        R = eye.xmat.reshape(3, 3).copy()
        org = eye.xpos.copy()
        np.testing.assert_array_equal(R, self.observations[j]["R"])
        np.testing.assert_array_equal(org, self.observations[j]["org"])
        rgb = np.zeros((*SIZE[::-1], 3), np.uint8)
        rgb[crop_bounds(prior, R, org)] = self.frames[j]
        return rgb, R, org

    def verify(self, result, action):
        source = self.row["reference"]
        assert result["observations"] == source["observations"]
        assert len(result["legs"]) == len(source["legs"])
        for j, leg in enumerate(result["legs"]):
            target = source["legs"][j] if j < 3 else self.row["actions"][action]
            assert all(target[k] == v for k, v in leg.items())
        print("Recorded exposure, decision and trajectory checks passed.")

    def close(self):
        pass


def simulate(case, policy, recorded=None, view=None, speed=1.0, save=None):
    scene = Station(visual=True, **TAIL)
    plans = scene.plan, reference(TAIL_GRIP, reverse=True)
    cam = (
        Camera(scene.m)
        if recorded is None
        else SavedExposures(scene, recorded, case["index"])
    )
    choice = None

    def decide(ctrl, hand, q, yaw_deg):
        nonlocal choice
        angles = q[WINDOW * STEPS, 14]
        choice = decisions(angles, yaw_deg)[policy]
        print(
            f"Fourth pick: {policy} -> {choice}, yaw {yaw_deg:+.2f} degrees, "
            f"ring mean after 1 mrad quantization {np.rint(angles * 1000).mean():.3f} mrad",
            flush=True,
        )
        return pulses(ctrl, hand, choice)

    print(
        f"Offset {case['offset']} mm, yaw {case['yaw_deg']:+.2f} degrees, "
        f"friction {case['mu']:.4f}. Running coupled dynamics.",
        flush=True,
    )
    trace = []
    try:
        report, images = run(
            case,
            "placed",
            True,
            trial=(scene, plans, cam),
            trace=trace,
            controller=decide,
        )
    finally:
        cam.close()
    if recorded is not None:
        cam.verify(report, choice)
    for j, r in enumerate(report["legs"], 1):
        print(
            f"Trip {j} | {'pass' if r['pass_with_pose'] else 'fail'} | "
            f"clearance {r['clearance_mm']:.2f} mm | "
            f"error {r['goal_error_mm']:.2f} mm | "
            f"first table load {r['first_table_ms']} ms | "
            f"first grip break {r['first_loss_ms']} ms",
            flush=True,
        )
    print(
        f"Completed {report['complete']}/4, stop condition {report['stop']}.",
        flush=True,
    )
    if not trace:
        return report
    for left, right in pairwise(trace):
        np.testing.assert_array_equal(left[0][-1], right[0][0])
    q = np.concatenate([d[0][:-1] for d in trace] + [trace[-1][0][-1:]])
    u = np.concatenate([d[1] for d in trace])
    prove(scene.m, q, u)
    print(f"Verified {len(u)} integration steps from one initial state.", flush=True)
    if save is not None:
        save.parent.mkdir(parents=True, exist_ok=True)
        with save.open("xb") as fp:
            np.savez_compressed(
                fp,
                qpos=q,
                ctrl=u,
                dt=scene.m.opt.timestep,
                contact_force=np.concatenate([d[2] for d in trace]),
                center=scene.prior,
                goal=scene.goal,
                table=scene.table,
                rgb_crops=np.stack(images),
                case=json.dumps(case),
                report=json.dumps(report),
                policy=policy,
                action=choice or "not_reached",
            )
    if view is not None:
        from t800_view import show

        show(scene.m, q, scene.m.opt.timestep, "placed", view, speed, True)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--case",
        type=int,
        help="Replay a numbered cues.json trial from stored camera crops",
    )
    p.add_argument("--offset", type=float, nargs=2, metavar=("X_MM", "Y_MM"))
    p.add_argument("--yaw", type=float, help="Initial yaw offset in degrees")
    p.add_argument("--mu", type=float, help="Object sliding coefficient")
    p.add_argument("--policy", choices=(*ACTIONS, "yaw", "ring_1"), default="original")
    p.add_argument("--view", choices=("close", "body", "wide", "left", "right"))
    p.add_argument("--speed", type=float, default=1.0)
    p.add_argument(
        "--save", type=Path, help="Write a new NPZ with states, drives and observations"
    )
    a = p.parse_args()
    if not np.isfinite(a.speed) or a.speed <= 0:
        p.error("Speed must be positive.")
    if a.save is not None and (a.save.exists() or a.save.suffix != ".npz"):
        p.error("Choose a new file with an .npz extension.")
    records = None
    if a.case is not None:
        doc = json.loads((OUT / "cues.json").read_text())
        if not 0 <= a.case < doc["n"] or any(
            x is not None for x in (a.offset, a.yaw, a.mu)
        ):
            p.error(
                f"Use --case 0..{doc['n'] - 1} without geometry or friction overrides."
            )
        records = doc["results"]
        sample = doc["scenarios"][a.case]
    else:
        mu = 0.68 if a.mu is None else a.mu
        xy = a.offset or list(OFFSET)
        yaw = a.yaw or 0.0
        if not np.isfinite([*xy, mu, yaw]).all() or mu <= 0:
            p.error("Use finite offsets, yaw and a positive friction coefficient.")
        if max(map(abs, xy)) > 12 or abs(yaw) > 8 or not 0.35 <= mu <= 0.8:
            print("Outside the tested range. The camera may reject the observation.")
        sample = {"index": 0, "offset": xy, "yaw_deg": yaw, "mu": mu}
    simulate(
        sample, a.policy, recorded=records, view=a.view, speed=a.speed, save=a.save
    )
