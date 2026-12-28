"""Save reproducible T800 Pro motor and state traces for the default simulations."""

import argparse
import hashlib
import json

import mujoco as mj
import numpy as np
from mujoco.rollout import Rollout
from t800_model import OUT, ROBOT, build
from t800_trial import AR, HAND, clip, trial

SCALES = {
    "poker": 1.0,
    "pen": 1.0,
    "toss": 1.0,
    "walk": 1.4,
    "apple": 1.25,
    "ball": 1.25,
    "pen100": 1.0,
}


def prove(m, q, u):
    d = mj.MjData(m)
    assert m.neq == 0 and m.nsensor == 0 and m.nu == 58
    # Exact reset-free verification, including all seven free-joint coordinates.
    with Rollout() as lab:
        s, _ = lab.rollout(m, d, np.r_[0.0, q[0], np.zeros(m.nv)], u)
    np.testing.assert_array_equal(s[0, :, 1 : m.nq + 1], q[1:])


def exercise(name, save=True):
    cfg = SCALES[name]
    task = "pen" if name == "pen100" else name
    n = 100 if name == "pen100" else 10
    r, d = trial(task, cfg, n)
    r["plan_scale"] = cfg
    r["controller"] = (
        "precomputed finger commands with robot joint servo and gravity compensation"
    )
    r["urdf_sha256"] = hashlib.sha256(ROBOT.read_bytes()).hexdigest()
    r["control_sha256"] = hashlib.sha256(d["ctrl"].tobytes()).hexdigest()
    r["state_sha256"] = hashlib.sha256(d["qpos"].tobytes()).hexdigest()
    if not r["passed"]:
        raise ValueError(r)
    # The source URDF visual-mesh form must follow exactly the same motion
    # as the low-memory model used in the servo loop.
    prove(build(task, True, dual=False), d["qpos"], d["ctrl"])
    if save:
        OUT.mkdir(parents=True, exist_ok=True)
        if name == "pen100":
            data = {
                "qpos": d["qpos"][::10],
                "torque_nm": d["torque_nm"][::10, AR],
                "palm": d["palm"][::10],
                "dt": 0.01,
                "decision_turns": np.arange(1, n + 1),
            }
        else:
            data = {
                k: d[k]
                for k in [
                    "qpos",
                    "palm",
                    "normal_n",
                    "torque_nm",
                    "ctrl",
                    "dt",
                    "contact",
                    "penetration_m",
                    "separation_deg",
                    "audience_margin_mm",
                    "behind_mm",
                ]
                if k in d
            }
        np.savez_compressed(OUT / f"{name}.npz", **data)
        (OUT / f"{name}.json").write_text(json.dumps(r, indent=2) + "\n")
    print(
        name,
        r["duration_ms"],
        "ms, complete robot and prop trajectories agree",
        flush=True,
    )
    return r, d


def check(name, full=False):
    task = "pen" if name == "pen100" else name
    r = json.loads((OUT / f"{name}.json").read_text())
    assert r["passed"] and r["physical_limits_ok"] and r["arm_saturation"] == False
    assert r["urdf_sha256"] == hashlib.sha256(ROBOT.read_bytes()).hexdigest()
    assert r["actuators"] == 58 and r["gravity"] == [0.0, 0.0, -9.81]
    assert r["arm_speed_peak_rad_s"][-1] <= 1 and r["arm_speed_peak_rad_s"][-2] <= 1
    assert max(r["arm_torque_peak_nm"][-2:]) <= 5.0 and r["palm_displacement_mm"] > 70
    with np.load(OUT / f"{name}.npz") as data:
        if full or name == "pen100":
            fresh, d = exercise(name, False)
            for col in ["control_sha256", "state_sha256", "passed"]:
                assert fresh[col] == r[col]
            np.testing.assert_array_equal(
                d["qpos"][:: 10 if name == "pen100" else 1], data["qpos"]
            )
            np.testing.assert_array_equal(
                d["palm"][:: 10 if name == "pen100" else 1], data["palm"]
            )
        else:
            q = data["qpos"]
            u = data["ctrl"]
            assert r["state_sha256"] == hashlib.sha256(q.tobytes()).hexdigest()
            assert r["control_sha256"] == hashlib.sha256(u.tobytes()).hexdigest()
            m = build(task, True, dual=False)
            q0, hand, _ = clip(task)
            np.testing.assert_array_equal(u[:, :22], hand)
            np.testing.assert_array_equal(q[0, HAND], q0[:22])
            prove(m, q, u)
            if task == "poker":
                from poker_play import occlusion
                from t800_trial import AUDIENCE

                projected, depth = occlusion(
                    np.c_[q[:, HAND], q[:, 58:]], AUDIENCE, np.array([88.9, 63.5, 0.32])
                )
                assert projected[2600:].min() > 0.0 and depth[2600:].min() > 0.0
                np.testing.assert_array_equal(projected, data["audience_margin_mm"])
            print(name, "trajectory reproduced from raw motor commands", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tasks", nargs="*")
    p.add_argument("--check", action="store_true")
    p.add_argument("--full", action="store_true")
    args = p.parse_args()
    for name in args.tasks or SCALES:
        if name not in SCALES:
            p.error(f"Unknown simulation {name}")
        if args.check:
            check(name, args.full)
        else:
            exercise(name)
