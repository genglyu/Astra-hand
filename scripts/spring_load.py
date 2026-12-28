"""Independent tests at identical applied motor torque, and a payload sensitivity check."""

import argparse
import json

import mujoco as mj
import numpy as np
from spin import SPEED
from spring_bench import OUT, groups, loads, run, scene


def torque_bench():
    # Replay equal torques rather than equal currents inferred from different poses.
    # A rigid, separately labelled measuring cylinder reacts the contact loads.
    _, data = run(fixture=True, seconds=4.0)
    start = data["qpos"][5200]
    target = data["torques"][4850:5370].mean(0)
    results = []
    traces = {"target": target, "start": start}
    for gain in (0.0, 0.35, 1.0, 1.5):
        m = scene(gain, fixture=True)
        m.actuator_biastype[:] = int(mj.mjtBias.mjBIAS_NONE)
        m.actuator_biasprm[:] = 0.0
        m.actuator_gainprm[:, 0] = 1.0
        m.actuator_ctrlrange[:] = m.actuator_forcerange.copy()
        d = mj.MjData(m)
        d.qpos[:] = start
        d.ctrl[:] = target
        labels = groups(m)
        obj = m.geom("cylinder").id
        speed = depth = err = distance = 0.0
        force = []
        for t in range(5000):
            mj.mj_step(m, d)
            speed = max(speed, float((abs(d.qvel) / SPEED).max()))
            depth = max(depth, float(-1000 * d.contact.dist.min(initial=0.0)))
            distance = max(distance, float(abs(d.qpos - start).max()))
            err = max(err, float(abs(d.qfrc_actuator - target).max()))
            if t % 5 == 0:
                force.append(loads(m, d, obj, labels)[:6])
        force = np.stack(force)
        traces[f"normal_{gain:g}"] = force
        summary = force[-200:].sum(1)
        assert err < 1.0e-10 and speed <= 1.0 and depth < 1.3
        results.append(
            {
                "gain": gain,
                "duration_s": 5,
                "averaging_s": 1,
                "torque_squared_Nm2": float(target @ target),
                "mean_total_normal_N": float(summary.mean()),
                "by_group_N": force[-200:].mean(0).tolist(),
                "range_N": [float(summary.min()), float(summary.max())],
                "max_abs_error_Nm": err,
                "max_abs_drift_rad": distance,
                "peak_speed_ratio": speed,
                "peak_penetration_mm": depth,
            }
        )
    np.savez_compressed(OUT / "equal_torque.npz", **traces)
    (OUT / "equal_torque.json").write_text(json.dumps(results, indent=2) + "\n")
    print(
        "equal torque",
        [(r["gain"], r["mean_total_normal_N"]) for r in results],
        flush=True,
    )


def sensitivity():
    settings = {
        "original": {},
        "assisted": {"gain": 1.0, "fraction": 1.0},
        "both_low": {"gain": 1.0, "fraction": 1.0, "relaxed_hold": True},
        "weak": {"gain": 0.35, "fraction": 1.0},
        "weak_passive": {"gain": 0.35, "fraction": 1.0, "cut": True},
        "passive": {"gain": 1.0, "fraction": 1.0, "cut": True},
        "strong_passive": {"gain": 1.5, "fraction": 1.0, "cut": True},
        "no_spring_passive": {"cut": True},
    }
    rows = []
    for mass in [0.10, 0.18, 0.30, 0.42]:
        for mu in [0.42, 0.68, 0.86]:
            for label, kw in settings.items():
                s, _ = run(mass=mass, mu=mu, seconds=12.0, **kw)
                rows.append({"case": label, **s})
            print(
                mass,
                mu,
                [(r["case"], r["held"]) for r in rows[-len(settings) :]],
                flush=True,
            )
    (OUT / "loads.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--torque-only", action="store_true")
    args = ap.parse_args()
    torque_bench()
    if not args.torque_only:
        sensitivity()
