"""Store and replay actual actuations, measured frames and all free body coordinates."""

import hashlib
import json

import numpy as np
from magic_model import OUT
from t800_record import prove
from t800_trial import HAND, check_commands, limits


def physical(m, trial):
    v = trial["qvel"][:, :58]
    q = trial["qpos"][:, :58]
    u = trial["ctrl"][:, :22]
    bad = check_commands([m.joint(k).name for k in HAND], u, trial["local"])
    max_speed = float(np.max(abs(v) / limits(m)))
    excess = max(
        0.0, float(np.maximum(q - m.jnt_range[:58, 1], m.jnt_range[:58, 0] - q).max())
    )
    clipped = int(trial["clip_count"].sum())
    depth = trial["penetration_m"].max(0) * 1e3
    return {
        "actuator_checks": bool(
            not (bad or clipped) and max_speed < 1 and excess < 1e-5
        ),
        "speed_fraction": max_speed,
        "joint_limit_excess_rad": excess,
        "soft_limit_errors": int(bad),
        "torque_clips": clipped,
        "peak_overlap_mm": dict(
            zip(
                ("hand_hand", "hand_prop", "prop_prop", "other"),
                depth.tolist(),
                strict=True,
            )
        ),
        "peak_torque_nm": np.abs(trial["torque_nm"]).max(0).tolist(),
        "gravity_m_s2": m.opt.gravity.tolist(),
        "steps": len(v),
        "time_s": len(v) * m.opt.timestep,
        "step_us": 1e6 * m.opt.timestep,
        "equality_constraints": m.neq,
        "actuators": m.nu,
        "control_sha256": hashlib.sha256(trial["ctrl"].tobytes()).hexdigest(),
        "state_sha256": hashlib.sha256(trial["qpos"].tobytes()).hexdigest(),
    }


def archive(name, model, trial, summary, extra, check=False):
    q = trial["qpos"]
    u = trial["ctrl"]
    report = physical(model, trial) | summary
    if not (report["passed"] and report["actuator_checks"]):
        raise ValueError(f"{name}: {report}")
    prove(model, q, u)
    data = {
        "qpos": q,
        "ctrl": u,
        "dt": model.opt.timestep,
        "loads": trial["normal_n"],
        "overlap_m": trial["penetration_m"],
        **extra,
    }
    path = OUT / (name + ".npz")
    record = path.with_suffix(".json")
    summary = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if check:
        with np.load(path) as src:
            assert set(data) == set(src.files)
            for k, v in data.items():
                np.testing.assert_array_equal(src[k], v)
        assert summary == record.read_text()
    else:
        OUT.mkdir(exist_ok=True, parents=True)
        temp = path.with_suffix(".part.npz")
        np.savez_compressed(temp, **data)
        temp.replace(path)
        record.write_text(summary)
    print(name, len(u), "motor steps and all coordinates verified", flush=True)
    return report
