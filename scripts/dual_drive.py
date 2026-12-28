"""Recompute the 44 finger servos and torques in the recorded two-way transfer.

This is an offline instrument. Begin at rest and send only 73 actuator
commands. Compare the plant after every step, including the free coin.
"""

import argparse
import csv
import io
import json

import mujoco as mj
import numpy as np
from dual_trial import model
from magic_model import OUT
from roundtrip import NAME
from t800_dual import LH, NATIVE, RH

PATH = OUT / "dual_drive"
STAMPS = (
    1160,
    1240,
    1640,
    1748,
    1840,
    1890,
    1958,
    2260,
    4190,
    6160,
    6800,
    6840,
    6890,
    7260,
    8820,
)


def sample(ms, i, u, q, vel, tau, loads):
    result = {"ms": ms}
    for k, (hand, indices) in enumerate((("right", RH), ("left", LH))):
        motor = 7 + 22 * k
        result.update(
            {
                hand + "_index_PIP_target_deg": float(np.degrees(u[i, motor])),
                hand + "_index_PIP_angle_deg": float(np.degrees(q[i, indices[7]])),
                hand + "_index_PIP_velocity_rad_s": float(vel[i, motor]),
                hand + "_index_PIP_torque_Nm": float(tau[i, motor]),
                hand + "_thumb_N": float(loads[i, k, 1]),
                hand + "_index_N": float(loads[i, k, 2]),
            }
        )
    return result


def check_drives():
    m = model()
    d = mj.MjData(m)
    with np.load(OUT / (NAME + ".npz")) as src:
        q, u, loads = src["qpos"], src["ctrl"], src["loads"]
        dt = float(src["dt"])
    hand = np.r_[RH, LH]
    n = round(0.001 / dt)
    assert n == 8 and dt == m.opt.timestep
    assert m.nu == 73 and m.nsensor == m.neq == m.na == 0
    assert np.array_equal(m.actuator_trnid[:, 0], np.r_[hand, NATIVE])
    np.testing.assert_array_equal(m.actuator_gear[:, 0], 1)
    np.testing.assert_array_equal(m.actuator_gear[:, 1:], 0)
    assert np.all(m.actuator_forcelimited)
    assert np.all(m.actuator_ctrllimited)
    np.testing.assert_array_equal(u[:: 2 * n, :44].repeat(2 * n, axis=0), u[:, :44])
    kp = m.actuator_gainprm[:44, 0]
    kd = -m.actuator_biasprm[:44, 2]
    np.testing.assert_array_equal(kp, -m.actuator_biasprm[:44, 1])
    np.testing.assert_array_equal(m.actuator_biasprm[:44, 0], 0)
    np.testing.assert_array_equal(m.actuator_gainprm[44:, 0], 1)
    np.testing.assert_array_equal(m.actuator_biasprm[44:, :3], 0)
    vel = np.empty((len(u), 44))
    tau = np.empty((len(u), m.nu))
    states = np.empty_like(q[1:])
    d.qpos[:] = q[0]
    for i, cmd in enumerate(u):
        vel[i] = d.qvel[hand]
        d.ctrl[:] = cmd
        mj.mj_step(m, d)
        tau[i] = d.actuator_force
        states[i] = d.qpos
    np.testing.assert_array_equal(q[1:], states)
    bounded = np.clip(u, *m.actuator_ctrlrange.T)
    assert np.array_equal(u, bounded)
    expected = bounded.copy()
    expected[:, :44] = kp * (bounded[:, :44] - q[:-1, hand]) - kd * vel
    np.clip(expected, *m.actuator_forcerange.T, out=expected)
    delta = np.max(abs(expected - tau), axis=0)
    assert delta.max() < 1e-11
    displacement = np.diff(q[:, hand], axis=0)
    work = displacement * tau[:, :44]
    fingers = {}
    for k, j in enumerate(hand):
        fingers[m.joint(j).name] = {
            "channel": k,
            "qpos": int(j),
            "kp_Nm_rad": float(kp[k]),
            "kd_Nms_rad": float(kd[k]),
            "range_Nm": m.actuator_forcerange[k].tolist(),
            "max_abs_discrepancy_Nm": float(delta[k]),
            "travel_rad": float(abs(displacement[:, k]).sum()),
            "positive_work_J": float(np.maximum(0, work[:, k]).sum()),
            "squared_torque_integral_Nm2s": float((tau[:, k] @ tau[:, k]) * dt),
        }

    def read(ms):
        return sample(ms, int(ms * n), u, q, vel, tau, loads)

    report = {
        "source": "simulation, continuous replay of " + NAME,
        "step_us": dt * 1e6,
        "num_steps": len(u),
        "finger_target_period_ms": 2,
        "finger_torque_comparisons": len(u) * 44,
        "max_finger_error_Nm": float(delta[:44].max()),
        "max_robot_motor_error_Nm": float(delta[44:].max()),
        "fingers": fingers,
        "examples": [read(t) for t in STAMPS],
    }
    return report, read


def record(*, check=False, ms=None):
    report, read = check_drives()
    rows = io.StringIO()
    writer = csv.DictWriter(rows, fieldnames=list(read(0)), lineterminator="\n")
    writer.writeheader()
    last_ms = report["num_steps"] // 8
    for stamp in range(0, last_ms, 2):
        writer.writerow({k: format(v, ".10g") for k, v in read(stamp).items()})
    for suffix, data in (
        (".json", json.dumps(report, indent=2, allow_nan=False) + "\n"),
        (".csv", rows.getvalue()),
    ):
        path = PATH.with_suffix(suffix)
        if check:
            assert path.read_text() == data, path
        else:
            path.write_text(data)
    print(
        report["finger_torque_comparisons"],
        "finger torque comparisons, max error",
        report["max_finger_error_Nm"],
        "Nm",
        flush=True,
    )
    if ms is not None:
        if not 0 <= ms < last_ms or not float(ms * 8).is_integer():
            raise ValueError(
                "Choose a timestamp from 0 to 8999.875 ms in 0.125 ms increments"
            )
        print(json.dumps(read(ms), indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--ms", type=float)
    record(**vars(p.parse_args()))
