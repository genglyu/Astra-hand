"""Independent contact accounting and motor replay for the preload experiment."""

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path

import mujoco as mj
import numpy as np
from glove_contact import CONTACT, OFF, REOPEN, Gauge, Test, analyze, prepare, ramp
from glove_model import write_json
from glove_preload import ASSISTED, FLEX, PRE

OUT = PRE / "validation"


def terms(m, d, gauge):
    # Split J^T lambda by constraint type and contact pair. Neither limit
    # nor internal flexion torques are counted as grip.
    kinds = mj.mjtConstraint
    category = np.full(d.nefc, -1, int)
    category[d.efc_type == int(kinds.mjCNSTR_FRICTION_DOF)] = 0
    category[d.efc_type == int(kinds.mjCNSTR_LIMIT_JOINT)] = 1
    contact = d.efc_type >= int(kinds.mjCNSTR_CONTACT_FRICTIONLESS)
    for j, con in enumerate(d.contact):
        a, b = m.geom_bodyid[con.geom]
        tag = 3
        if gauge.empty:
            if (gauge.palm[a] and gauge.distal[b]) or (
                gauge.palm[b] and gauge.distal[a]
            ):
                tag = 2
        elif gauge.gauge in (a, b):
            tag = 4 if (a in (0, gauge.bench) or b in (0, gauge.bench)) else 2
        category[contact & (d.efc_id == j)] = tag
    assert not (category < 0).any()
    out = np.zeros((5, m.nv))
    for k, v in enumerate(out):
        mj.mj_mulJacTVec(m, d, v, np.where(category == k, d.efc_force, 0.0))
    np.testing.assert_allclose(out.sum(0), d.qfrc_constraint, atol=1.0e-10)
    ma = np.zeros(m.nv)
    mj.mj_mulM(m, d, ma, d.qacc)
    dyn = d.qfrc_passive + d.qfrc_actuator + out.sum(0) - d.qfrc_bias - ma
    assert not (d.qfrc_applied.any() or d.xfrc_applied.any() or m.neq)
    # A free object's first three entries are forces in N, never report
    # those as joint torques. Record the residual of the finite solver.
    assert abs(dyn).max() < 1.0e-5, (d.time, abs(dyn).max())
    return out, ma, float(abs(dyn[:22]).max())


def accounting(c, m, d, s, log, step=10):
    obs = Gauge(m, c.empty)
    b = int(log["stop"])
    values = []
    motor = []
    compare = []
    minimum_gap = []
    if c.off:
        m.opt.disableflags |= OFF
    if s is not None:
        mj.set_mjcb_passive(s.passive)
    try:
        for i in range(b - 1000, b, step):
            mj.mj_resetData(m, d)
            d.qpos[:] = log["q"][i]
            if not c.empty:
                d.mocap_pos[0, 1] = -0.072 - 0.218 * ramp(i - 1050, 480.0)
            mj.mj_differentiatePos(m, d.qvel, 0.001, log["q"][i - 1], log["q"][i])
            np.testing.assert_allclose(d.qvel[:22], log["vel"][i - 1], atol=2.0e-11)
            d.ctrl[:] = log["command"][i]
            m.actuator_biasprm[:, 0] = log["feed"][i]
            mj.mj_forward(m, d)
            contact, _ = obs.inspect(m, d)
            compare.append(abs(contact[:6] - log["contacts"][i, :6]).max())
            group, M, error = terms(m, d, obs)
            leaf = np.zeros(22) if s is None else s.last.copy()
            np.testing.assert_allclose(leaf, log["passive"][i], atol=2.0e-11)
            np.testing.assert_allclose(
                d.qfrc_actuator[:22], log["tau"][i], atol=2.0e-10
            )
            signed = np.vstack(
                [
                    leaf,
                    d.qfrc_passive[:22] - leaf,
                    -d.qfrc_bias[:22],
                    d.qfrc_actuator[:22],
                    group[:, :22],
                    -M[:22],
                ]
            )
            np.testing.assert_allclose(signed.sum(0), 0.0, atol=1.0e-5)
            values.append(signed)
            motor.append(error)
            minimum_gap.append(np.rad2deg(m.jnt_range[:22, 1] - d.qpos[:22]))
    finally:
        if s is not None:
            mj.set_mjcb_passive(None)
    names = (
        "glove",
        "other_passive",
        "minus_bias",
        "motor",
        "joint_friction",
        "joint_stop",
        "palm_or_load",
        "other_contacts",
        "support",
        "minus_inertia",
    )
    means = dict(zip(names, np.mean(values, axis=0).tolist(), strict=True))
    return {
        "count": len(values),
        "step_ms": step,
        "last_second_mean_Nm": means,
        "max_dynamic_residual_Nm": float(max(motor)),
        "contact_replay_error_N": float(max(compare)),
        "min_upper_margin_deg": np.min(minimum_gap, axis=0).tolist(),
        "stop_abs_Nm": np.mean(abs(np.array(values)[:, 5]), axis=0).tolist(),
    }


def replay(key):
    info = json.loads((CONTACT / (key + ".json")).read_text())
    c = Test(**info["test"])
    _, m, d, s = prepare(c)
    path = CONTACT / (key + ".npz")
    with np.load(path, allow_pickle=False) as f:
        log = dict(f)
    assert asdict(c) == info["test"]
    q = log["q"][:, :22]
    tau = log["tau"]
    a, b = int(log["start"]), int(log["stop"])
    assert m.njnt >= 22 and not m.neq and m.nu == 22
    assert np.allclose(np.linalg.norm(m.opt.gravity), 9.81)
    assert all(np.all(np.isfinite(v)) for v in log.values())
    expected = m.actuator_gainprm[:, 0] * (log["command"] - q[:-1]) + log["feed"]
    strength = log.get("authority", np.ones(len(tau)))
    assert np.all((0 <= strength) & (strength <= 1.0))
    if c.ramp_ms:
        assert strength[b] == 0.0 and np.all(np.diff(strength[b:]) >= 0.0)
        assert (strength[b + c.ramp_ms :] == 1.0).all()
    expected *= strength[:, None]
    expected[1:] += (
        np.sqrt(strength[1:, None]) * m.actuator_biasprm[:, 2] * log["vel"][:-1]
    )
    expected = np.clip(expected, *m.actuator_forcerange.T)
    if c.off:
        for field in ("command", "feed", "tau"):
            assert not log[field][c.dark : b].any(), (key, field)
        expected[c.dark : b] = 0.0
    maxdiff = float(abs(expected - tau).max())
    assert maxdiff < 1.0e-9
    if not c.empty:
        assert m.nq == 29
        assert np.max(abs(np.linalg.norm(log["q"][:, 25:29], axis=1) - 1.0)) < 1.0e-8
    np.testing.assert_allclose(np.diff(q, axis=0), log["vel"] * 0.001, atol=1.0e-10)
    rebuilt = analyze(c, m, log)
    for field in (
        "min_normal_N",
        "final_normal_N",
        "torque_cost_Nm2",
        "saturated",
        "firmware_violations",
        "reopen_tail_pp_deg",
        "opened",
    ):
        np.testing.assert_allclose(
            info[field], rebuilt[field], rtol=1.0e-11, atol=1.0e-10
        )
    err = np.rad2deg(q[b:-1] - log["ref"][b:])[:, ASSISTED]
    err = err[c.ramp_ms :]
    duration = REOPEN + c.lead_ms
    tail = err[-600:]
    fft = (
        2.0
        * abs(np.fft.rfft((tail - tail.mean(0)) * np.hanning(600)[:, None], axis=0))
        / np.hanning(600).sum()
    )
    f = np.fft.rfftfreq(600, 0.001)
    power = tau[b:] * np.diff(q[b:], axis=0) * 1000.0
    checks = accounting(c, m, d, s, log)
    checks.update(
        max_motor_replay_Nm=maxdiff,
        hold_ms=b - a,
        hold_tau_2=float((tau[a:b] ** 2).sum(1).mean()),
        opening_rms_deg=float(np.sqrt(np.mean(err[:duration] ** 2))),
        opening_peak_deg=float(abs(err[:duration]).max()),
        end_move_peak_deg=float(abs(err[duration]).max()),
        tail_4_100_Hz_amplitude_deg=float(fft[(f >= 4) & (f <= 100)].max()),
        power_open_positive_J=float(np.maximum(power, 0.0).sum() / 1000.0),
        index_spring_peak_Nm=float(abs(log["passive"][:, 5:9]).max()),
        pressure_support_N=float(log["contacts"][a:b, 6].max()),
        grip_effect_Nm=float(
            abs(np.array(checks["last_second_mean_Nm"]["palm_or_load"])[FLEX]).sum()
        ),
    )
    assert checks["index_spring_peak_Nm"] == 0.0
    return checks, [m.joint(i).name for i in range(22)]


def report(dest=OUT):
    dest.mkdir(exist_ok=True, parents=True)
    keys = []
    for group in (
        "balance",
        "empty",
        "long",
        "bench",
        "paired",
        "trim",
        "powered",
        "restore",
        "staged",
    ):
        if not (CONTACT / group / "metrics.json").is_file():
            raise FileNotFoundError(group)
        keys.extend(
            str(p.relative_to(CONTACT).with_suffix(""))
            for p in sorted((CONTACT / group).glob("*.npz"))
        )
    details = {}
    worst = (0.0, None)
    for i, key in enumerate(keys):
        print("audit", key, flush=True)
        v, labels = replay(key)
        details[key] = v
        if v["contact_replay_error_N"] > worst[0]:
            worst = v["contact_replay_error_N"], key
        if (i + 1) % 10 == 0:
            print(i + 1, key, "max pressure delta", worst, flush=True)
    write_json(dest / "audit.json", {"joints": labels, "traces": details})
    fields = list(details[keys[0]]["last_second_mean_Nm"])
    with (dest / "balance.csv").open("w", newline="") as f:
        table = csv.writer(f)
        table.writerow(
            [
                "test",
                "joint",
                *(k + "_Nm" for k in fields),
                "abs_stop_Nm",
                "upper_margin_deg",
            ]
        )
        for key, row in details.items():
            for j, label in enumerate(labels):
                table.writerow(
                    [
                        key,
                        label,
                        *[row["last_second_mean_Nm"][k][j] for k in fields],
                        row["stop_abs_Nm"][j],
                        row["min_upper_margin_deg"][j],
                    ]
                )
    print(len(keys), "complete", worst)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=OUT)
    report(p.parse_args().out)
