"""Post hoc evaluator. Keep all withheld state out of the S0-S3 interfaces."""

import mujoco as mj
import numpy as np
from hand import axis
from pass_path import pose
from pen_policy import END, PERIOD, SETTLE
from pick_world import ARMS, MOTORS, NQ
from spin import FWD


def views(m, trajectory, side, direction):
    d = mj.MjData(m)
    d.qpos[:] = trajectory[0]
    mj.mj_kinematics(m, d)
    p, R = pose(d, side)
    R = R @ np.diag([1.0, 1 - 2 * side, 1.0])
    n = direction * axis(trajectory[:, NQ + 3 : NQ + 7]) @ R
    x = (trajectory[:, NQ : NQ + 3] - p) @ R * 1.0e3
    radius = np.hypot(n @ FWD, n[:, 1])
    w = np.unwrap(np.arctan2(-n[:, 1], n @ FWD)) / (2 * np.pi)
    return x, n, radius, w - w[0]


def audit_turn(io, spin, z):
    t = spin["t"] + spin["probe_ms"]
    side = spin["side"]
    direction = spin["direction"]
    log = io.audit
    q = np.asarray(log.q[t : t + END + 1])
    if len(q) < END + 1:
        return {"success": False, "five": False, "valid": 0, "reasons": ["interrupted"]}
    a, n, radius, w = views(io.model, q, side, direction)
    com = a + z[1] * direction * n
    support = np.asarray(log.support[t : t + END])[:, side] > 0.005
    other = np.asarray(log.support[t : t + END])[:, 1 - side] > 0.005
    wrist = np.r_[12, ARMS[side]]
    at = np.abs(q[:, wrist] - q[:1, wrist]).max()
    reasons = []

    def check(condition, why):
        if not condition:
            reasons.append(why)

    check(at < 0.01, "unsteady_wrist")
    check(not other.any(), "other_hand")
    check(radius[: SETTLE + 1].min() > 0.08, "catch_radius")
    valid = 0
    cycles = []
    for k in range(5):
        i = SETTLE + k * PERIOD
        j = i + PERIOD
        r = radius[i : j + 1]
        v = np.r_[w[j] - w[i], w[j], r.min(), r.mean(), support[i:j].mean()]
        check(abs(v[0] - 1.0) < 0.125, f"arc_{k + 1}")
        check(abs(v[1] - k - 1.0) < 0.125, f"total_{k + 1}")
        check(v[2] > 0.08, f"radius_{k + 1}")
        check(v[3] > 0.29, f"mean_{k + 1}")
        check(v[4] > 0.9, f"support_{k + 1}")
        cycles.append(v.tolist())
        if not reasons:
            valid += 1
    check(radius[SETTLE + 5 * PERIOD :].min() > 0.08, "brake_radius")
    span = np.linalg.norm(np.ptp(com[-501:], axis=0))
    wobble = np.ptp(w[-501:]) * 360.0
    check(abs(w[-1] - 5.0) < 0.06, "brake_angle")
    check(span < 2.0, "com_span")
    check(wobble < 7.0, "brake_drift")
    check(support[-500:].mean() > 0.95, "brake_support")
    h = MOTORS[side]
    tau = np.asarray(log.tau[t : t + END])[:, side * 22 : side * 22 + 22]
    speed = np.asarray(log.v[t : t + END])[:, h]
    return {
        "success": not reasons,
        "five": valid == 5,
        "reasons": reasons,
        "valid": valid,
        "min_radius": float(radius.min()),
        "critical_ms": int(radius.argmin()),
        "start": np.r_[a[0], n[0]].tolist(),
        "end": np.r_[a[-1], n[-1]].tolist(),
        "net": float(w[-1]),
        "cycles": cycles,
        "load_fraction": float(support.mean()),
        "other_hand_ms": int(other.sum()),
        "stop_span_mm": float(span),
        "stop_drift_deg": float(wobble),
        "wrist_mrad": float(at * 1e3),
        "work_J": float(np.maximum(speed * tau, 0.0).sum() * 0.001),
        "travel_rad": float(abs(speed).sum() * 0.001),
        "effort": float((tau**2).sum() * 0.001),
        "travel_finger": np.add.reduceat(
            abs(speed).sum(0) * 0.001, [0, 5, 9, 13, 17]
        ).tolist(),
    }


def violations(io, row):
    """First rejected sample at the END of the corresponding millisecond."""
    first = {}
    depth = np.asarray(io.audit.depth).reshape(-1, 4)
    velocity = np.asarray(io.audit.v)
    if len(depth):
        for name, condition in {
            "table": depth[:, 0] >= 1.3,
            "shaft": depth[:, 1] >= 1.3,
            "desk_contact": depth[:, 2] >= 1.3,
            "other_collision": depth[:, 3] >= 0.12,
            "overspeed": (np.abs(velocity[:, :NQ]) > io.speed).any(1),
        }.items():
            if condition.any():
                first[name] = int(condition.argmax() + 1)
    if io.drive.first_clip is not None:
        first["torque_clip"] = io.drive.first_clip + 1
    if row["result"] == "veto":
        first["veto"] = row["elapsed_ms"]
    assert row["safe"] == (not first)
    return first


def evaluate(io, row):
    history = row["events"]
    spins = [e for e in history if e["state"] == "spin"]
    z = row["case"]["z"]
    row["spin"] = [audit_turn(io, e, z) for e in spins]
    row["regrips"] = sum(e["state"] == "place" for e in history)
    row["nudges"] = sum(e["state"] == "nudge" for e in history)
    row["violations_ms"] = violations(io, row)
    deadline = min(row["violations_ms"].values(), default=io.tick + 1)
    held = max((v["t"] for v in history if v["state"] == "held"), default=0)
    row["acquired"] = bool(row["declared"] and row["held"] and held < deadline)
    row["transferred"] = bool(spins and spins[0]["t"] < deadline and row["acquired"])
    for metrics, event in zip(row["spin"], spins):
        metrics["prefix_safe"] = event["t"] + event["probe_ms"] + END < deadline
    row["five"] = (
        row["safe"] and row["transferred"] and any(r["five"] for r in row["spin"])
    )
    row["success"] = (
        row["safe"] and row["transferred"] and any(r["success"] for r in row["spin"])
    )
    acknowledged = history[-1].get("reason") == "sensor_stop"
    row["sensor_stop"] = acknowledged
    row["confirmed_success"] = bool(
        acknowledged
        and row["safe"]
        and row["transferred"]
        and row["spin"][-1]["success"]
    )
    if not row["success"] and not row["reason"]:
        if not row["safe"]:
            row["reason"] = "limits"
        elif not row["acquired"]:
            row["reason"] = "invalid_pick"
        elif not spins:
            row["reason"] = "no_transfer"
        else:
            row["reason"] = row["spin"][-1]["reasons"][0]
    return row
