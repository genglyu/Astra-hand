"""Recreate a stage routine with zero initial velocity and a sensor-free Wave. Log contacts and work."""

import argparse
import json

import mujoco as mj
import numpy as np
from demo import check_commands
from hand import DT, ROOT, axis
from spin import FINGERS, SPEED
from stage_train import direction, world_w
from tricks import LOCAL, OUT, TASKS, local, specimen
from walk_train import PATH, PRE, SPAN

TRACK = ROOT / "controls"
LABELS = ("palm", *FINGERS)


def load(k):
    with np.load(TRACK / f"stage_{k}.npz") as f:
        return f["q"], f["ctrl"]


def gap(x):
    t = np.arange(len(x)) + 1
    return int(np.max(t - np.maximum.accumulate(x * t)))


def walk(data):
    q = data["qpos"]
    contact = data["normal_n"][:, 0, 1:] > 0.005
    a = axis(q[:, 25:]) @ LOCAL.T
    phi = np.unwrap(np.arctan2(a[:, 0], a[:, 2]))
    x = local(q[:, 22:25]) * 1000
    tags = PRE + SPAN * np.arange(7)
    rows = []
    for i, t in enumerate(tags):
        j = PATH[i] + 2
        end = slice(t - 66, t)
        load = data["normal_n"][end, 0, :].sum(0)
        f = int(load.argmax())
        prev = tags[max(i - 1, 0)]
        v = slice(prev, t + 1)
        sign = 1 if i < 4 else -1
        advance = float(np.degrees(phi[t] - phi[prev]))
        drift = float((x[t, 0] - x[prev, 0]) * sign)
        in_touch = contact[prev:t].any(1)
        radius = np.hypot(a[v, 0], a[v, 2])
        row = {
            "ms": int(t),
            "finger": LABELS[f],
            "advance_deg": advance,
            "face_up": "sun" if a[t, 2] > 0 else "star",
            "local_mm": x[t].tolist(),
            "contact_pct": float(100.0 * in_touch.mean()) if len(in_touch) else None,
            "max_air_ms": gap(in_touch) if i else 0,
            "min_projection": float(radius.min()),
            "target_normal_impulse_ns": float(load[j] * DT),
        }
        row["passed"] = bool(
            j == f
            and load[j] > 0.02
            and (-1) ** i * a[t, 2] > 0.87
            and (
                not i
                or (
                    drift > 11.0
                    and abs(sign * advance - 180.0) < 20.0
                    and radius.min() > 0.78
                    and in_touch.mean() > 0.75
                    and gap(in_touch) < 38
                )
            )
        )
        rows.append(row)
    final = np.linalg.norm(x[-1] - x[tags[0]])
    return {
        "transfer": rows,
        "outbound_flips": float((phi[tags[3]] - phi[PRE]) / np.pi),
        "return_flips": float((phi[tags[3]] - phi[tags[-1]]) / np.pi),
        "end_error_mm": float(final),
        "motion_passed": bool(all(z["passed"] for z in rows) and final < 4.5),
    }


def toss(data, k):
    q = data["qpos"]
    tip = direction(q[:, 25:], k)
    com = data["com_m"][:, 0]
    normal = data["normal_n"][:, 0, :]
    # A flight excludes even unloaded hand-prop contacts.
    contact = data["contact"][:, 0]
    top = int(np.argmax(com[:, 0]))
    prev = np.where(contact[:top])[0]
    nxt = np.where(contact[top:])[0] + top
    if not len(prev) or not len(nxt):
        return {"motion_passed": False}
    start = int(prev[-1] + 1)
    stop = int(nxt[0])
    if stop - start < 3:
        return {"motion_passed": False}
    v = slice(start, stop + 1)
    n = tip[v]
    spin = world_w(q[v, 25:], data["qvel"][start - 1 : stop, 25:])
    spin -= n * (spin * n).sum(1, keepdims=True)
    pole = spin.sum(0)
    pole /= max(np.linalg.norm(pole), 1.0e-12)
    x = n[0] - n[0].dot(pole) * pole
    x /= max(np.linalg.norm(x), 1.0e-12)
    y = np.cross(pole, x)
    angle = np.unwrap(np.arctan2(n @ y, n @ x))
    turns = float((angle[-1] - angle[0]) / (np.pi * 2))
    radius = float(np.hypot(n @ x, n @ y).min())
    lift = float((com[top, 0] - com[148, 0]) * 1000)
    launch = float((com[top, 0] - com[start, 0]) * 1000)
    err = np.linalg.norm(
        (np.diff(com[v], n=2, axis=0) / DT**2 - data["gravity"]), axis=1
    )
    return {
        "air_start_ms": start,
        "air_end_ms": stop,
        "air_ms": stop - start,
        "apex_ms": top,
        "rise_from_rest_mm": lift,
        "rise_from_release_mm": launch,
        "turns": turns,
        "min_projection": radius,
        "flight_accel_error_max_m_s2": float(err.max()),
        "motion_passed": bool(
            0.93 < turns < 1.07
            and launch > 42
            and lift > 82
            and radius > 0.85
            and stop - start > 220
            and np.mean(normal[70:160].sum(1) > 0.005) > 0.92
            and np.all(np.diff(angle) > -0.002)
        ),
    }


def play(k, m=None, commands=None):
    if m is None:
        m = specimen(k)
    if commands is None:
        commands = load(k)
    q0, u = commands
    n = len(u)
    if m.neq or m.nsensor or not np.array_equal(u[::2], u[1::2]):
        raise ValueError("Sensor-free simulation with commands held for 2 ms required")
    d = mj.MjData(m)
    d.qpos[:] = q0
    items = (
        ("red", "black")
        if k == "cards"
        else (("coin",) if k in ("walk", "toss") else ("prop",))
    )
    ids = [m.body(name).id for name in items]
    q = np.empty((n + 1, m.nq))
    q[0] = q0
    vel = np.empty((n, m.nv))
    tau = np.empty((n, 22))
    normal = np.zeros((n, len(ids), 6))
    contact = np.zeros((n, len(ids)), bool)
    depth = np.zeros((n, 3))
    obj = np.full(m.nbody, -1)
    part = np.zeros(m.nbody, dtype=int)
    for j in range(1, m.nbody):
        name = m.body(j).name
        if j in ids:
            obj[j] = ids.index(j)
        elif name.split("_")[1] in FINGERS:
            part[j] = LABELS.index(name.split("_")[1])
    forces = np.empty(6)
    steps = round(DT / m.opt.timestep)
    work = travel = speed_ratio = 0.0
    tau.fill(0.0)
    for i, c in enumerate(u):
        d.ctrl[:] = c
        for substep in range(steps):
            before = d.qpos[:22].copy()
            mj.mj_step(m, d)
            if np.any(d.xfrc_applied) or np.any(d.qfrc_applied):
                raise RuntimeError("external assistance")
            dq = d.qpos[:22] - before
            torque = d.qfrc_actuator[:22]
            work += np.maximum(torque * dq, 0).sum()
            travel += abs(dq).sum()
            speed_ratio = max(speed_ratio, float((abs(d.qvel[:22]) / SPEED).max()))
            tau[i] += torque / steps
            for idx, z in enumerate(d.contact):
                if z.efc_address < 0:
                    continue
                a, b = m.geom_bodyid[z.geom1], m.geom_bodyid[z.geom2]
                if obj[b] > obj[a]:
                    a, b = b, a
                first = int(obj[a])
                second = int(obj[b])
                column = 0 if first < 0 else 2 if second >= 0 else 1
                depth[i, column] = max(depth[i, column], -z.dist)
                if first < 0 or second >= 0:
                    continue
                contact[i, first] = True
                mj.mj_contactForce(m, d, idx, forces)
                normal[i, first, part[b]] += forces[0] / steps
        q[i + 1] = d.qpos
        vel[i] = d.qvel
    if any(w.number for w in d.warning) or not np.isfinite(q).all():
        raise RuntimeError("Bad replay")
    from scipy.spatial.transform import Rotation

    centers = []
    for j, bi in enumerate(ids):
        a = 22 + 7 * j
        rot = Rotation.from_quat(q[:, a + 3 : a + 7], scalar_first=True)
        centers.append(q[:, a : a + 3] + rot.apply(m.body(bi).ipos))
    com = np.stack(centers, axis=1)
    names = [m.joint(i).name for i in range(22)]
    data = {
        "qpos": q,
        "qvel": vel,
        "ctrl": u,
        "dt": DT,
        "torque_nm": tau,
        "gravity": m.opt.gravity.copy(),
        "normal_n": normal,
        "penetration_m": depth,
        "contact": contact,
        "objects": np.asarray(items),
        "com_m": com,
        "joints": np.array(names),
        "parts": np.array(LABELS),
    }
    drift = np.linalg.norm(np.ptp(com[-501:], axis=0), axis=1)
    held = (normal[-500:].sum(2) > 0.005).mean(0)
    limits = check_commands(names, u, q)
    result = {
        "task": k,
        "duration_ms": len(u),
        "gravity_m_s2": m.opt.gravity.tolist(),
        "physics_hz": 1000 * steps,
        "drive_hz": 500,
        "control_violations": limits,
        "max_joint_speed_ratio": speed_ratio,
        "penetration_mm": dict(
            zip(("hand", "object", "between"), (depth.max(0) * 1e3).tolist())
        ),
        "span_mm_final500": (drift * 1e3).tolist(),
        "held_final500": held.tolist(),
        "max_normal_n": float(normal.sum(2).max()),
        "positive_work_j": float(work),
        "travel_rad": float(travel),
        "initial_overlap_mm": float(depth[0].max() * 1000),
        "mass_g": [float(m.body(i).mass[0] * 1000) for i in ids],
    }
    if k == "cards":
        from card_show import grade

        result.update(grade(data))
    else:
        result.update(walk(data) if k == "walk" else toss(data, k))
    result["passed"] = bool(
        result["motion_passed"]
        and speed_ratio <= 1
        and limits == 0
        and np.max(depth[0]) < 1e-7
        and depth.max() < 0.0013
        and (held.min() > 0.94 or k == "cards")
        and drift.max() < 0.0015
    )
    return result, data


def generate(k):
    r, d = play(k)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / (k + ".npz"), **d)
    (OUT / (k + ".json")).write_text(json.dumps(r, indent=2) + "\n")
    print(
        k,
        r["passed"],
        {a: v for a, v in r.items() if a not in ("transfer", "gravity_m_s2")},
        flush=True,
    )
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("routine", choices=[*TASKS, "all"], default="all", nargs="?")
    arg = ap.parse_args()
    results = [
        generate(k)["passed"] for k in TASKS if k == arg.routine or arg.routine == "all"
    ]
    raise SystemExit(not all(results))
