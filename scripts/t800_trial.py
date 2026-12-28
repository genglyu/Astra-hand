"""Full coupled T800 Pro and Wave dynamics. The hand and robot share one solver."""

import argparse
import json
from pathlib import Path
from typing import NamedTuple

import mujoco as mj
import numpy as np
from demo import check_commands
from fruit import orientation
from hand import axis
from poker_play import occlusion
from poker_robust import CONTROL, read
from scipy.spatial.transform import Rotation
from snap_play import sat
from spin import HOLD, PERIOD, SETTLE, SPEED, components
from t800_model import (
    ADAPTER_MASS,
    CACHE,
    EXTENSION,
    PALM,
    REVISION,
    RIGHT,
    ROOT,
    TASKS,
    build,
    coords,
    source,
)
from t800_plan import sample_plan

AUDIENCE = np.array([1.74, 0.29, 1.75])

AR = np.arange(27, 34)
HAND = np.arange(34, 56)
RBT = np.r_[:34, 56:58]
OBJECTS = {
    "toss": ("coin",),
    "walk": ("coin",),
    "apple": ("item",),
    "ball": ("item",),
    "poker": ("red", "black"),
    "pen": ("pen",),
}
OBJECTS["chop"] = ("near", "far", "bite")


def clip(task, n=10, path=None):
    if task == "poker":
        a = read(path or CONTROL)
        return a["q"], a["cmd"].repeat(8, axis=0), a
    category = (
        "spin"
        if task == "pen"
        else "economy"
        if task in ("apple", "ball")
        else "tricks"
    )
    name = "feedback" if task == "pen" else task
    p = ROOT / f"outputs/v3/{category}/{name}.npz"
    with np.load(p) as f:
        q = f["qpos"][0]
        u = f["ctrl"]
        meta = {}
        if task in ("apple", "ball"):
            meta["settle"] = int(f["settle_steps"])
    if task == "pen":
        if n < 1 or n > 100:
            raise ValueError("Pen template length must be between 1 and 100")
        u = np.vstack([u[: SETTLE + PERIOD * n], u[-HOLD:]])
        meta["goal"] = n
    return q, u, meta


def transform(p, R, local):
    q = local.copy()
    for j in range(22, len(q), 7):
        q[j : j + 3] = p + R @ local[j : j + 3]
        q[j + 3 : j + 7] = (
            Rotation.from_matrix(R)
            * Rotation.from_quat(local[j + 3 : j + 7], scalar_first=True)
        ).as_quat(scalar_first=True)
    return q


def relative(q, palm):
    root = Rotation.from_quat(palm[:, 3:], scalar_first=True).inv()
    out = np.column_stack([q[:, HAND], q[:, 58:]])
    for j in range(22, out.shape[1], 7):
        out[:, j : j + 3] = root.apply(out[:, j : j + 3] - palm[:, :3])
        out[:, j + 3 : j + 7] = (
            root * Rotation.from_quat(out[:, j + 3 : j + 7], scalar_first=True)
        ).as_quat(scalar_first=True)
    return out


def limits(m):
    speeds = {
        j.get("name"): float(j.find("limit").get("velocity"))
        for j in source().findall("joint")
        if j.get("type") != "fixed"
    }
    return np.r_[
        [speeds[m.joint(j).name] for j in range(34)],
        SPEED,
        [speeds[m.joint(j).name] for j in range(56, 58)],
    ]


def gains(k=1.0):
    # Servos close on native joint encoder angles and speed only. Integral-free
    # diagonal PD, with a feedforward term for gravity and planned acceleration.
    leg = [1450, 1500, 1200, 1350, 790, 680]
    arm = [2700, 2550, 1600, 1790, 790, 290, 290]
    leg_d = [96, 92, 66, 71, 25, 20]
    arm_d = [136, 133, 52, 70, 15, 6, 6]
    kp = np.array(leg * 2 + [2800] + arm + [8] * 7 + arm + [64, 52], float)
    kd = np.array(leg_d * 2 + [200] + arm_d + [0.18] * 7 + arm_d + [2.0, 1.55], float)
    return kp * k, kd * np.sqrt(k)


def initial(m, q0, plan):
    d = mj.MjData(m)
    d.qpos[:58] = plan[0, 0]
    d.qpos[HAND] = q0[:22]
    mj.mj_kinematics(m, d)
    h = d.body(PALM)
    world = transform(h.xpos, h.xmat.reshape(3, 3), q0)
    d.qpos[58 : 58 + len(world) - 22] = world[22:]
    mj.mj_forward(m, d)
    assert not np.any(d.qvel)
    return d


class ArmUpdate(NamedTuple):
    """Replace future right-arm references, with an explicit processing delay."""

    delay_ms: int
    path: np.ndarray


def simulate(
    m,
    task,
    q0,
    u,
    plan,
    k=1.0,
    log=True,
    controller=None,
    monitor=None,
    state=None,
    guard=None,
):
    step = round(0.001 / m.opt.timestep)
    if state is not None and q0 is not None:
        raise ValueError("Provide an initial pose or a live simulation state, not both")
    d = initial(m, q0, plan) if state is None else state
    props = OBJECTS[task] if isinstance(task, str) else task
    ids = np.array([m.body(name).id for name in props])
    assert np.array_equal(m.actuator_trnid[:, 0], np.r_[HAND, RBT])
    assert np.array_equal(coords(m), AR)
    assert not (m.neq or m.nsensor)
    n = len(u)
    assert n == step * (plan.shape[1] - 1)
    sub = np.arange(n) / step
    ix = sub.astype(int)
    w = (sub - ix)[:, None]
    target = plan[:, ix] * (1 - w) + plan[:, ix + 1] * w
    h = m.body(PALM).id
    last = m.body("LINK_HEAD_PITCH").id
    controls = np.empty((n, 58))
    if controller is None:
        controls[:, :22] = u
    else:
        assert task == "pen" and step == 1
        controls[:, :22] = np.nan
        controls[: SETTLE + PERIOD, :22] = controller.opening()
    q = np.empty((n + 1, m.nq))
    vel = np.empty((n, m.nv))
    pose = np.empty((n + 1, 7))
    tau = np.empty((n, 58))
    touch = np.zeros((n, len(ids), 2))
    depth = np.zeros((n, 4))
    load = np.zeros((n, len(ids), 6))
    limit = m.actuator_forcerange[22:, 1]
    force = np.empty(6)
    if guard is None:
        events = {}
    elif isinstance(guard, tuple):
        events = dict([guard])
    else:
        events = dict(guard)
    if any(not isinstance(t, (int, np.integer)) or not 0 <= t < n for t in events):
        raise ValueError("Observation outside the control schedule")
    kp, kd = gains(k)
    inertia = np.zeros(m.nv)
    desired = np.zeros(m.nv)
    obj = np.full(m.nbody, -1)
    obj[ids] = np.arange(len(ids))
    # A flexible playing card has a free central panel with passive
    # hinged descendants. All of its contacts belong to the same prop.
    if not isinstance(task, str):
        for i, root_id in enumerate(ids):
            obj[m.body_rootid == root_id] = i
    body = m.geom_bodyid
    membership = np.zeros(m.nbody, dtype=int)
    for j in range(h, last):
        for digit, word in enumerate(["thumb", "index", "middle", "ring", "pinky"], 1):
            if word in m.body(j).name:
                membership[j] = digit
    over = np.zeros(len(RBT))
    for i in range(n):
        # d.qfrc_bias and d.qM are from the latest joint state evaluation.
        # No object-state feedback enters this controller.
        if i in events:
            # No step is taken if the camera gate rejects. Rendering uses a
            # separate MjData so the live solver and warm start stay intact.
            update = events[i](d.qpos.copy())
            if isinstance(update, ArmUpdate):
                if controller is not None or not isinstance(task, tuple) or i % step:
                    raise ValueError("Arm registrations require an integer millisecond")
                revised = update.path
                j = i // step + update.delay_ms
                if not (
                    update.delay_ms > 0
                    and j < plan.shape[1] - 1
                    and revised.shape == plan.shape
                    and np.isfinite(revised).all()
                ):
                    raise ValueError("Invalid future arm references")
                if not np.array_equal(plan[:, : j + 1], revised[:, : j + 1]):
                    raise ValueError("Camera update would change the past")
                other = np.setdiff1d(np.arange(plan.shape[-1]), AR)
                if not np.array_equal(plan[:, :, other], revised[:, :, other]):
                    raise ValueError("Only right-arm references may change")
                plan = revised
                future = slice(j * step, None)
                ticks = ix[future]
                blend = w[future]
                target[:, future] = (
                    plan[:, ticks] * (1 - blend) + plan[:, ticks + 1] * blend
                )
            elif update is not None:
                if controller is not None or not isinstance(task, tuple):
                    raise ValueError("Only one command source is supported")
                delay, refs = update
                if (
                    delay < 0
                    or refs.shape != (n - i - delay, 22)
                    or not np.isfinite(refs).all()
                ):
                    raise ValueError("Incorrect number of future hand setpoints")
                controls[i + delay :, :22] = refs
        q[i] = d.qpos
        if (
            controller is not None
            and i >= SETTLE + PERIOD
            and (i - SETTLE) % PERIOD == 0
            and i <= n - HOLD
        ):
            movement = controller.sense(i, q[:i], i == n - HOLD)
            controls[i : i + len(movement), :22] = movement
        desired[RBT] = target[2, i, RBT]
        mj.mj_mulM(m, d, inertia, desired)
        raw = (
            (target[0, i, RBT] - d.qpos[RBT]) * kp
            + (target[1, i, RBT] - d.qvel[RBT]) * kd
            + d.qfrc_bias[RBT]
            + inertia[RBT]
        )
        controls[i, 22:] = np.clip(raw, -limit, limit)
        over += abs(raw) > limit + 1e-9
        d.ctrl[:] = controls[i]
        mj.mj_step(m, d)
        if monitor is not None:
            monitor(i, d)
        pose[i, :3] = d.xpos[h]
        pose[i, 3:] = d.xquat[h]
        vel[i] = d.qvel
        tau[i] = d.qfrc_actuator[:58]
        if log and (np.any(d.xfrc_applied) or np.any(d.qfrc_applied)):
            raise RuntimeError("Unexpected force")
        for j, c in enumerate(d.contact):
            a, b = body[c.geom1], body[c.geom2]
            if obj[a] < 0:
                a, b = b, a
            if obj[a] < 0:
                both = h <= a < last and h <= b < last
                kind = 0 if both else 3
            elif obj[b] >= 0:
                kind = 2
            elif h <= b < last:
                kind = 1
                z = obj[a]
                touch[i, z, 0] = 1
                if c.efc_address >= 0:
                    mj.mj_contactForce(m, d, j, force)
                    touch[i, z, 1] += force[0]
                    load[i, z, membership[b]] += force[0]
            else:
                kind = 3
            depth[i, kind] = max(depth[i, kind], -c.dist)
    assert np.isfinite(controls).all()
    mj.mj_fwdPosition(m, d)
    q[-1] = d.qpos
    pose[-1, :3] = d.xpos[h]
    pose[-1, 3:] = d.xquat[h]
    if any(w.number for w in d.warning) or not np.isfinite(q).all():
        raise RuntimeError("unstable rollout")
    return {
        "qpos": q,
        "qvel": vel,
        "palm": pose,
        # Passive table coordinates, when present, follow the three free bodies.
        "local": relative(q[:, : 58 + 7 * len(ids)], pose),
        "normal_n": load,
        "contact": touch[:, :, 0].astype(bool),
        "penetration_m": depth,
        "torque_nm": tau,
        "ctrl": controls,
        "plan": plan,
        "clip_count": over,
        "dt": m.opt.timestep,
    }


def evaluate(m, task, d, a):
    q, rel, vel = d["qpos"], d["local"], d["qvel"]
    step = round(0.001 / m.opt.timestep)
    t = len(vel) // step
    final = slice(-500 * step, None)
    palm = d["palm"]
    grip = d["normal_n"].sum(2) > 0.005
    loads = grip[final].mean(0)
    spans = (
        np.linalg.norm(
            np.ptp(rel[final, 22:].reshape(-1, len(loads), 7)[:, :, :3], axis=0), axis=1
        )
        * 1e3
    )
    ratios = np.max(abs(vel[:, :58]), 0) / limits(m)
    arm = vel[:, AR]
    tau = d["torque_nm"][:, AR]
    native = q[:, RBT]
    extra = np.maximum(m.jnt_range[RBT, 0] - native, native - m.jnt_range[RBT, 1])
    metric = np.maximum(0, np.diff(q[:, AR], axis=0) * tau)
    shift = np.linalg.norm(palm[:, :3] - palm[0, :3], axis=1)
    contact = float(d["penetration_m"][:, 3].max() * 1e3)
    peak = np.max(d["penetration_m"], axis=0) * 1e3
    speed = np.max(np.abs(arm), axis=0)
    saturated = bool(np.any(d["clip_count"] > 0))
    err = np.max(np.abs(d["plan"][0][:, AR] - q[::step, AR]), axis=0)
    r = {
        "task": task,
        "robot_revision": REVISION,
        "model_mujoco": mj.__version__,
        "supported_pelvis": True,
        "actuators": m.nu,
        "total_mass_kg": float(m.body_subtreemass[m.body("LINK_BASE").id]),
        "gravity": m.opt.gravity.tolist(),
        "mount_length_mm": EXTENSION * 1000,
        "adapter_mass_kg": ADAPTER_MASS,
        "hand_mass_kg": float(m.body_subtreemass[m.body(PALM).id]),
        "duration_ms": t,
        "physics_hz": step * 1000,
        "hand_hz": 500,
        "robot_hz": step * 1000,
        "arm_joints": list(RIGHT),
        "arm_torque_peak_nm": abs(tau).max(0).tolist(),
        "arm_speed_peak_rad_s": speed.tolist(),
        "peak_speed_ratio": float(ratios.max()),
        "arm_range_rad": np.ptp(q[:, AR], axis=0).tolist(),
        "arm_tracking_error_rad": err.tolist(),
        "arm_positive_work_j": float(metric.sum()),
        "arm_saturation": saturated,
        "native_limit_error_rad": float(max(0.0, extra.max())),
        "arm_travel_mm": float(
            np.linalg.norm(np.diff(palm[:, :3], axis=0), axis=1).sum() * 1000
        ),
        "palm_displacement_mm": float(shift.max() * 1000),
        "palm_height_change_mm": float(np.ptp(palm[:, 2]) * 1000),
        "self_hand_object_between_other_overlap_mm": peak.tolist(),
        "initial_overlap_mm": float(d["penetration_m"][0].max() * 1e3),
        "held_final500": loads.tolist(),
        "palm_relative_span_mm": spans.tolist(),
    }
    violations = check_commands([m.joint(j).name for j in HAND], d["ctrl"][:, :22], rel)
    r["hand_command_violations"] = violations
    ok = bool(
        violations == 0
        and (ratios <= 1.0).all()
        and not saturated
        and extra.max() < 1e-5
        and contact < 0.05
        and peak[0] < 1.5
        and peak[1] < 1.5
        and r["initial_overlap_mm"] < 1e-4
    )
    hold = bool(loads.min() > 0.95 and spans.max() < 2.0)
    target = False
    if task == "toss":
        from trick_eval import toss

        data = {
            "qpos": np.c_[q[:, :22], q[:, 58:]],
            "qvel": np.c_[vel[:, :22], vel[:, 58:]],
            "com_m": q[:, None, 58:61],
            "normal_n": d["normal_n"],
            "contact": d["contact"],
            "gravity": m.opt.gravity.copy(),
        }
        # Measure flight about the world vertical, after mapping +Z to the
        # +X axis used by the stand-alone trick analysis. Angular rates are local.
        rot = Rotation.from_euler("y", np.pi / 2)
        data["com_m"] = rot.apply(q[:, 58:61])[:, None, :]
        data["gravity"] = rot.apply(m.opt.gravity)
        data["qpos"][:, 25:] = (
            rot * Rotation.from_quat(q[:, 61:], scalar_first=True)
        ).as_quat(scalar_first=True)
        obs = toss(data, "toss")
        target = obs["motion_passed"]
        if "air_ms" in obs:
            ix, j = obs["air_start_ms"], obs["air_end_ms"]
            obs["hand_rise_in_flight_mm"] = float(1000 * (palm[j, 2] - palm[ix, 2]))
            obs["hand_shift_in_flight_mm"] = float(
                1000 * np.linalg.norm(palm[j, :3] - palm[ix, :3])
            )
        r["toss"] = obs
    elif task in ("apple", "ball"):
        turns, pole = orientation(rel, a["settle"])
        r.update(
            turns=float(turns[-1]),
            pole_cos=float(np.min(pole[a["settle"] :])),
            last500_angle_range_deg=float(np.ptp(turns[final]) * 360.0),
        )
        target = abs(turns[-1] - 2.0) < 0.1 and abs(pole[final]).min() > 0.9
    elif task == "pen":
        _, _, phi, radius = components(rel)
        angle = np.unwrap(phi) / (2 * np.pi)
        ticks = SETTLE + np.arange(1, a["goal"] + 1) * PERIOD
        valid = np.abs(angle[ticks] - angle[0] - np.arange(1, len(ticks) + 1)) < 0.125
        r.update(
            valid_turns=int(np.cumprod(valid).sum()),
            turns=float(angle[-1] - angle[0]),
            min_projection=float(radius.min()),
            last500_angle_range_deg=float(np.ptp(angle[final]) * 360),
        )
        target = bool(
            valid.all()
            and abs(r["turns"] - a["goal"]) < 0.06
            and radius.min() > 0.08
            and r["last500_angle_range_deg"] < 7
        )
    elif task == "walk":
        from trick_eval import walk

        report = walk({"qpos": rel, "normal_n": d["normal_n"]})
        r["walk"] = report
        target = report["motion_passed"]
    elif task == "poker":
        from poker_sight import window

        world = np.c_[q[:, HAND], q[:, 58:]]
        R = Rotation.from_quat(palm[0, 3:], scalar_first=True).as_matrix()
        audience = {
            **a,
            "R": R @ a["R"],
            "c": R @ a["c"] + 1000 * palm[0, :3],
            "eye": AUDIENCE,
        }
        margin, depth = occlusion(world, AUDIENCE, a["size"])
        radius, margin0, _corner, _tick, _next_mm = window(
            audience, world[650 * step :], limit=500
        )
        miss = np.flatnonzero((margin <= 0.0) | (depth < 0.0))
        r.update(
            fixed_eye_m=AUDIENCE.tolist(),
            eye_square_mm=radius,
            eye_margin_mm=margin0,
            fully_hidden_from_ms=(int(miss[-1]) + 1) / step if len(miss) else 0,
        )
        d.update(audience_margin_mm=margin, behind_mm=depth)
        normal = axis(rel[:, 25:29])
        shown = axis(rel[:, 32:36])
        ang = np.degrees(np.arccos(np.clip((normal * shown).sum(1), -1.0, 1.0)))
        d.update(separation_deg=ang)
        vr = d["normal_n"] > 0.005
        contact = vr[final].mean(0)
        old, new = np.flatnonzero(vr[:, 0, 2]), np.flatnonzero(vr[:, 1, 2])
        occl = margin[step * 650 :].min()
        behind = depth[step * 650 :].min()
        r.update(
            angle_deg=float(ang[-1]),
            min_outline_mm=float(occl),
            min_depth_mm=float(behind),
            sat_overlap_mm=float(max(0.0, -sat(rel, a["size"]).min())),
            index_transfer_ok=bool(len(old) and len(new) and max(old) < min(new)),
            grip_last500=contact.tolist(),
        )
        target = bool(
            r["index_transfer_ok"]
            and radius >= 50
            and occl > 0
            and behind > 0
            and r["sat_overlap_mm"] < 0.24
            and ang[final].min() > 80
            and ang[final].max() < 105
            and contact[[0, 0, 1, 1], [1, 3, 1, 2]].min() > 0.9
        )
    r.update(
        physical_limits_ok=ok,
        hold_passed=hold,
        motion_passed=bool(target),
        passed=bool(ok and hold and target),
    )
    return r


def trial(task, scale=1.0, n=10, gain=1.0, path=None, initial_angles=None):
    m = build(task, False, dual=False)
    q0, u, a = clip(task, n, path)
    ticks = round(len(u) * m.opt.timestep * 1000)
    plan = sample_plan(m, task, ticks, scale, initial_angles)
    data = simulate(m, task, q0, u, plan, gain)
    return evaluate(m, task, data, a), data


def display(r):
    keys = [
        "arm_torque_peak_nm",
        "arm_speed_peak_rad_s",
        "native_limit_error_rad",
        "peak_speed_ratio",
        "arm_saturation",
        "palm_displacement_mm",
        "self_hand_object_between_other_overlap_mm",
        "palm_relative_span_mm",
        "held_final500",
        "turns",
        "valid_turns",
        "angle_deg",
        "min_outline_mm",
        "min_depth_mm",
        "sat_overlap_mm",
        "index_transfer_ok",
    ]
    print(
        r["task"],
        r["passed"],
        r["physical_limits_ok"],
        r["motion_passed"],
        r["hold_passed"],
    )
    print(
        {
            k: np.round(r[k], 4).tolist() if not isinstance(r[k], bool) else r[k]
            for k in keys
            if k in r
        }
    )
    if "toss" in r:
        print(r["toss"])
    if "walk" in r:
        print("walk", [j["passed"] for j in r["walk"]["transfer"]])
    print(flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=TASKS[1:], nargs="+")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--gain", type=float, default=1.0)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--path", type=Path)
    o = ap.parse_args()
    for key in o.task:
        r, d = trial(key, o.scale, o.n, o.gain, o.path)
        display(r)
        CACHE.mkdir(exist_ok=True, parents=True)
        np.savez_compressed(CACHE / (key + "_trial.npz"), **d)
        (CACHE / (key + "_trial.json")).write_text(json.dumps(r, indent=2) + "\n")
