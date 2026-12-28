"""Free-object dynamics for two Wave hands on one pelvis-supported T800.

Only robot encoders and optical decisions affect commanded motion. A single
fixed-coordinate model integrates 73 actuators, both hands and the free prop.
Two 22-channel position blocks precede 29 original T800 torque channels.
"""

import hashlib
import json
from collections import Counter
from typing import NamedTuple
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from demo import check_commands
from hand import LEFT_URDF, URDF
from magic_coin import MASS, token
from magic_model import OUT, compile_xml
from mujoco.rollout import Rollout
from scipy.spatial.transform import Rotation
from t800_dual import LH, NATIVE, NQ, PALMS, RH, validate
from t800_model import assemble, source
from t800_trial import gains
from wrist_sensor import LEFT_RIG, RIG

SIDES = ("right", "left")
HANDS = (RH, LH)
RANGES = (slice(0, 22), slice(22, 44))
MIRROR = np.diag([1.0, -1.0, 1.0])
SIGNS = np.r_[1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0]
NATIVE_GAIN = np.r_[:20, 27:36]


def model(
    visual=False,
    *,
    dt=0.000125,
    mu=0.75,
    mass=MASS,
    bevel=0.48,
    torsion=0.0007,
    ref=0.00068,
    damping=1.9,
    cameras=True,
):
    root = assemble("empty", visual, dual=True, wrists=cameras)
    root.find("option").attrib.update(
        timestep=str(dt), impratio="14", iterations="50", integrator="implicit"
    )
    token(
        root,
        mass=mass,
        mu=mu,
        torsion=torsion,
        ref=ref,
        damping=damping,
        priority=1,
        bevel=bevel,
    )
    m = validate(compile_xml(root))
    assert m.nq == NQ + 7 and m.nv == NQ + 6
    return m


def velocity_limits(m):
    speeds = {
        j.get("name"): float(j.find("limit").get("velocity"))
        for model in [source(), ET.parse(LEFT_URDF), ET.parse(URDF)]
        for j in model.findall("joint")
        if j.find("limit") is not None
    }
    return np.array([speeds[m.joint(j).name] for j in range(NQ)])


def motion(p):
    vel = np.gradient(p, axis=0) * 1000.0
    return np.stack([p, vel, np.gradient(vel, axis=0) * 1000.0])


def local(q, palm):
    rotation = Rotation.from_quat(palm[:, 3:], scalar_first=True).inv()
    xyz = rotation.apply(q[:, NQ : NQ + 3] - palm[:, :3])
    quat = (rotation * Rotation.from_quat(q[:, NQ + 3 :], scalar_first=True)).as_quat(
        scalar_first=True
    )
    return np.c_[xyz, quat]


def poses(m, robot, *, side, xyz, basis):
    d = mj.MjData(m)
    d.qpos[:NQ] = robot
    mj.mj_kinematics(m, d)
    h = d.body(PALMS[side])
    A = h.xmat.reshape(3, 3)
    d.qpos[NQ:] = np.r_[
        h.xpos + A @ xyz, Rotation.from_matrix(A @ basis).as_quat(scalar_first=True)
    ]
    mj.mj_forward(m, d)
    return d


def groups(m):
    owner = np.full(m.nbody, -1, int)
    digit = np.zeros(m.nbody, int)
    for k, side in enumerate(SIDES):
        h = m.body(PALMS[side]).id
        for i in range(h, m.nbody):
            if i == h or owner[m.body_parentid[i]] == k:
                owner[i] = k
                for j, key in enumerate(
                    ("thumb", "index", "middle", "ring", "pinky"), 1
                ):
                    if key in m.body(i).name:
                        digit[i] = j
    return owner, digit


class FingerOffset(NamedTuple):
    """One future control interval of incremental donor finger commands."""

    delay: int
    duration: int
    delta: np.ndarray


class Amendment(NamedTuple):
    """Replace only references that have not yet been sent to the servos."""

    delay: int
    commands: np.ndarray
    arm: np.ndarray


def simulate(m, d, plan, fingers, *, guard=None, objects=None):
    """The controller may replace only future robot setpoints."""
    kp, kd = (a[NATIVE_GAIN] for a in gains())
    limits = m.actuator_forcerange[44:, 1]
    n = len(fingers)
    per_ms = round(0.001 / m.opt.timestep)
    assert fingers.shape == (n, 44) and plan.shape == (3, n // per_ms + 1, NQ)
    assert n % per_ms == 0 and np.all(d.qvel == 0.0)
    clock = np.arange(n) / per_ms
    i = clock.astype(int)
    w = (clock - i)[:, None]
    targets = plan[:, :, NATIVE]
    target = targets[:, i] * (1 - w) + targets[:, i + 1] * w
    q = np.empty((n + 1, m.nq))
    v = np.empty((n, m.nv))
    u = np.empty((n, m.nu))
    u[:, :44] = fingers
    tau = np.empty((n, NQ))
    palm = np.empty((n + 1, 2, 7))
    load = np.zeros((n, 2, 6))
    depth = np.zeros((n, 4))
    hits = Counter()
    hands = [m.body(PALMS[k]).id for k in SIDES]
    owner, digit = groups(m)
    if objects is None:
        prop = m.body("token").id
    else:
        # Right-hand benchmarks distinguish individual objects, hand self
        # contact and prop-prop contact. Never attribute a left contact to R.
        prop = -1
        ids = np.full(m.nbody, -1, int)
        for j, name in enumerate(objects):
            ids[m.body(name).id] = j
        load = np.zeros((n, len(objects), 6))
    body = m.geom_bodyid
    accel = np.zeros(m.nv)
    feed = np.zeros_like(accel)
    force = np.zeros(6)
    clipped = 0
    guard = guard or {}
    for k in range(n):
        q[k] = d.qpos
        if k in guard:
            update = guard[k](d.qpos.copy())
            if isinstance(update, FingerOffset):
                cut = k + update.delay
                if (
                    update.delay <= 0
                    or update.duration <= 0
                    or cut + update.duration > n
                    or update.delta.shape != (9,)
                    or not np.isfinite(update.delta).all()
                ):
                    raise ValueError("Invalid donor finger adjustment")
                u[cut : cut + update.duration, :9] += update.delta
            elif update is not None:
                if isinstance(update, Amendment):
                    delay, revised, path = update
                    cut = k + delay
                    if cut % per_ms or delay <= 0 or path.shape != plan.shape:
                        raise ValueError(
                            "Expected a future arm reference at a whole millisecond"
                        )
                    # Require continuity where the new trajectory is spliced.
                    until = cut // per_ms + 1
                    np.testing.assert_array_equal(plan[:, :until], path[:, :until])
                    if not np.all(np.isfinite(path)):
                        raise ValueError("Invalid servo targets")
                    plan = path
                    U = path[:, :, NATIVE]
                    j = i[cut:]
                    target[:, cut:] = U[:, j] * (1 - w[cut:]) + U[:, j + 1] * w[cut:]
                else:
                    delay, revised = update
                if (
                    delay <= 0
                    or revised.shape != (n - k - delay, 44)
                    or not np.isfinite(revised).all()
                ):
                    raise ValueError("Invalid future bimanual setpoints")
                u[k + delay :, :44] = revised
        accel[NATIVE] = target[2, k]
        mj.mj_mulM(m, d, feed, accel)
        raw = (
            (target[0, k] - d.qpos[NATIVE]) * kp
            + (target[1, k] - d.qvel[NATIVE]) * kd
            + d.qfrc_bias[NATIVE]
            + feed[NATIVE]
        )
        u[k, 44:] = np.clip(raw, -limits, limits)
        clipped += int(np.count_nonzero(abs(raw) > limits + 1e-9))
        d.ctrl[:] = u[k]
        mj.mj_step(m, d)
        v[k] = d.qvel
        tau[k] = d.qfrc_actuator[:NQ]
        palm[k, :, :3] = d.xpos[hands]
        palm[k, :, 3:] = d.xquat[hands]
        if np.any(d.xfrc_applied) or np.any(d.qfrc_applied):
            raise RuntimeError("Unexpected applied forces")
        for j, c in enumerate(d.contact):
            a, b = body[c.geom1], body[c.geom2]
            if objects is not None:
                if ids[a] < 0:
                    a, b = b, a
                if ids[a] < 0:
                    group = 0 if owner[a] == owner[b] == 0 else 3
                elif ids[b] >= 0:
                    group = 2
                elif owner[b] == 0:
                    group = 1
                    if c.efc_address >= 0:
                        mj.mj_contactForce(m, d, j, force)
                        load[k, ids[a], digit[b]] += force[0]
                else:
                    group = 3
                if group == 3:
                    hits[" / ".join(sorted([m.body(a).name, m.body(b).name]))] += 1
                depth[k, group] = max(depth[k, group], -c.dist)
                continue
            if b == prop:
                a, b = b, a
            which = owner[b]
            if a == prop and which >= 0:
                group = which
                if c.efc_address >= 0:
                    mj.mj_contactForce(m, d, j, force)
                    load[k, which, digit[b]] += force[0]
            else:
                group = 2 if owner[a] >= 0 and which >= 0 else 3
                hits[" / ".join(sorted([m.body(a).name, m.body(b).name]))] += 1
            depth[k, group] = max(depth[k, group], -c.dist)
    q[-1] = d.qpos
    mj.mj_kinematics(m, d)
    palm[-1, :, :3] = d.xpos[hands]
    palm[-1, :, 3:] = d.xquat[hands]
    if not np.isfinite(q).all() or any(x.number for x in d.warning):
        raise RuntimeError("Unstable dual-hand trial")
    return {
        "qpos": q,
        "qvel": v,
        "ctrl": u,
        "torque_nm": tau,
        "loads": load,
        "palm": palm,
        "overlap_m": depth,
        "clip_count": clipped,
        "other_contacts": dict(hits),
        "dt": m.opt.timestep,
    }


def physical(m, r, *, groups=("right_coin", "left_coin", "hands", "other")):
    q = r["qpos"]
    u = r["ctrl"]
    v = r["qvel"][:, :NQ]
    maxv = np.max(abs(v), axis=0) / velocity_limits(m)
    worst = np.argmax(maxv)
    excess = float(
        max(
            0.0,
            np.maximum(
                q[:, :NQ] - m.jnt_range[:NQ, 1], m.jnt_range[:NQ, 0] - q[:, :NQ]
            ).max(),
        )
    )
    errors = {}
    for side, h, g in zip(SIDES, HANDS, RANGES, strict=True):
        errors[side] = check_commands([m.joint(i).name for i in h], u[:, g], q[:, h])
    work = np.sum(abs(r["torque_nm"] * v), axis=0) * m.opt.timestep
    peak = np.max(abs(r["torque_nm"]), axis=0)
    lim = m.actuator_forcerange[:, 1][np.argsort(m.actuator_trnid[:, 0])]
    ok = (
        not any(errors.values())
        and maxv.max() < 1.0
        and excess < 1e-5
        and not r["clip_count"]
        and (peak <= lim + 1e-9).all()
    )
    return {
        "actuator_checks": bool(ok),
        "speed_fraction": float(maxv[worst]),
        "fastest_joint": m.joint(worst).name,
        "joint_limit_excess_rad": excess,
        "soft_limit_errors": errors,
        "torque_clips": r["clip_count"],
        "peak_torque_nm": peak.tolist(),
        "wrist_torque_nm": peak[[18, 19, 47, 48]].tolist(),
        "hand_work_j": {
            k: float(work[v].sum()) for k, v in zip(SIDES, HANDS, strict=True)
        },
        "arm_work_j": float(work[np.r_[13:20, 42:49]].sum()),
        "other_contacts": r["other_contacts"],
        "peak_overlap_mm": dict(
            zip(
                groups,
                (r["overlap_m"].max(0) * 1e3).tolist(),
                strict=True,
            )
        ),
        "gravity_m_s2": m.opt.gravity.tolist(),
        "steps": len(v),
        "time_s": len(v) * m.opt.timestep,
        "step_us": m.opt.timestep * 1e6,
        "actuators": m.nu,
        "hand_actuators": [22, 22],
        "equality_constraints": m.neq,
        "added_sensor_g": float(
            sum(
                m.body(x).mass[0]
                for x in (RIG, LEFT_RIG)
                if mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, x) >= 0
            )
            * 1e3
        ),
        "control_sha256": hashlib.sha256(u.tobytes()).hexdigest(),
        "state_sha256": hashlib.sha256(q.tobytes()).hexdigest(),
    }


def prove(m, q, u):
    assert m.nsensor == m.neq == 0 and m.nu == 73
    with Rollout() as runner:
        states, _ = runner.rollout(m, mj.MjData(m), np.r_[0.0, q[0], np.zeros(m.nv)], u)
    np.testing.assert_array_equal(states[0, :, 1 : m.nq + 1], q[1:])


def archive(name, m, r, stats, extra, check=False):
    report = physical(m, r) | stats
    if not (report["actuator_checks"] and report["passed"]):
        raise ValueError(f"Unverified {name} {report}")
    prove(m, r["qpos"], r["ctrl"])
    path = OUT / (name + ".npz")
    data = {
        k: r[k] for k in ["qpos", "palm", "ctrl", "loads", "dt", "overlap_m"]
    } | extra
    record = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if check:
        assert path.with_suffix(".json").read_text() == record
        with np.load(path) as src:
            assert set(src.files) == set(data)
            for k, v in data.items():
                np.testing.assert_array_equal(src[k], v)
    else:
        OUT.mkdir(exist_ok=True, parents=True)
        temp = path.with_suffix(".part.npz")
        np.savez_compressed(temp, **data)
        temp.replace(path)
        path.with_suffix(".json").write_text(record)
    print(
        name,
        len(r["ctrl"]),
        "steps, 73 actuators and all free-body coordinates verified",
        flush=True,
    )
    return report
