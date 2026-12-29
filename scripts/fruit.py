"""Physical payloads for fixed-wrist in-hand reorientation."""

from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from demo import check_commands, profile
from hand import DT, URDF, wave_xml
from scipy.spatial.transform import Rotation
from shape import apple_points

PROPS = {"ball": (0.034, 0.084), "apple": (0.036, 0.116)}


def specimen(kind, instrument=False, *, as_xml=False):
    root = wave_xml()
    radius, mass = PROPS[kind]
    body = ET.SubElement(
        root.find("worldbody"), "body", name="item", pos=".061 0 .070", quat="1 0 1 0"
    )
    ET.SubElement(body, "freejoint", name="free_item")
    if kind == "apple":
        cloud = apple_points()
        points = np.vstack((cloud[0, 0], cloud[1:-1].reshape(-1, 3), cloud[-1, 0]))
        ET.SubElement(
            root.find("asset"),
            "mesh",
            name="apple_hull",
            inertia="convex",
            vertex=" ".join(f"{x:.9g}" for x in points.ravel()),
        )
        shape = {"type": "mesh", "mesh": "apple_hull", "rgba": ".78 .035 .017 1"}
    else:
        shape = {"type": "sphere", "size": str(radius), "rgba": ".08 .54 .88 1"}
    ET.SubElement(
        body,
        "geom",
        name="skin",
        mass=str(mass),
        priority="1",
        solref=".004 1",
        condim="6",
        friction=".78 .0008 .00015",
        **shape,
    )
    if instrument:
        sensors = ET.SubElement(root, "sensor")
        ET.SubElement(
            sensors, "contact", name="depth", data="dist", reduce="mindist", num="1"
        )
        ET.SubElement(
            sensors, "contact", name="peak", data="force", reduce="maxforce", num="1"
        )
        ET.SubElement(
            sensors,
            "contact",
            name="load",
            data="force",
            reduce="maxforce",
            num="1",
            geom1="skin",
        )
        if instrument == "effort":
            # Training-only readouts. Unit joint gears make these the applied motor torques.
            for motor in root.find("actuator"):
                ET.SubElement(sensors, "actuatorfrc", actuator=motor.get("name"))
        if instrument == "fingers":
            for digit in (
                "thumb_CMC_VL",
                "index_MCP_VL",
                "middle_MCP_VL",
                "ring_MCP_VL",
                "pinky_MC",
            ):
                ET.SubElement(
                    sensors,
                    "contact",
                    name=digit,
                    data="force",
                    reduce="maxforce",
                    num="1",
                    geom1="skin",
                    subtree2="right_" + digit,
                )
    if as_xml:
        return root
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


PERIOD = 420
START = np.array([0.058, -0.003, 0.072])
init = np.array(
    [
        1.1,
        -0.20,
        0.25,
        -0.1,
        0.40,
        0.55,
        -0.06,
        0.90,
        0.50,
        0.55,
        0,
        0.90,
        0.50,
        0.55,
        0.04,
        0.90,
        0.50,
        0.04,
        0.55,
        0.13,
        0.90,
        0.50,
    ]
)
base = np.array(
    [
        1.34,
        -0.16,
        0.33,
        -0.08,
        0.73,
        0.76,
        -0.025,
        1.13,
        0.52,
        0.76,
        0.00,
        1.10,
        0.48,
        0.73,
        0.02,
        1.07,
        0.48,
        0.065,
        0.86,
        0.095,
        1.21,
        0.65,
    ]
)


def line(a, b, n):
    t = (np.arange(n) // 2 * 2 + 2)[:, None] / n
    return a + (b - a) * (0.5 - 0.5 * np.cos(np.pi * t))


pre = np.vstack(
    (np.tile(init, (80, 1)), line(init, base, 270), np.tile(base, (250, 1)))
)

low = np.array(
    [
        0.70,
        -0.295,
        -0.07,
        -0.27,
        0.02,
        0.27,
        -0.22,
        0.36,
        0.05,
        0.26,
        -0.22,
        0.36,
        0.05,
        0.24,
        -0.035,
        0.36,
        0.05,
        0.012,
        0.24,
        -0.035,
        0.35,
        0.05,
    ]
)
high = np.array(
    [
        1.62,
        0.17,
        0.91,
        0.26,
        1.18,
        1.24,
        0.11,
        1.55,
        1.08,
        1.24,
        0.2,
        1.55,
        1.08,
        1.24,
        0.23,
        1.55,
        1.08,
        0.23,
        1.30,
        0.27,
        1.57,
        1.08,
    ]
)
scales = np.array(
    [
        0.14,
        0.124,
        0.18,
        0.107,
        0.22,
        0.18,
        0.108,
        0.23,
        0.177,
        0.18,
        0.104,
        0.23,
        0.177,
        0.18,
        0.103,
        0.23,
        0.177,
        0.064,
        0.19,
        0.105,
        0.23,
        0.177,
    ]
)


def gen(p, T=PERIOD, *, posture=base):
    phase = (np.arange(T // 2) * 2 + 2) * 2 * np.pi / T
    basis = np.column_stack((np.sin(phase), 1.0 - np.cos(phase)))
    u = (basis @ p.reshape(-1, 2, 22)) * scales + posture
    return np.clip(u, low, high).repeat(2, axis=1)


FINGER_DOF = {
    "thumb": slice(0, 5),
    "index": slice(5, 9),
    "middle": slice(9, 13),
    "ring": slice(13, 17),
    "pinky": slice(17, 22),
}


def simplify(kind, ctrl, settings):
    """Move two fingers aside once, then use only the three remaining periodic drives."""
    end = len(ctrl) - 860
    rest = np.asarray(settings["index"])
    ctrl[80:350, 5:9] = line(init[5:9], rest, 270)
    ctrl[350:, 5:9] = rest
    if kind == "apple":
        start = 600 + settings["release_ms"]
        ready = np.asarray(settings["thumb"])
        close = settings["return_ms"]
        ctrl[start : start + 148, :5] = line(ctrl[start - 1, :5], ready, 148)
        ctrl[start + 148 : end - close, :5] = ready
        ctrl[end - close : end, :5] = line(ready, base[:5], close)
    else:
        support = np.asarray(settings["ring"])
        ctrl[600:764, 13:17] = line(base[13:17], support, 164)
        ctrl[764 : end - 160, 13:17] = support
        ctrl[end - 160 : end, 13:17] = line(support, base[13:17], 160)


def motion_args(config):
    """Parse one of the saved periodic motion profiles."""
    if config is None:
        return {}
    if "index" in config:
        return {"simple": config}
    args = {
        "coefficients": np.asarray(config["coefficients"]),
        "cycles": config.get("cycles"),
    }
    if "offset" in config:
        args["offset"] = np.asarray(config["offset"])
    if "grip" in config:
        args["grip"] = np.asarray(config["grip"])
    return args


RAMP = 160


def periodic_digits(ctrl):
    """Use complete interior cycles so that a one-time reposition is not labeled periodic."""
    mid = ctrl[len(pre) + PERIOD : -860 - PERIOD]
    return [
        name
        for name, sl in FINGER_DOF.items()
        if np.ptp(mid[:, sl], axis=0).max() > 1.0e-9
    ]


def commands(
    kind, cycles=None, coefficients=None, *, simple=None, grip=None, offset=None
):
    motion = profile(kind) if simple is None else simple
    if cycles is None:
        cycles = motion["cycles"]
    if coefficients is None:
        coefficients = np.array(motion["coefficients"])
    posture = base if grip is None else np.asarray(grip)
    if posture.shape != (22,) or not np.isfinite(posture).all():
        raise ValueError("Grip needs 22 finite joint targets")
    if grip is not None and simple is not None:
        raise ValueError("Choose one grip program")
    opening = (
        pre
        if grip is None
        else np.vstack(
            (
                np.tile(init, (80, 1)),
                line(init, posture, 270),
                np.tile(posture, (250, 1)),
            )
        )
    )
    if offset is not None:
        # A shared envelope lets *any* joint change its rest pose once without
        # requiring it to oscillate. No per-digit rules or minimum count.
        if (
            simple is not None
            or cycles < 3
            or np.shape(offset) != (22,)
            or not np.isfinite(offset).all()
        ):
            raise ValueError(
                "A free rest pose requires 22 finite offsets and at least three cycles"
            )
        phase = (np.arange(PERIOD // 2) * 2 + 2) * 2 * np.pi / PERIOD
        basis = np.column_stack((np.sin(phase), 1.0 - np.cos(phase)))
        amplitude = basis @ np.asarray(coefficients).reshape(2, 22) * scales
        movement = np.tile(amplitude, (cycles, 1))
        bias = np.tile(offset, (len(movement), 1))
        bias[: RAMP // 2] = line(np.zeros(22), offset, RAMP)[::2]
        bias[-RAMP // 2 :] = line(offset, np.zeros(22), RAMP)[::2]
        u = np.clip(movement + posture + bias, low, high).repeat(2, axis=0)
        return np.vstack([opening, u, np.tile(posture, (860, 1))])
    cycle = gen(coefficients, posture=posture)[0]
    ctrl = np.vstack((opening, np.tile(cycle, (cycles, 1)), np.tile(posture, (860, 1))))
    if simple is not None:
        simplify(kind, ctrl, simple)
    return ctrl


def orientation(q, settle):
    # Track a material direction. The pole stays close to world up (+X).
    rot = Rotation.from_quat(q[:, 25:29], scalar_first=True)
    ref = rot.apply([0, 1, 0])
    angle = np.unwrap(np.arctan2(ref[:, 2], ref[:, 1]))
    return (angle - angle[settle]) / (2 * np.pi), rot.apply([0, 0, 1])[:, 0]


def initial_pose(m, delta=None, rotation=None):
    d = mj.MjData(m)
    d.qpos[:22] = init
    d.qpos[22:25] = START
    if delta is not None:
        d.qpos[22:25] += delta
    if rotation is not None:
        initial = Rotation.from_quat(d.qpos[25:29], scalar_first=True)
        d.qpos[25:29] = (Rotation.from_rotvec(rotation) * initial).as_quat(
            scalar_first=True
        )
    return d


def play(
    kind,
    *,
    m=None,
    cycles=None,
    delta=None,
    rotation=None,
    coefficients=None,
    camera_seed=None,
    simple=None,
    grip=None,
    offset=None,
    freeze=(),
    before_grip=False,
):
    if m is None:
        m = specimen(kind)
    if (
        m.nv != 28
        or m.neq
        or m.nsensor
        or m.nu != 22
        or not np.array_equal(m.actuator_trnid[:, 0], np.arange(22))
    ):
        raise ValueError("An unconstrained prop and 22 direct hand drives are required")
    d = initial_pose(m, delta, rotation)
    if camera_seed is not None:
        from apple_camera import DELAY_MS, FRAME_MS, MAX_CYCLES, Brake, TopCamera

        if kind != "apple":
            raise ValueError("Optical braking is calibrated for the apple")
        cycles = MAX_CYCLES
        eye, brake = TopCamera(m, camera_seed), Brake()
        braking = False
    ctrl = commands(kind, cycles, coefficients, simple=simple, grip=grip, offset=offset)
    posture = ctrl[-1].copy()
    if freeze:
        if camera_seed is not None:
            raise ValueError("Freeze tests require fixed commands")
        start = 0 if before_grip else len(pre)
        for finger in freeze:
            sl = FINGER_DOF[finger]
            ctrl[start:, sl] = ctrl[max(0, start - 1), sl]
    n = len(ctrl)
    q = np.empty((n + 1, m.nq))
    v = np.empty((n, m.nv))
    q[0] = d.qpos
    skin = m.geom("skin").id
    digits = ["hand", "thumb", "index", "middle", "ring", "pinky"]
    groups = [
        digits.index(m.body(b).name.split("_")[1])
        if m.body(b).name.startswith("right_")
        else -1
        for b in m.geom_bodyid
    ]
    counts = np.zeros((n, 6), dtype=np.int32)
    loads = np.zeros((n, 6))
    torque = np.empty((n, 22))
    depth = np.zeros(n)
    self_depth = np.zeros(n)
    for i in range(n):
        if i >= n:
            break
        if camera_seed is not None and not braking and len(pre) <= i < n - 860:
            since = i - len(pre)
            if since >= DELAY_MS and since % FRAME_MS == 0:
                stamp = i - DELAY_MS
                brake.read(stamp, eye.capture(q[stamp]))
            if since % PERIOD == 0:
                gain = brake.gain(i, since // PERIOD)
                if gain == 0.0:
                    braking = True
                    n = i + 860
                    ctrl[i:n] = posture
                    if offset is not None:
                        ctrl[i : i + RAMP] = line(ctrl[i - 1], posture, RAMP)
                    if simple is not None:
                        ctrl[i:n, 5:9] = simple["index"]
                        close = simple["return_ms"]
                        ctrl[i : i + close, :5] = line(ctrl[i - 1, :5], base[:5], close)
                elif gain != 1.0:
                    sl = slice(9, None) if simple is not None else slice(None)
                    centre = posture if offset is None else posture + offset
                    ctrl[i : i + PERIOD, sl] = (
                        centre[sl] + (ctrl[i : i + PERIOD, sl] - centre[sl]) * gain
                    )
        d.ctrl[:] = ctrl[i]
        mj.mj_step(m, d)
        q[i + 1] = d.qpos
        v[i] = d.qvel
        torque[i] = d.qfrc_actuator[:22]
        for c in d.contact:
            if c.efc_address < 0:
                continue
            if skin in c.geom:
                k = groups[c.geom2 if c.geom1 == skin else c.geom1]
                if k < 0:
                    raise RuntimeError("Unexpected external support")
                counts[i, k] += 1
                depth[i] = max(depth[i], -c.dist)
                # Elliptic friction cone. First row is the normal component.
                loads[i, k] += max(0.0, d.efc_force[c.efc_address])
            else:
                self_depth[i] = max(self_depth[i], -c.dist)
    ctrl, q, v = ctrl[:n], q[: n + 1], v[:n]
    loads, counts, depth, self_depth = loads[:n], counts[:n], depth[:n], self_depth[:n]
    if not np.isfinite(q).all() or any(w.number for w in d.warning):
        raise RuntimeError("Invalid physics state")
    r, data = assess(kind, m, ctrl, q, v, torque, counts, loads, depth, self_depth)
    settle, stop = data["settle_steps"], data["stop_steps"]
    active = slice(settle, stop)
    if camera_seed is not None:
        data["camera_px"] = np.array(eye.records)
        data["camera_ms"] = len(pre) + np.arange(len(eye.records)) * FRAME_MS
        data["estimated_turns"] = np.array(brake.estimates)
        r.update(
            policy="top_camera",
            camera_seed=int(camera_seed),
            cycle_gains=brake.gains,
            visible_both=float((data["camera_px"][:, :, 2] > 0).all(1).mean()),
        )
    if grip is not None:
        r["grip_rad"] = np.asarray(grip).tolist()
        f = loads[active, 1:].reshape(-1, PERIOD, 5)
        r["cycles_with_load"] = dict(
            zip(FINGER_DOF, ((f > 0.1).sum(1) > 10).sum(0).tolist())
        )
    if offset is not None:
        r["offset_rad"] = np.asarray(offset).tolist()
    if freeze:
        r.update(
            frozen_targets=list(freeze), freeze_from_ms=0 if before_grip else len(pre)
        )
    from effort import measured

    r["effort"] = measured(data)
    r["periodic_fingers"] = periodic_digits(ctrl) if stop - settle >= 3 * PERIOD else []
    return r, data


def assess(kind, m, ctrl, q, v, torque, counts, loads, depth, self_depth):
    """Use the original two-turn judge on any complete fixed-clock trace."""
    n = len(ctrl)
    digits = ["hand", "thumb", "index", "middle", "ring", "pinky"]
    settle = len(pre)
    stop = n - 860
    active = slice(settle, stop)
    turns, up = orientation(q, settle)
    center = q[:, 22:25]
    touch = loads.sum(1) > 0.01
    names = [m.joint(i).name for i in range(22)]
    limits = {
        j.get("name"): float(j.find("limit").get("velocity"))
        for j in ET.parse(URDF).findall("joint")
        if j.get("type") == "revolute"
    }
    speed = np.array([limits[name] for name in names])
    vel = Rotation.from_quat(q[1:, 25:29], scalar_first=True).apply(v[:, -3:])[:, 0]
    body = m.body("item")
    ranges = np.ptp(center[-500:], axis=0)
    r = {
        "task": kind,
        "policy": "blind",
        "sensors_in_model": m.nsensor,
        "engine": "MuJoCo " + mj.__version__,
        "gravity_m_s2": m.opt.gravity.tolist(),
        "mass_g": float(body.mass[0] * 1e3),
        "com_mm": (1000 * body.ipos).tolist(),
        "inertia_kg_m2": body.inertia.tolist(),
        "duration_s": n * DT,
        "cycles": (stop - settle) // PERIOD,
        "cycle_ms": PERIOD,
        "turns": float(turns[-1]),
        "projected_cycle_degrees": (
            np.diff(turns[settle : stop + 1 : PERIOD]) * 360
        ).tolist(),
        "integrated_spin_turns": float(vel[settle:].sum() * DT / (2 * np.pi)),
        "peak_tilt_deg": float(
            np.rad2deg(np.arccos(np.clip(up[settle:].min(), -1, 1)))
        ),
        "hand_contact_fraction_active": float(touch[active].mean()),
        "digit_contact_fraction_active": float(
            (loads[active, 1:].sum(1) > 0.01).mean()
        ),
        "final_contact_fraction_500ms": float(touch[-500:].mean()),
        "final_center_span_mm_500ms": float(1e3 * np.linalg.norm(ranges)),
        "final_yaw_span_deg_500ms": float(np.ptp(turns[-500:]) * 360),
        "max_center_excursion_mm": float(
            1e3 * np.linalg.norm(center[settle:] - center[settle], axis=1).max()
        ),
        "max_penetration_mm": float(1e3 * depth.max()),
        "max_self_penetration_mm": float(1e3 * self_depth.max()),
        "peak_normal_n": dict(zip(digits, loads.max(0).tolist())),
        "peak_active_normal_n": dict(zip(digits, loads[active].max(0).tolist())),
        "max_joint_speed_ratio": float((abs(v[:, :22]) / speed).max()),
        "command_limit_violations": check_commands(names, ctrl, q),
    }
    r["retained"] = bool(
        r["max_center_excursion_mm"] < 25
        and r["final_contact_fraction_500ms"] > 0.98
        and r["hand_contact_fraction_active"] > 0.96
    )
    r["passed"] = bool(
        r["retained"]
        and abs(r["turns"] - 2) < 0.06
        and r["peak_tilt_deg"] < 30
        and min(r["projected_cycle_degrees"]) > 0
        and r["final_center_span_mm_500ms"] < 1
        and r["final_yaw_span_deg_500ms"] < 2
        and r["max_joint_speed_ratio"] <= 1
        and r["max_penetration_mm"] < 1
        and r["max_self_penetration_mm"] < 1
        and not r["command_limit_violations"]
    )
    data = {
        "qpos": q,
        "qvel": v,
        "torque_nm": torque[:n],
        "ctrl": ctrl,
        "joints": names,
        "turns": turns,
        "contacts": counts,
        "fingers": digits,
        "penetration_m": depth,
        "self_penetration_m": self_depth,
        "normal_n": loads,
        "settle_steps": settle,
        "stop_steps": stop,
        "dt": DT,
        "gravity": m.opt.gravity.copy(),
    }
    return r, data
