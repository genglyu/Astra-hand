"""Run open-loop Wave 01 joint commands. The pen is free after reset."""

import argparse
import ast
import itertools
import json
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from hand import DT, ROOT, URDF, WAVE, axis, model
from scipy.spatial.transform import Rotation

CONE = 0.42
OUT = ROOT / "outputs"


def profile(name):
    return json.loads((ROOT / "controls" / f"{name}.json").read_text())


def charge(m, d):
    # Right hand upright. Pen axis initially tilted 0.18 rad toward the wrist.
    m.opt.gravity[:] = 0, 0, -9.81
    d.qpos[:22] = [
        0.32,
        0,
        0.22,
        0,
        0.32,
        0.18,
        -0.10,
        0.25,
        0.18,
        0.18,
        0.10,
        0.25,
        0.18,
        0.75,
        0.1,
        0.9,
        0.6,
        0.1,
        0.86,
        0.18,
        0.96,
        0.68,
    ]
    d.qpos[22:25] = 0.0005 + 0.06 * np.sin(0.18), 0.02015, 0.0974 + 0.06 * np.cos(0.18)
    d.qpos[25:] = Rotation.from_euler("y", np.pi / 2 + 0.18).as_quat(scalar_first=True)
    base = d.qpos[:22].copy()
    base[6], base[10] = -0.05, 0.05
    cfg = profile("charge")
    idx = [m.joint(n).id for n in cfg["joints"]]
    knots = np.vstack([base[idx], cfg["targets_rad"], cfg["hold_rad"]])
    parts = [np.tile(base, (180, 1))]
    for i, (a, b) in enumerate(itertools.pairwise(knots)):
        n = cfg["brake_ms"] if i == len(knots) - 2 else cfg["interval_ms"]
        t = np.arange(1, n + 1)[:, None] / n
        u = np.tile(base, (n, 1))
        u[:, idx] = a * (1 - t) + b * t
        parts.append(u)
    parts.append(np.tile(parts[-1][-1], (1000, 1)))
    return np.vstack(parts), 180


def flip(m, d):
    # Palm up in the hand's coordinate system (+X up). No initial velocities.
    m.opt.gravity[:] = -9.81, 0, 0
    d.qpos[22:25] = 0.008, 0, 0.180
    d.qpos[[5, 9, 13, 18]] = -0.135
    d.qpos[0] = 0.35
    cfg = profile("flip")
    t = np.arange(1300)
    u = np.tile(d.qpos[:22], (len(t), 1))
    lift = np.clip((t - 155) / 100, 0, 1)
    close = np.clip((t - 310) / 100, 0, 1)
    for j, f in enumerate(cfg["fingers"]):
        k = m.joint(f"right_{f}_MCP_FE").id
        attack = np.clip((t - cfg["start_ms"][j]) / 6, 0, 1)
        release = np.clip((t - cfg["stop_ms"][j]) / 5, 0, 1)
        u[:, k] += attack * (cfg["MCP_FE"][j] + 0.135) * (1 - release)
        u[:, k + 1] = attack * cfg["MCP_AA"][j] * (1 - release)
        u[:, k + 2] = attack * cfg["PIP"][j] * (1 - release)
        u[:, k] += 0.135 * lift + 0.3 * close
        u[:, k + 2] += 0.15 * lift + 1.05 * close
        u[:, k + 3] += 0.045 * lift + 0.495 * close
    return np.vstack([np.tile(d.qpos[:22], (140, 1)), u]), 140


def constants(path):
    # Read the pinned vendor constants without importing Torch or Isaac Lab.
    return {
        node.target.id: ast.literal_eval(node.value)
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.value, (ast.Tuple, ast.List))
    }


def check_commands(names, u, q):
    vendor = WAVE / "W01_firmware_joint_limits"
    soft = constants(vendor / "joint_soft_limits.py")
    tables = constants(vendor / "firmware_lookup_tables.py")
    lo, hi = (
        np.tile(soft["HAND_SOFT_LIMIT_" + k], (len(u), 1)) for k in ("LOWER", "UPPER")
    )
    for j, name in enumerate(names):
        if not name.endswith("_AA"):
            continue
        digit = name.split("_", 1)[1][:-3].upper()
        table = np.asarray(tables[digit + "_SIDE_LOOKUP_TABLE"])
        x = np.degrees(q[:-1, j - 1])
        grid = np.arange(len(table)) - 49
        lo[:, j] = np.maximum(lo[:, j], np.interp(x, grid, table[:, 0]))
        hi[:, j] = np.minimum(hi[:, j], np.interp(x, grid, table[:, 1]))
    return int(np.sum((u < lo - 1e-8) | (u > hi + 1e-8)))


def simulate(
    name,
    m,
    offset_mm=0,
    adaptive=False,
    *,
    controller=None,
    delta=None,
    camera=None,
    replay=None,
    simple=False,
):
    planner = None
    speed_limits = {
        j.get("name"): float(j.find("limit").get("velocity"))
        for j in ET.parse(URDF).findall("joint")
        if j.get("type") == "revolute"
    }
    speed = np.array([speed_limits[m.joint(i).name] for i in range(m.nu)])
    if adaptive:
        from adaptive import Planner

        reference = simulate(name, m)[1] if name == "charge" else None
        planner = Planner(m, name, reference, profile(name), speed, CONE)

    d = mj.MjData(m)
    u, settle = {"charge": charge, "flip": flip}[name](m, d)
    d.qpos[23] += offset_mm * 0.001
    if simple:
        if name != "flip" or adaptive or replay is not None or controller is not None:
            raise ValueError("Reduced toss uses the fixed flip controller")
        j = m.joint("right_middle_MCP_FE").id
        u[settle + 155 :, j : j + 4] = u[settle - 1, j : j + 4]
    if replay is not None:
        if (
            adaptive
            or controller is not None
            or camera
            or offset_mm
            or delta is not None
        ):
            raise ValueError(
                "Fixed playback uses only the recorded initial pose and drive targets"
            )
        initial_pose, targets = replay
        if targets.shape != u.shape:
            raise ValueError("Expected the standard trajectory length and joint count")
        d.qpos[:] = initial_pose
        u = targets
    if controller is not None:
        from edge import hold, initial

        if name != "charge" or adaptive or m.nsensordata not in (0, 4):
            raise ValueError("Edge policy expects Charge")
        if controller.mode in ("binary", "force", "delayed") and m.nsensordata != 4:
            raise ValueError("Pad policy requires four side pads")
        if delta is not None:
            d.qpos[:] = initial(d, np.asarray(delta)[None])[0, 1:30]
        u = hold(u)
        normal = np.zeros((len(u), m.nsensordata))
    names = [m.joint(i).name for i in range(m.nu)]
    if names != [
        j.get("name")
        for j in ET.parse(URDF).findall("joint")
        if j.get("type") == "revolute"
    ]:
        raise ValueError("Unexpected Wave 01 joint order")
    if not np.array_equal(m.actuator_trnid[:, 0], np.arange(22)) or m.nv != 28 or m.neq:
        raise ValueError("Expected 22 direct joint drives and an unconstrained pen")
    q = np.empty((len(u) + 1, m.nq))
    vel = np.empty((len(u), m.nv))
    q[0] = d.qpos
    contacts = np.zeros((len(u), 5), dtype=int)
    depth = np.zeros(len(u))
    gid = m.geom("barrel").id
    fingers = ["thumb", "index", "middle", "ring", "pinky"]
    for i in range(len(u)):
        if controller is not None and i in controller.gates:
            args = {} if camera is None else {"pixels": camera.capture(i, q[: i + 1])}
            if getattr(controller, "vision_only", False):
                if camera is None or m.nsensordata:
                    raise ValueError(
                        "Vision-only control requires images and a hand without pads"
                    )
                controller.steer(i, u, **args)
            else:
                controller.steer(i, u, q[: i + 1, :22], normal[:i], **args)
        if planner is not None:
            if (
                name == "charge"
                and settle <= i < settle + 45 * 29
                and (i - settle) % 45 == 0
            ):
                planner.steer(m, d, u, i)
            if name == "flip" and i == settle:
                planner.launch(m, d, u, i)
        d.ctrl[:] = u[i]
        mj.mj_step(m, d)
        if controller is not None:
            normal[i] = d.sensordata
        q[i + 1] = d.qpos
        vel[i] = d.qvel
        for c in d.contact:
            if gid not in c.geom or c.efc_address < 0:
                continue
            other = c.geom2 if c.geom1 == gid else c.geom1
            body = m.body(m.geom_bodyid[other]).name.split("_")[1]
            if body in fingers:
                contacts[i, fingers.index(body)] += 1
            depth[i] = max(depth[i], -c.dist)
    if planner:
        planner.close()
    if not np.isfinite(q).all() or any(w.number for w in d.warning):
        raise RuntimeError("Invalid simulation state")
    a = axis(q[:, 25:29])
    if name == "charge":
        proj = np.stack([a @ [np.sin(CONE), 0, np.cos(CONE)], -a[:, 1]], axis=-1)
        expected = 2
    else:
        proj = a[:, [1, 0]]
        expected = 1
    angle = np.unwrap(np.arctan2(proj[:, 1], proj[:, 0]))
    turns = (angle - angle[settle]) / (2 * np.pi)
    active = slice(settle, len(u) - 500)
    touch = contacts.sum(1) > 0
    drift = np.linalg.norm(np.ptp(q[-500:, 22:25], axis=0))
    summary = {
        "task": name,
        "adaptive": adaptive,
        "offset_mm": offset_mm,
        "engine": "MuJoCo " + mj.__version__,
        "duration_s": len(u) * DT,
        "turns": float(turns[-1]),
        "min_projection": float(np.linalg.norm(proj[active], axis=1).min()),
        "peak_height_mm": float(np.max(q[:, 22]) * 1000) if name == "flip" else None,
        "finger_contact_fraction_after_settle": float(touch[settle:].mean()),
        "final_contact_fraction_500ms": float(touch[-500:].mean()),
        "final_center_span_mm_500ms": float(drift * 1000),
        "max_penetration_mm": float(depth.max() * 1000),
        "command_limit_violations": check_commands(names, u, q),
        "max_joint_speed_ratio": float(np.max(abs(vel[:, :22]) / speed)),
    }
    if simple:
        summary["held_after_release"] = ["middle"]
        summary["hold_from_ms"] = settle + 155
    summary["passed"] = bool(
        abs(turns[-1] - expected) < 0.06
        and drift < 0.004
        and touch[-500:].mean() > 0.95
        and summary["command_limit_violations"] == 0
        and summary["min_projection"] > 0.08
        and summary["max_joint_speed_ratio"] <= 1.0
        and depth.max() < 0.002
        and (touch[active].mean() > 0.90 if name == "charge" else q[:, 22].max() > 0.10)
    )
    data = {
        "qpos": q,
        "qvel": vel,
        "ctrl": u,
        "joints": names,
        "turns": turns,
        "contacts": contacts,
        "fingers": fingers,
        "penetration_m": depth,
        "settle_steps": settle,
        "dt": DT,
        "gravity": m.opt.gravity.copy(),
    }
    if controller is not None:
        data["normal_n"] = normal
        if camera is not None:
            data["camera_px"] = np.array(camera.readings)
            data["camera_ms"] = np.array(camera.times)
            valid = data["camera_ms"] >= 0
            summary["visible_marker_fraction"] = float(
                data["camera_px"][..., 2][valid].mean()
            )
        center = q[:, 22:25]
        length = sum(m.geom("barrel").size[:2])
        peak = max(
            np.linalg.norm(np.diff(center + sign * length * a, axis=0), axis=1).max()
            / DT
            for sign in (-1, 1)
        )
        summary.update(
            policy=controller.mode,
            choices=controller.choices,
            max_side_load_n=float(normal.max()) if normal.size else None,
            max_endpoint_m_s=float(peak),
            mass_g=float(m.body("pen").mass[0] * 1e3),
            friction=float(m.geom("barrel").friction[0]),
        )
    return summary, data


def save(name, result, data, out=OUT):
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{name}.npz", **data)
    (out / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")
    np.savetxt(
        out / f"{name}.csv",
        np.column_stack(
            [
                np.arange(1, len(data["qpos"])) * DT,
                data["qpos"][1:, 22:29],
                data["turns"][1:],
                data["contacts"],
                data["penetration_m"],
            ]
        ),
        fmt="%.9g",
        delimiter=",",
        comments="",
        header="time_s,x_m,y_m,z_m,qw,qx,qy,qz,turns,"
        + ",".join(f"{f}_contacts" for f in data["fingers"])
        + ",penetration_m",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "task", choices=["charge", "flip", "all"], nargs="?", default="all"
    )
    parser.add_argument("--adaptive", action="store_true")
    parser.add_argument("--offset-mm", type=float, default=0.0)
    parser.add_argument(
        "--simple", action="store_true", help="Remove the middle-finger catch motion"
    )
    parser.add_argument(
        "--usd", action="store_true", help="Export recorded poses as USD"
    )
    args = parser.parse_args()
    if args.simple and (args.task != "flip" or args.adaptive):
        parser.error("Use --simple with the fixed flip demo")
    m = model()
    ok = True
    for name in ("charge", "flip") if args.task == "all" else [args.task]:
        result, data = simulate(
            name, m, args.offset_mm, args.adaptive, simple=args.simple
        )
        folder = (
            OUT / "trial"
            if args.offset_mm or args.adaptive
            else (OUT / "v3" / "simple" if args.simple else OUT)
        )
        save(name, result, data, folder)
        if args.usd:
            from export import export

            cache_key = name if folder == OUT else name + "_" + folder.name
            export(name, m, folder, cache_key=cache_key)
        print(json.dumps(result, indent=2))
        ok &= result["passed"]
    raise SystemExit(0 if ok else 1)
