"""Replay a motor-only Snap Change and audit grasp contacts and audience visibility."""

import json

import numpy as np
from demo import check_commands
from scipy.spatial.transform import Rotation
from snap import CACHE, OUT, ROOT, mj, model
from snap_visibility import camera, faces
from spin import FINGERS, SPEED

PARAMS = ("size", "mass", "dt", "friction", "grip", "torsion", "roll")
CONTROL = ROOT / "controls/snap.npz"


def from_search(seed, row=0):
    from snap_hide import world
    from snap_polish import adjust, source
    from snap_search import PRE

    z = np.load(CACHE / f"polish{seed}.npz")
    a, ref = source(int(z["parent"]), int(z["row"]))
    cut = (PRE + int(z["at"])) // 2
    cmd = np.vstack([ref[:cut], adjust(z["p"][[row]], ref[cut:], z["knots"])[0]])
    _m, q, _v, R, c = world(a)
    eye = camera(R, c, float(z["a"]), float(z["b"]))
    cfg = {k: getattr(a, k) for k in PARAMS[1:]}
    return dict(
        q=q,
        cmd=np.vstack([cmd, np.tile(cmd[-1], (610, 1))]),
        R=R,
        c=c,
        eye=eye,
        size=np.array([a.width, a.height, a.thick]),
        **cfg,
    )


def material(a):
    return model(size=a["size"], **{k: float(a[k]) for k in PARAMS[1:]})


def sat(q, size):
    """Separating axes of the two oriented boxes, including edge directions, in mm."""
    A = Rotation.from_quat(q[:, 25:29], scalar_first=True).as_matrix()
    B = Rotation.from_quat(q[:, 32:36], scalar_first=True).as_matrix()
    span = (q[:, 22:25] - q[:, 29:32]) * 1000
    X = A.transpose(0, 2, 1)
    Y = B.transpose(0, 2, 1)
    cross = np.cross(X[:, :, None], Y[:, None, :]).reshape(len(q), 9, 3)
    axes = np.concatenate([X, Y, cross], axis=1)
    length = np.linalg.norm(axes, axis=2)
    u = axes / np.maximum(length, 1.0e-10)[:, :, None]
    ext = (np.abs(u @ A) + np.abs(u @ B)) @ (np.array(size) * 0.5)
    gap = abs(np.einsum("ijk,ik->ij", u, span)) - ext
    return np.max(np.where(length < 1.0e-7, -np.inf, gap), axis=1)


def play(a, observe=True, m=None):
    if m is None:
        m = material(a)
    dt = m.opt.timestep
    d = mj.MjData(m)
    d.qpos[:] = a["q"]
    step = round(0.001 / dt)
    u = np.repeat(a["cmd"], 2 * step, axis=0)
    n = len(u)
    assert not (m.nsensor or m.neq or np.any(d.qvel)) and abs(step * dt - 0.001) < 1e-10
    q = np.empty((n + 1, 36))
    q[0] = d.qpos
    vel = np.empty((n, 34))
    load = np.zeros((n, 2, 7))
    depth = np.zeros((n, 3))
    tau = np.empty((n, 22))
    groups = ["palm", *FINGERS, "card"]
    order = np.zeros(m.ngeom, int)
    for j, b in enumerate(m.geom_bodyid):
        name = m.body(b).name.split("_")
        if len(name) > 1 and name[1] in FINGERS:
            order[j] = groups.index(name[1])
    bodies = (m.geom("red").id, m.geom("black").id)
    wrench = np.empty(6)
    for j, command in enumerate(u):
        d.ctrl[:] = command
        mj.mj_step(m, d)
        if np.any(d.xfrc_applied) or np.any(d.qfrc_applied):
            raise RuntimeError("External assistance")
        q[j + 1] = d.qpos
        vel[j] = d.qvel
        tau[j] = d.qfrc_actuator[:22]
        for i, z in enumerate(d.contact):
            if z.efc_address < 0:
                continue
            x, y = z.geom1, z.geom2
            if x not in bodies:
                x, y = y, x
            kind = 0 if x not in bodies else 2 if y in bodies else 1
            depth[j, kind] = max(depth[j, kind], -z.dist)
            if kind == 0:
                continue
            mj.mj_contactForce(m, d, i, wrench)
            if kind == 2:
                load[j, :, 6] += wrench[0]
            else:
                load[j, bodies.index(x), order[y]] += wrench[0]
    assert not any(w.number for w in d.warning)
    size = a["size"]
    eye = a["eye"]
    normals = np.stack(
        [
            Rotation.from_quat(q[:, j : j + 4], scalar_first=True).as_matrix()[:, :, 2]
            for j in [25, 32]
        ],
        axis=1,
    )
    centers = np.stack([q[:, 22:25], q[:, 29:32]], axis=1)
    init = 210 * step
    end = slice(-500 * step, None)
    drift = np.linalg.norm(np.ptp(centers[end], axis=0), axis=-1) * 1000
    hold = (load[end] > 0.005).mean(axis=0)
    pre = (load[120 * step : 275 * step] > 0.005).mean(axis=0)
    names = [m.joint(i).name for i in range(22)]
    limits = check_commands(names, u, q)
    ratio = (np.abs(vel[:, :22]).max(0) / SPEED).max()
    vec = centers[:, 1] - centers[:, 0]
    behind = np.sum(vec * normals[:, 1], axis=1) * 1000
    change_angle = np.degrees(
        np.arccos(np.clip(normals[:, 1] @ normals[init, 1], -1.0, 1.0))
    )
    sep = np.degrees(
        np.arccos(np.clip((normals[:, 1] * normals[:, 0]).sum(1), -1.0, 1.0))
    )
    sat_mm = sat(q, size)

    def mark(k, f):
        return np.where(load[:, k, groups.index(f)] > 0.005)[0]

    last_red = mark(0, "index")
    first_black = mark(1, "index")
    start = float((last_red[-1] + 1) / step) if len(last_red) else None
    stop = float(first_black[0] / step) if len(first_black) else None
    data = {
        "qpos": q[::step],
        "substep_q": q,
        "qvel": vel,
        "ctrl": u,
        "normal_n": load,
        "parts": groups,
        "torque_nm": tau,
        "penetration_m": depth,
        "names": names,
        "size_mm": size,
        "step_s": dt,
        "behind_mm": behind,
        "normal": normals,
        "separation_deg": sep,
        "sat_mm": sat_mm,
        "eye_m": eye,
    }
    result = {
        "physics_hz": round(1.0 / dt),
        "servo_hz": 500,
        "duration_ms": n // step,
        "gravity": m.opt.gravity.tolist(),
        "cards_mm": size.tolist(),
        "mass_g": float(a["mass"]),
        "mu_card": float(a["friction"]),
        "mu_hand": float(a["grip"]),
        "normal_n_peak": float(load[:, :, :6].sum(2).max()),
        "power_positive_j": float(
            np.maximum(0.0, tau * np.diff(q[:, :22], axis=0)).sum()
        ),
        "peak_speed_ratio": float(ratio),
        "command_violations": limits,
        "initial_overlap_mm": float(depth[0].max() * 1000),
        "max_overlap_mm": (depth.max(0) * 1000).tolist(),
        "max_card_sat_overlap_mm": float(max(0.0, -sat_mm.min())),
        "rear_deviation_deg": float(change_angle[init:].max()),
        "ending_normal_separation_deg": float(sep[-1]),
        "ending_retraction_mm": float(behind[-1]),
        "span_last500_mm": drift.tolist(),
        "index_last_red_ms": start,
        "index_first_black_ms": stop,
        "parts": groups,
        "start_contact": pre.tolist(),
        "end_contact": hold.tolist(),
        "front_camera_m": eye.tolist(),
    }
    good = (
        limits == 0
        and ratio <= 1.0
        and depth[0].max() < 1.0e-7
        and depth.max() < 0.00065
        and sat_mm.min() > -0.48
        and drift.max() < 1.5
        and pre[0, 2] > 0.8
        and pre[0, 3] > 0.8
        and pre[1, 1] > 0.8
        and hold[1, 1] > 0.95
        and hold[1, 2] > 0.95
        and hold[0, 3] > 0.95
        and hold[0, 1] > 0.9
        and behind[-1] > 10.0
        and change_angle[init:].max() < 55
        and abs(behind[init] + size[2]) < 0.25
        and sep[init] < 3.0
        and start is not None
        and stop is not None
        and start < stop
    )
    result["motion_passed"] = bool(good)
    if observe and good:
        instants = np.unique(
            np.r_[
                np.arange(40, 280, 40),
                np.arange(280, 650, 5),
                np.arange(650, n // step, 25),
                n // step,
            ]
        )
        scan = []
        for ms in instants:
            d.qpos[:] = q[ms * step]
            mj.mj_fwdPosition(m, d)
            scan.append(faces(m, d, eye, n=31))
        obs = np.asarray(scan)
        area = obs[:, :, 0]
        final = instants >= n // step - 500
        first = (instants >= 120) & (instants < 280)
        old = area[:, 0] / np.median(area[first, 0])
        new = area[:, 1] / np.median(area[final, 1])
        ratio = old / np.maximum(old + new, 1.0e-10)
        t0 = (
            int(instants[np.where((instants >= 280) & (ratio < 0.90))[0][0]])
            if np.any((instants >= 280) & (ratio < 0.90))
            else 0
        )
        tend = np.where(ratio > 0.1)[0]
        t1 = int(instants[min(len(instants) - 1, tend[-1] + 1)]) if len(tend) else 0
        result.update(
            audience={
                "t90_ms": t0,
                "t10_ms": t1,
                "transition_ms": t1 - t0,
                "wrong_before_pct": float(
                    100.0 * (area[first, 1] / area[first, 0]).max()
                ),
                "old_face_vs_new_after_pct": float(
                    100.0 * (obs[final, 0, 2] / area[final, 1]).max()
                ),
                "old_including_edge_vs_new_after_pct": float(
                    100.0 * (area[final, 0] / area[final, 1]).max()
                ),
                "new_visible_pct": float(
                    100.0 * (obs[final, 1, 2] / obs[final, 1, 3]).min()
                ),
                "min_rear_facing_cos": float(obs[instants >= 120, 1, 4].min()),
            }
        )
        g = result["audience"]
        good = (
            good
            and g["old_including_edge_vs_new_after_pct"] < 5
            and g["wrong_before_pct"] < 4
            and g["new_visible_pct"] > 72
            and 0 < t1 - t0 < 200
        )
        data.update(visibility_ms=instants, visibility_sr=obs)
    result["passed"] = bool(good)
    return result, data


def generate():
    with np.load(CONTROL) as f:
        a = dict(f)
    report, d = play(a)
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise RuntimeError("Failed Snap Change")
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "snap.npz", **d)
    (OUT / "snap.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    generate()
