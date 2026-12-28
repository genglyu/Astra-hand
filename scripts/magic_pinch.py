"""Direct fingertip pinch and rub. Logs external contact forces for offline metrology."""

import argparse
import hashlib
import json

import mujoco as mj
import numpy as np
from demo import check_commands
from magic_model import OUT
from mujoco.rollout import Rollout
from pinch_model import (
    DT,
    LINKS,
    MU,
    OFFSET,
    PAD,
    PATCH,
    SHEET,
    axes,
    build,
    control,
    initial,
    positions,
)
from scipy.ndimage import uniform_filter1d
from scipy.spatial.transform import Rotation
from spin import SPEED

NAME = "pinch"


def simulate(
    stock=SHEET,
    mu=MU,
    dt=DT,
    pad=PAD,
    angle=31.0,
    offset=OFFSET,
    goal=0.76,
    assist=0.1,
    travel=5.0,
):
    m = build(stock, mu, dt, pad, angle)
    R = axes(angle)
    m.opt.gravity[:] = R[:, 1] * 9.81
    d = initial(m, R, offset)
    u = control(goal, assist, travel, angle).repeat(round(0.002 / dt), axis=0)
    n = len(u)
    poses = np.empty((n + 1, m.nq))
    forces = np.zeros((n, 2, 3))
    torques = np.zeros((n, 9))
    vel = np.empty((n, 22))
    tau = np.empty_like(vel)
    # 0 thumb-A, 1 index-B, 2 between cards and 3 any other contact.
    depth = np.zeros((n, 4))
    loads = np.zeros((n, 4))
    patch = np.zeros((n, 2, 3))
    body = [m.body(k).id for k in LINKS]
    tips = [
        next(
            j
            for j in range(m.ngeom)
            if m.geom_bodyid[j] == k
            and "elastomer" in m.geom(j).name
            and m.geom_contype[j]
        )
        for k in body
    ]
    first, last = [m.geom(k + "_paper").id for k in ("a", "b")]
    f = np.zeros(6)
    jac = np.zeros((3, m.nv))
    jacr = jac.copy()
    for i, ref in enumerate(u):
        poses[i] = d.qpos
        d.ctrl[:] = ref
        mj.mj_step(m, d)
        vel[i] = d.qvel[:22]
        tau[i] = d.qfrc_actuator[:22]
        if d.qfrc_applied.any() or d.xfrc_applied.any():
            raise RuntimeError("Unexpected external force")
        patch[i] = (
            d.xpos[body]
            + np.einsum("ijk,ik->ij", d.xmat[body].reshape(2, 3, 3), PATCH) * 0.001
        )
        for j, c in enumerate(d.contact):
            left, right = sorted((c.geom1, c.geom2))
            if left == tips[0] and first <= right < last:
                k = 0
            elif left == tips[1] and right >= last:
                k = 1
            elif first <= left < last <= right:
                k = 2
            else:
                k = 3
            depth[i, k] = max(depth[i, k], -c.dist)
            mj.mj_contactForce(m, d, j, f)
            loads[i, k] += f[0]
            if k < 2:
                # Only the outer pad wrenches are visible in the log. Include
                # both the force lever arm and the torsional contact couple.
                force, moment = (1 if c.geom1 == left else -1) * (
                    f.reshape(2, 3) @ c.frame.reshape(3, 3)
                )
                forces[i, k] += force
                mj.mj_jac(m, d, jac, jacr, c.pos, body[k])
                torques[i] += jac[:, :9].T @ force + jacr[:, :9].T @ moment
    poses[-1] = d.qpos
    if any(w.number for w in d.warning) or not np.isfinite(poses).all():
        raise RuntimeError("Unstable contact dynamics")
    data = {
        "qpos": poses,
        "ctrl": u,
        "dt": dt,
        "forces": forces,
        "residual_nm": torques,
        "loads": loads,
        "overlap_m": depth,
        "patch_m": patch,
        "axes": R,
    }
    stats, extra = measure(m, data, stock, vel, tau)
    data.update(extra)
    stats.update(
        slide_mu=mu,
        pad_mu=pad,
        normal_goal_n=goal,
        tangent_assist_n=assist,
        stroke_mm=travel,
        angle_deg=angle,
        initial_offset_mm=offset.tolist(),
    )
    return m, data, stats


def measure(m, data, stock, vel, tau):
    q = data["qpos"]
    rot = data["axes"]
    u = data["ctrl"]
    dt = float(data["dt"])
    a, b = positions(m)
    xyz = [q[:, k : k + 3] for k in (a, b)]
    ori = [Rotation.from_quat(q[:, k + 3 : k + 7], scalar_first=True) for k in (a, b)]
    slide = ori[1].inv().apply(xyz[0] - xyz[1]) * 1000.0
    delta = slide - slide[0]
    bend = np.degrees(np.c_[q[:, a + 7 : b], q[:, b + 7 :]])
    load = data["loads"]
    patch = data["patch_m"]
    view = Rotation.from_matrix(rot)
    turn = [(view.inv() * w).magnitude() * 180 / np.pi for w in ori]
    cutoff = round(0.28 / dt)
    slip = (
        np.stack(
            [ori[j][:-1].inv().apply(patch[:, j] - xyz[j][:-1]) for j in (0, 1)], axis=1
        )
        * 1000.0
    )
    drifts = np.abs(slip[cutoff:] - slip[cutoff]).max(axis=0)
    active = slice(cutoff, None)
    both = (load[active, :2] > 0.025).all(1).mean()
    velmax = float(np.max(np.abs(vel) / SPEED))
    penetration = data["overlap_m"].max(0) * 1e3
    cmd = check_commands([m.joint(i).name for i in range(m.nu)], u, q)
    filtered = uniform_filter1d(data["forces"] @ rot, round(0.024 / dt), axis=0)
    Fn = (filtered[:, 0, 2] - filtered[:, 1, 2]) * 0.5
    tangent = (filtered[:, 0, 1] - filtered[:, 1, 1]) * 0.5
    stationary = np.median(Fn[round(0.30 / dt) : round(0.55 / dt)])
    actual_bend = float(np.max(np.abs(bend), initial=0.0))
    speed_ratio = np.max(abs(tau) / m.actuator_forcerange[:, 1])
    other = int(np.count_nonzero(load[:, 3] > 0.000001))
    # These are physical validity checks, independent of the estimated mu.
    ok = bool(
        both > 0.99
        and delta[-1, 1] > 2.0
        and abs(delta[-1, 0]) < 0.55
        and max(t.max() for t in turn) < 4.0
        and velmax < 1.0
        and not cmd
        and not other
        and penetration.max() < 0.045
        and speed_ratio < 1.0
        and Fn[active].min() > 0.12
    )
    info = {
        "passed": ok,
        "stock": stock.specs(),
        "cards": 2,
        "active_digits": ["thumb", "index"],
        "supported": "wrist",
        "gravity_base_m_s2": m.opt.gravity.tolist(),
        "time_s": len(u) * dt,
        "steps": len(u),
        "step_us": dt * 1e6,
        "equality_constraints": m.neq,
        "actuators": m.nu,
        "normal_rest_n": float(stationary),
        "fingertip_load_fraction": float(both),
        "contact_elsewhere_steps": other,
        "worst_overlap_mm": penetration.tolist(),
        "finger_patch_motion_mm": drifts.tolist(),
        "sheet_slip_mm": delta[-1].tolist(),
        "max_tilt_deg": [float(t.max()) for t in turn],
        "peak_hinge_deg": actual_bend,
        "soft_limit_errors": int(cmd),
        "peak_velocity_fraction": velmax,
        "peak_torque_fraction": float(speed_ratio),
        "control_sha256": hashlib.sha256(u.tobytes()).hexdigest(),
        "state_sha256": hashlib.sha256(q.tobytes()).hexdigest(),
    }
    return info, {"relative_mm": slide, "normal_n": Fn, "shear_n": tangent}


def record(check=False):
    m, data, r = simulate()
    print(r, flush=True)
    if not r["passed"]:
        raise RuntimeError("Grip, slip or actuator check failed")
    q = data["qpos"]
    with Rollout() as replay:
        st, _ = replay.rollout(
            m, mj.MjData(m), np.r_[0.0, q[0], np.zeros(m.nv)], data["ctrl"]
        )
    np.testing.assert_array_equal(st[0, :, 1 : m.nq + 1], q[1:])
    path = OUT / (NAME + ".npz")
    desc = json.dumps(r, indent=2, allow_nan=False) + "\n"
    if check:
        with np.load(path) as z:
            assert set(data) == set(z.files)
            for key, values in data.items():
                np.testing.assert_array_equal(z[key], values)
        assert desc == path.with_suffix(".json").read_text()
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **data)
        path.with_suffix(".json").write_text(desc)
    print("Pinch replay verified, including every passive hinge", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    record(**vars(p.parse_args()))
