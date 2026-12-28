"""Reconstruct contact wrenches from motor commands, independently of control."""

import argparse
import json

import mujoco as mj
import numpy as np
from chop_model import NAMES, OUT
from chop_record import PLANS, paths
from chop_trial import Station

ROLES = ("palm", "thumb", "index", "middle", "ring", "pinky", "cube", "table", "other")
SAMPLE = 2150
DIGITS = ROLES[1:6]


def table(m):
    bodies = np.array([m.body(k).id for k in (*NAMES, "bite")])
    obj = np.full(m.nbody, -1)
    obj[bodies] = np.arange(3)
    group = np.full(m.nbody, 8)
    group[m.body("right_hand_C_MC").id] = 0
    group[0] = 7
    group[bodies[2]] = 6
    for j in range(m.nbody):
        for i, key in enumerate(DIGITS, 1):
            if m.body(j).name.startswith("right_" + key):
                group[j] = i
    return bodies, obj, group


def reconstruct(m, q, u):
    bodies, obj, group = table(m)
    assert np.allclose(m.body_ipos[bodies], 0.0, atol=1e-14, rtol=0.0)
    d = mj.MjData(m)
    d.qpos[:] = q[0]
    mj.mj_forward(m, d)
    n = len(u)
    mass = m.body_mass[bodies]
    I = m.body_inertia[bodies]
    work = np.zeros(6)
    contacts = []
    inertial = np.zeros((n, 3, 6))
    # Each row has the instantaneous world position / rotation before integration.
    com = np.empty((n, 3, 3))
    shaft = np.empty((n, 2, 3))
    dof = m.jnt_dofadr[m.body_jntadr[bodies]]
    av = dof[:, None] + np.arange(3) + 3
    for i in range(n):
        d.ctrl[:] = u[i]
        omega = d.qvel[av]
        mj.mj_step(m, d)
        if not np.array_equal(d.qpos, q[i + 1]):
            raise ValueError(f"pose mismatch at {i}")
        com[i] = d.xipos[bodies]
        R = d.xmat[bodies].reshape(3, 3, 3)
        shaft[i] = R[:2, :, 2]
        inertial[i, :, :3] = mass[:, None] * (d.qacc[av - 3] - m.opt.gravity)
        # For a free joint angular velocity is local and linear velocity world.
        A = R.transpose(0, 2, 1) @ d.ximat[bodies].reshape(3, 3, 3)
        J = (A * I[:, None, :]) @ A.transpose(0, 2, 1)
        vJ = np.einsum("aij,aj->ai", J, omega)
        M = np.einsum("aij,aj->ai", J, d.qacc[av]) + np.cross(omega, vJ)
        inertial[i, :, 3:] = np.einsum("aij,aj->ai", R, M)
        for j, c in enumerate(d.contact):
            bid = m.geom_bodyid[c.geom]
            a, b = obj[bid]
            if a < 0 and b < 0:
                continue
            if c.efc_address < 0:
                continue
            mj.mj_contactForce(m, d, j, work)
            if work[0] < 1e-11:
                continue
            world = work.reshape(2, 3) @ c.frame.reshape(3, 3)
            # The contact basis points from geom 1 towards geom 2. Return
            # both wrenches for internal stick/cube contacts, opposite by sign.
            for k, body, side, sign in ((a, bid[1], 1, -1.0), (b, bid[0], 0, 1.0)):
                if k < 0:
                    continue
                role = group[body] if obj[body] < 0 or obj[body] == 2 else obj[body]
                contacts.append(
                    (
                        i,
                        k,
                        role,
                        body,
                        *c.pos,
                        work[0],
                        *world[0] * sign,
                        *world[1] * sign,
                    )
                )
    rows = np.array(contacts)
    i, rod, who, _link = rows[:, :4].astype(int).T
    loc = rows[:, 4:7]
    normal = rows[:, 7]
    F = rows[:, 8:11]
    torque = rows[:, 11:14]
    lever = loc - com[i, rod]
    moment = np.cross(lever, F) + torque
    wrench = np.zeros((n, 3, len(ROLES), 6))
    force = np.zeros(wrench.shape[:-1])
    points = np.zeros(wrench.shape[:-1] + (3,))
    np.add.at(wrench, (i, rod, who), np.c_[F, moment])
    np.add.at(force, (i, rod, who), normal)
    np.add.at(points, (i, rod, who), loc * normal[:, None])
    points /= np.maximum(force[..., None], 1e-12)
    points[force < 1e-10] = np.nan
    delta = wrench.sum(2) - inertial
    return {
        "wrench": wrench,
        "normal": force,
        "points": points,
        "com": com,
        "shaft": shaft,
        "inertial": inertial,
        "residual": delta,
        "contact_rows": rows,
    }


def summary(m, values, obs):
    z = values
    delta = z["residual"]
    force = z["normal"]
    w = z["wrench"]
    P = z["points"]
    n = len(w)
    t = round(SAMPLE * 0.001 / m.opt.timestep)
    kg = m.body_mass[m.body("bite").id]
    mu = m.geom("morsel").friction[0]
    g = np.linalg.norm(m.opt.gravity)
    clear = obs["clearance_mm"][:n] > 1.0
    np.testing.assert_allclose(
        force[:, :2, :6], obs["normal_n"][:, :2], rtol=1e-10, atol=1e-9
    )
    np.testing.assert_allclose(force[:, :2, 6], obs["contact_force"][:, :2], atol=1e-9)
    out = {
        "reference_ms": SAMPLE,
        "weight_n": float(kg * g),
        "mu": float(mu),
        "ideal_hold_per_side_n": float(kg * g / (2 * mu)),
        "roles": list(ROLES),
        "cube_vertical_by_stick_n": w[t, 2, :2, 2].tolist(),
        "cube_vertical_total_n": float(w[t, 2, :, 2].sum()),
        "cube_inertial_plus_weight_n": float(z["inertial"][t, 2, 2]),
        "peak_force_residual_n": np.linalg.norm(delta[:, :, :3], axis=2)
        .max(0)
        .tolist(),
        "peak_moment_residual_nm": np.linalg.norm(delta[:, :, 3:], axis=2)
        .max(0)
        .tolist(),
    }
    for j, key in enumerate(("lower", "upper")):
        hit = force[t, j] > 0.001
        center = z["com"][t, j]
        axis = z["shaft"][t, j]
        p = P[t, j]
        contacts = {}
        for k in np.where(hit)[0]:
            contacts[ROLES[k]] = {
                "normal_n": float(force[t, j, k]),
                "position_mm": ((p[k] - center) * 1e3).tolist(),
                "axial_mm": float((p[k] - center) @ axis * 1e3),
                "world_force_n": w[t, j, k, :3].tolist(),
                "world_moment_nmm": (w[t, j, k, 3:] * 1000).tolist(),
            }
        mask = z["contact_rows"]
        # Multiple points may be active on one rod. Estimate tangential load
        # per contact before summing. A wrench sum is not a contact normal.
        tips = mask[(mask[:, 1] == j) & (mask[:, 2] == 6)]
        tips = tips[clear[tips[:, 0].astype(int)]]
        tangential = np.sqrt(
            np.maximum(0.0, np.sum(tips[:, 8:11] ** 2, axis=1) - tips[:, 7] ** 2)
        )
        utilization = tangential / (mu * tips[:, 7])
        at = tips[:, 0] == t
        per_step = np.zeros(n)
        np.maximum.at(per_step, tips[:, 0].astype(int), utilization)
        contact = mask[(mask[:, 1] == j) & (mask[:, 2] <= 5)]
        finger = {
            m.body(int(b)).name: float(
                np.mean(
                    np.bincount(
                        contact[contact[:, 3] == b, 0].astype(int),
                        weights=contact[contact[:, 3] == b, 7],
                        minlength=n,
                    )[clear]
                )
            )
            for b in np.unique(contact[:, 3])
        }
        out[key] = {
            "at_reference": contacts,
            "mean_finger_n": force[clear, j, :6].mean(0).tolist(),
            "mean_vertical_on_cube_n": float(w[clear, 2, j, 2].mean()),
            "tip_contacts_at_reference": int(at.sum()),
            "shear_per_contact_at_reference_n": tangential[at].tolist(),
            "shear_over_muN_at_reference": utilization[at].tolist(),
            "shear_over_muN_step_max_p50_p95_max": np.percentile(
                per_step[clear], [50, 95, 100]
            ).tolist(),
            "near_saturation_steps": int(np.count_nonzero(per_step[clear] >= 0.98)),
            "mean_link_n": finger,
            "tip_p05_p50_p95_n": np.percentile(
                force[clear, j, 6], [5, 50, 95]
            ).tolist(),
            "mean_cube_moment_nmm": float(
                1e3 * np.linalg.norm(w[clear, j, 6, 3:], axis=1).mean()
            ),
            "at_reference_cube_moment_nmm": float(1e3 * np.linalg.norm(w[t, j, 6, 3:])),
            "at_reference_hand_moment_nmm": float(
                1e3 * np.linalg.norm(w[t, j, :6, 3:].sum(0))
            ),
        }
    return out


def audit(check=False, profile="pick"):
    trial, _ = paths(profile)
    name = "forces" if profile == "pick" else profile + "_forces"
    with np.load(trial) as z:
        m = Station(**PLANS[profile]).m
        values = reconstruct(m, z["qpos"], z["ctrl"])
        info = summary(m, values, z)
    if profile != "pick":
        # Contact centroids are weighted by normal force. Report distances
        # measured from the butt of each 204 mm rod at the same instant.
        from chop_model import LENGTH

        upper = info["upper"]["at_reference"]["thumb"]
        info["thumb_fraction_from_tail"] = 0.5 + upper["axial_mm"] / (LENGTH * 1000.0)
        info["rod_tilt_deg"] = np.rad2deg(
            np.arccos(-values["shaft"][2 * SAMPLE, :, 2])
        ).tolist()
    print(
        "Residual N",
        info["peak_force_residual_n"],
        "Nm",
        info["peak_moment_residual_nm"],
    )
    if (
        max(info["peak_force_residual_n"]) > 1.0e-4
        or max(info["peak_moment_residual_nm"]) > 2.0e-5
    ):
        raise RuntimeError("Force or moment imbalance")
    if check:
        assert info == json.loads((OUT / (name + ".json")).read_text())
        if profile == "pick":
            with np.load(OUT / "forces.npz") as old:
                assert old.files == list(values)
                for k, data in values.items():
                    np.testing.assert_array_equal(data, old[k], err_msg=k)
    else:
        (OUT / (name + ".json")).write_text(json.dumps(info, indent=2) + "\n")
        if profile == "pick":
            np.savez_compressed(OUT / "forces.npz", **values)
    print("Two sticks and block, world-frame Newton-Euler balance verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--profile", choices=tuple(PLANS), default="pick")
    args = parser.parse_args()
    audit(args.check, args.profile)
