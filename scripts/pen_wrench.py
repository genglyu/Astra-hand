"""Offline quasi-static balance study. None of these channels feed the spin policy.

The skin and joint readouts are virtual sensors, with explicit error models.
The force and moment balance equations never receive mass or hidden ballast.
"""

import argparse
import json
from collections import Counter

import mujoco as mj
import numpy as np
from pen_lab import BASE, FRAC, U0, axis, configure, grasp, plant
from toss_lab import grasp as laid
from toss_policy import READY

OUT = BASE / "sensing"
OPTIONS = (
    "ideal",
    "pressure",
    "pressure_motor",
    "pressure_link",
    "shear",
    "shear_link",
)
# One standard deviation, not manufacturer accuracies. Includes repeatable offsets
# per hand link and smaller, independent sample noise. Units SI.
NOISE = {
    "position_m": 0.00035,
    "normal_rad": 0.006,
    "force_N": 0.003,
    "force_gain": 0.002,
    "shear_N": 0.006,
    "link_Nm": 0.00020,
    "motor_Nm": 0.00025,
    "marker_origin_m": 0.0006,
    "axis_rad": 0.011,
}


def contacts(m, d):
    """Combine solver contact points within 2 mm on the same pressure patch."""
    obj = m.geom("barrel").id
    patches = []
    wrench = np.empty(6)
    for i, con in enumerate(d.contact):
        if con.efc_address < 0 or obj not in con.geom:
            continue
        body = m.geom_bodyid[con.geom1 + con.geom2 - obj]
        sign = 1.0 if con.geom2 == obj else -1.0
        mj.mj_contactForce(m, d, i, wrench)
        if wrench[0] < 1.0e-6:
            continue
        rotation = sign * con.frame.reshape(3, 3)
        f, tau = wrench.reshape(2, 3) @ rotation
        for patch in patches:
            if patch[0] == body and np.linalg.norm(con.pos - patch[1]) < 0.002:
                patch[2] += rotation[0] * wrench[0]
                patch[3] += f
                patch[4] += tau + np.cross(con.pos - patch[1], f)
                break
        else:
            patches.append(
                [body, con.pos.copy(), rotation[0] * wrench[0], f.copy(), tau.copy()]
            )
    return patches


def loads(m, d, patches):
    """The sensor upstream of joint friction is modelled separately from motor effort."""
    tau = np.zeros(m.nv)
    for body, p, _, f, moment in patches:
        mj.mj_applyFT(m, d, f, moment, p, body, tau)
    motor = (d.qfrc_actuator + d.qfrc_passive - d.qfrc_bias)[:22].copy()
    return tau[:22], motor


def fuse(J, normal, y, measured, sig_n, sig_t, sig_j):
    """Gaussian update of patch forces by joint torques via the hand Jacobian."""
    if not np.any(J):
        return y
    idx = np.flatnonzero(abs(J).sum((1, 2)) > 1.0e-12)
    J = J[idx]
    outer = normal[:, :, None] * normal[:, None, :]
    cov = sig_n[:, None, None] ** 2 * outer + sig_t[:, None, None] ** 2 * (
        np.eye(3) - outer
    )
    jt = np.einsum("nij,knj->nik", cov, J).reshape(len(y) * 3, len(J))
    J = J.reshape(len(J), -1)
    gain = np.linalg.solve(
        J @ jt + np.eye(len(J)) * sig_j**2, measured[idx] - J @ y.ravel()
    )
    return y + (jt @ gain).reshape(-1, 3)


def solve(direction, up, force, moment):
    """Mass and signed axial offset from static resultant force and moment about O."""
    weight = force @ up
    b = np.cross(direction, up)
    if weight < 0.035 or weight > 0.350 or b @ b < 0.12:
        return None
    com = moment @ b / (weight * (b @ b))
    if abs(com) > 0.065:
        return None
    return [weight / 9.81 * 1000, com * 1000]


def readout(m, d, pose, rng, bias, cfg):
    patches = contacts(m, d)
    if not patches:
        return {}, [], 0.0, None
    ids, p, n, f, moment = map(np.asarray, zip(*patches))
    true, raw = loads(m, d, patches)
    up = -m.opt.gravity / 9.81
    origin = pose[22:25]
    a = axis(pose[25:29])
    ideal = solve(a, up, f.sum(0), (np.cross(p - origin, f) + moment).sum(0))
    c = cfg
    noise = bias["links"][ids] + rng.standard_normal((len(p), 10)) * 0.4
    approx = p + noise[:, :3] * c["position_m"]
    normal = n / np.linalg.norm(n, axis=1)[:, None] + noise[:, 3:6] * c["normal_rad"]
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    load = np.linalg.norm(n, axis=1)
    sig_n = np.hypot(c["force_N"], load * c["force_gain"])
    compression = np.maximum(0.0, load + sig_n * noise[:, 6])
    fn = normal * compression[:, None]
    shear = f - n + noise[:, 7:] * c["shear_N"]
    total = fn + shear - (shear * normal).sum(1)[:, None] * normal
    origin = origin + bias["position"] * c["marker_origin_m"]
    a = a + bias["axis"] * c["axis_rad"]
    a /= np.linalg.norm(a)
    J = np.empty((22, len(p), 3))
    jac = np.empty((3, m.nv))
    for k, (body, point) in enumerate(zip(ids, approx, strict=True)):
        mj.mj_jac(m, d, jac, None, point, body)
        J[:, k] = jac[:, :22].T
    tj = true + c["link_Nm"] * (bias["torque"] + 0.4 * rng.standard_normal(22))
    tm = raw + c["motor_Nm"] * (bias["motor"] + 0.4 * rng.standard_normal(22))
    no_shear = 0.02 + 0.25 * load
    triaxial = np.hypot(c["shear_N"], c["normal_rad"] * load)
    force = {
        "pressure": fn,
        "pressure_motor": fuse(J, normal, fn, tm, sig_n, no_shear, 0.006),
        "pressure_link": fuse(J, normal, fn, tj, sig_n, no_shear, c["link_Nm"]),
        "shear": total,
        "shear_link": fuse(J, normal, total, tj, sig_n, triaxial, c["link_Nm"]),
    }
    row = {"ideal": ideal}
    for name, F in force.items():
        row[name] = solve(a, up, F.sum(0), np.cross(approx - origin, F).sum(0))
    names = [m.body(i).name.removeprefix("right_") for i in set(ids)]
    active = abs(J).sum((1, 2)) > 1.0e-12
    peak = float(abs(true - raw)[active].max(initial=0.0) * 1000)
    return row, names, float(load.sum()), peak


def trial(m, d, x, z, ctrl, rng, cfg):
    configure(m, *z, d=d)
    mj.mj_resetData(m, d)
    d.qpos[:] = x[1:30]
    d.ctrl[:] = ctrl
    mj.mj_forward(m, d)
    overlap = float(-d.contact.dist.min(initial=0.0) * 1000)
    bias = {
        "links": rng.standard_normal((m.nbody, 10)),
        "position": rng.standard_normal(3),
        "axis": rng.standard_normal(3),
        "torque": rng.standard_normal(22),
        "motor": rng.standard_normal(22),
    }
    signals = []
    names = Counter()
    loads = []
    err = []
    poses = []
    for t in range(810):
        if t < 610 or t % 10:
            mj.mj_step(m, d)
            continue
        q = d.qpos.copy()
        mj.mj_step(m, d)
        poses.append(q)
        row, links, l, e = readout(m, d, q, rng, bias, cfg)
        names.update(links)
        signals.append(row)
        loads.append(l)
        if e is not None:
            err.append(e)
    poses = np.array(poses)
    spread = float(np.linalg.norm(np.ptp(poses[:, 22:25], axis=0)) * 1000.0)
    change = float(np.linalg.norm(np.ptp(axis(poses[:, 25:29]), axis=0)))
    stable = overlap < 1.0e-4 and spread < 4.0 and change < 0.16 and min(loads) > 0.01
    out = {
        "z": z,
        "overlap": overlap,
        "contacts": dict(names),
        "normal_N": float(np.mean(loads)),
        "joint_residual_peak_mNm": float(np.median(err)) if err else None,
        "spread_mm": spread,
        "axis_change": change,
        "still": bool(stable),
    }
    for kind in OPTIONS:
        values = [r[kind] for r in signals if r.get(kind) is not None]
        out[kind] = (
            np.median(values, axis=0).tolist() if stable and len(values) >= 12 else None
        )
    return out


def aggregate(data):
    out = {}
    for name, samples in data.items():
        links = Counter()
        for x in samples:
            links.update(x["contacts"])
        n = len(samples)
        out[name] = {
            "count": n,
            "still": sum(r["still"] for r in samples),
            "median_normal_N": float(np.median([r["normal_N"] for r in samples])),
            "median_peak_residual_mNm": float(
                np.median(
                    [
                        r["joint_residual_peak_mNm"]
                        for r in samples
                        if r["joint_residual_peak_mNm"] is not None
                    ]
                )
            ),
            "contact_fraction": {k: v / (20 * n) for k, v in links.most_common()},
        }
        for kind in OPTIONS:
            accepted = [r for r in samples if r[kind] is not None]
            signs = sum(r[kind][1] * r["z"][1] > 0 for r in accepted)
            out[name][kind] = {"accepted": len(accepted), "correct_sign": int(signs)}
            if accepted:
                diff = abs(
                    np.array([r[kind] for r in accepted])
                    - np.array([r["z"][:2] for r in accepted])
                )
                out[name][kind].update(
                    mae_g_mm=diff.mean(0).tolist(),
                    median_g_mm=np.median(diff, 0).tolist(),
                )
    return out


def run(n, seed, folder):
    m = plant()
    d = mj.MjData(m)
    rng = np.random.default_rng(seed)
    result = {}
    folder.mkdir(parents=True, exist_ok=True)
    for kind in ("pinch", "palm", "fingers"):
        m.opt.gravity[:] = [0.0, 0.0, -9.81] if kind == "pinch" else [-9.81, 0.0, 0.0]
        poses = grasp(rng, n) if kind == "pinch" else laid(rng, n)
        if kind == "palm":
            poses[:, 25] -= 0.038
        u = U0 if kind == "pinch" else READY
        records = []
        for i, x in enumerate(poses):
            z = (
                [14.0, 14.0, 0.70, FRAC]
                if i < n // 2
                else [
                    float(rng.uniform(low, high))
                    for low, high in [
                        (10.5, 17.5),
                        (5.0, 15.5),
                        (0.52, 0.88),
                        (0.282, 0.333),
                    ]
                ]
            )
            key = int(rng.integers(0, 2**31))
            for sign in [1, -1]:
                domain = [z[0], sign * z[1], z[2], z[3]]
                records.append(
                    trial(m, d, x, domain, u, np.random.default_rng(key), NOISE)
                )
        result[kind] = records
        print(kind, json.dumps(aggregate({kind: records})[kind]), flush=True)
    (folder / "wrench.json").write_text(
        json.dumps(
            {
                "assumptions": NOISE,
                "seed": seed,
                "pairs": n,
                "metrics": aggregate(result),
                "records": result,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pairs", type=int, default=96)
    ap.add_argument("--seed", type=int, default=642162)
    ap.add_argument("--out", type=type(OUT), default=OUT)
    opt = ap.parse_args()
    run(opt.pairs, opt.seed, opt.out)
