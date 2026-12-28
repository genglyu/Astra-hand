"""Map corrected Wave finger torque residuals to forces ON the cards.

For a single known contact per digit and negligible contact moment,
    tau_motor - tau_free = J_contact.T @ force_on_sheet
The position servo's requested torque is not a measurement.
"""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from card_data import Invalid, needed, read, require, write
from hand import wave_xml
from magic_model import compile_xml

DIGITS = (("a", "thumb", slice(0, 5)), ("b", "index", slice(5, 9)))


def unit(a):
    n = np.linalg.norm(a)
    require(abs(n - 1.0) < 0.002, "Expected a unit direction in the hand base frame")
    return np.asarray(a) / n


def frame(geometry):
    axes = [unit(geometry[k]) for k in ("compression_a", "tangent")]
    require(abs(axes[0] @ axes[1]) < 0.001, "Tangent and normal must be perpendicular")
    return np.stack([*axes, np.cross(*axes)], axis=1)


def inverse(jact, tau):
    # Solve a batched overdetermined system. Reject poorly observable forces.
    u, s, v = np.linalg.svd(jact, full_matrices=False)
    require(
        np.all(s[:, -1] > 0.0015) and np.all(s[:, 0] < 70 * s[:, -1]),
        "Ill-conditioned contact Jacobian or incorrect axes",
    )
    f = (
        v.transpose(0, 2, 1)
        @ ((u.transpose(0, 2, 1) @ tau[:, :, None]) / s[:, :, None])
    )[:, :, 0]
    err = np.linalg.norm((jact @ f[:, :, None])[:, :, 0] - tau, axis=1)
    return f, s[:, 0] / s[:, -1], err


def calibration(m):
    return [m.joint(k).name for k in range(9)]


def projected_pads(folder, cfg, times):
    """FK prediction from encoders. Cannot resolve motion of the soft skin."""
    rows = read(folder / "encoders.csv")
    model = compile_xml(wave_xml())
    state = mj.MjData(model)
    q = needed(rows, [k + "_rad" for k in calibration(model)])
    geom = cfg["geometry"]
    ax = frame(geom)[:, 1]
    from card_gauge import clock

    t = clock(rows, cfg["encoder_lag_ms"], "encoders", 0.015)
    tb = times - cfg.get("camera_lag_ms", 0.0) * 0.001
    require(t[0] <= tb[0] and t[-1] >= tb[-1], "Encoder log does not bracket camera")
    q = np.column_stack([np.interp(tb, t, col) for col in q.T])
    values = {}
    for side, key, _ in DIGITS:
        body = model.body("right_" + key + "_DP").id
        p = np.asarray(geom[side + "_tip_mm"])
        projected = []
        for row in q:
            state.qpos[:9] = row
            mj.mj_kinematics(model, state)
            projected.append(
                (state.xpos[body] * 1000 + state.xmat[body].reshape(3, 3) @ p) @ ax
            )
        values["pad_" + side + "_mm"] = np.array(projected)
    return values


def map_forces(rows, cfg):
    m = compile_xml(wave_xml())
    d = mj.MjData(m)
    joints = calibration(m)
    ts = rows["time_s"]
    q = needed(rows, [k + "_rad" for k in joints])
    tau = needed(rows, [k + "_residual_nm" for k in joints])
    require(
        np.all(q > m.jnt_range[:9, 0] - 0.001)
        and np.all(q < m.jnt_range[:9, 1] + 0.001),
        "Joint angle outside robot range",
    )
    geometry = cfg["geometry"]
    base = frame(geometry)
    ans = {"time_s": ts}
    for k in ("valid", "saturated"):
        if k in rows:
            ans[k] = rows[k]
    J = np.empty((3, m.nv))
    W = np.empty_like(J)
    for i, (side, digit, sl) in enumerate(DIGITS):
        link = m.body("right_" + digit + "_DP").id
        contact = np.array(geometry[side + "_tip_mm"], dtype=float)
        require(
            contact.shape == (3,)
            and np.isfinite(contact).all()
            and 3 < np.linalg.norm(contact) < 38,
            "Invalid centre of pressure in DP coordinates",
        )
        points = np.broadcast_to(contact, (len(ts), 3))
        if side + "_x_mm" in rows:
            points = needed(rows, [side + "_" + a + "_mm" for a in "xyz"])
            require(
                np.max(np.linalg.norm(points - contact, axis=-1)) < 10,
                "Contact point left calibrated patch",
            )
        jact = np.zeros((len(ts), sl.stop - sl.start, 3))
        residual = tau[:, sl].copy()
        moment = (
            needed(rows, [side + "_m" + a + "_nm" for a in "xyz"])
            if side + "_mx_nm" in rows
            else None
        )
        for j, row in enumerate(q):
            d.qpos[:9] = row
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            pt = d.xpos[link] + d.xmat[link].reshape(3, 3) @ points[j] * 0.001
            mj.mj_jac(m, d, J, W, pt, link)
            jact[j] = J[:, sl].T @ base
            # Optional contact couple in the fixed Wave frame (Nm).
            if moment is not None:
                residual[j] -= W[:, sl].T @ moment[j]
        f, cond, err = inverse(jact, residual)
        require(
            np.quantile(err, 0.99) < float(geometry.get("max_error_nm", 0.002)),
            "Poor point-contact fit. Check calibration, time alignment or missing contact moment",
        )
        require(
            np.quantile(abs(f[:, 2]), 0.95)
            < max(0.055, 0.11 * np.median(abs(f[:, 0]))),
            "Large cross-axis force. A two-axis test is inappropriate",
        )
        ans.update(
            {
                side + "_normal_n": f[:, 0] * (-1) ** i,
                side + "_tangent_n": f[:, 1],
                side + "_cross_n": f[:, 2],
                side + "_condition": cond,
                side + "_residual_nm": err,
            }
        )
    return ans


def convert(folder, replace=False):
    out = folder / "joint.csv"
    require(
        replace or not out.exists(),
        "joint.csv exists. Use --replace to reanalyse the same torque log.",
    )
    cfg = json.loads((folder / "config.json").read_text())
    force = map_forces(read(folder / "torques.csv"), cfg)
    write(out, force)
    print(out, len(force["time_s"]), "samples")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--replace", action="store_true")
    try:
        convert(**vars(p.parse_args()))
    except Invalid as error:
        p.error(str(error))
