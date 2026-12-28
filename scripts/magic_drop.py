"""French Drop with one free disk. The left hand covers it and takes nothing."""

import argparse

import mujoco as mj
import numpy as np
from coin_vision import read_coin
from magic_coin import DIAMETER, MASS, THICKNESS, model
from magic_drop_plan import initial, plan
from magic_model import OUT
from magic_record import archive
from magic_vision import Eye, palm_pose
from scipy.spatial.transform import Rotation
from t800_trial import simulate

NAME = "drop"
LOOK = {
    "pinch": 200,
    "crossing": 1020,
    "ready": 1160,
    "transfer": 1360,
    "landing": 1480,
    "closed": 2200,
    "empty": 3120,
    "reveal": 4370,
}


def analyze(m, r):
    n = round(0.001 / m.opt.timestep)
    q = r["qpos"]
    pos = r["local"][:, 22:25] * 1.0e3
    f = r["normal_n"][:, 0]
    contact = r["contact"][:, 0]
    early = slice(160 * n, 1240 * n)
    contact_share = float(np.mean(np.minimum(f[early, 1], f[early, 2]) > 0.01))
    other = float(f[: 1240 * n][:, [0, 3, 4, 5]].max())
    grip = np.median(f[early, 1:3], axis=0)
    palm = np.flatnonzero(f[:, 0] > 0.001)
    if len(palm) == 0:
        return {"passed": False, "reason": "never reached the palm"}, {}
    catch = palm[0]
    touching = np.flatnonzero(contact[:catch])
    if not len(touching):
        return {"passed": False, "reason": "no initial grip"}, {}
    last = touching[-1]
    if catch - last < 4:
        return {"passed": False, "reason": "no free flight"}, {}
    flight = np.arange(last + 1, catch + 1)
    # A free-joint root with no forces should have uniform horizontal velocity
    # and the discrete semi-implicit gravity parabola during each unimpeded step.
    xyz = q[flight, 58:61]
    t = np.arange(len(xyz)) * m.opt.timestep
    g = m.opt.gravity
    parabola = xyz[0] + t[:, None] * (xyz[1] - xyz[0]) / m.opt.timestep
    parabola += 0.5 * np.outer(t * (t - m.opt.timestep), g)
    err = float(np.max(np.linalg.norm(xyz - parabola, axis=1)) * 1.0e6)
    fall = float(1000.0 * (xyz[0, 2] - xyz[-1, 2]))
    quiet = float(np.max(np.linalg.norm(pos[-300 * n :] - pos[-1], axis=1)))
    peak = r["penetration_m"].max(0) * 1.0e3
    support = float(np.mean(f[-300 * n :, 0] > 0.003))
    normal = Rotation.from_quat(r["local"][-1, 25:], scalar_first=True).as_matrix()[
        :, 2
    ]
    tilt = float(np.degrees(np.arccos(np.clip(abs(normal[0]), 0, 1))))
    palm_up = Rotation.from_quat(r["palm"][:, 3:], scalar_first=True).as_matrix()[
        :, 2, 0
    ]
    palm_angle = np.degrees(np.arccos(np.clip(palm_up, -1.0, 1.0)))
    initial_slip = float(np.linalg.norm(pos[1240 * n] - pos[0]))
    # The left index is part of a convex hull distinct from the right hand.
    # A positive gap at the hold, plus no "other" contact in any substep.
    d = mj.MjData(m)
    d.qpos[:] = q[1200 * n]
    mj.mj_fwdPosition(m, d)
    index = m.geom("hull_LINK_INDEX_TIP_L").id
    gap = 1000.0 * mj.mj_geomDistance(m, d, index, m.geom("token").id, 0.05, None)
    outcome = bool(
        contact_share > 0.996
        and other < 0.001
        and initial_slip < 1.2
        and 70.0 < (catch - last) / n < 155.0
        and 45.0 < fall < 85.0
        and err < 0.1
        and support > 0.90
        and tilt < 13.0
        and quiet < 0.2
        and 17.0 < pos[-1, 0] < 26.0
        and abs(pos[-1, 1]) < 21.0
        and 44.0 < pos[-1, 2] < 91.0
        and peak[1] < 0.60
        and max(peak[0], peak[2], peak[3]) < 1.0e-6
    )
    return {
        "passed": outcome,
        "diameter_mm": DIAMETER,
        "thickness_mm": THICKNESS,
        "mass_g": 1000.0 * float(m.body("token").mass[0]),
        "initial_drift_mm": initial_slip,
        "pinch_share": contact_share,
        "median_thumb_index_n": grip.tolist(),
        "other_early_digit_or_palm_n": other,
        "left_index_gap_at_1200_ms_mm": float(gap),
        "left_contact_steps": int(np.count_nonzero(r["penetration_m"][:, 3])),
        "last_contact_ms": float(last / n),
        "palm_contact_ms": float(catch / n),
        "free_ms": float((catch - last - 1) / n),
        "drop_mm": fall,
        "ballistic_residual_um": err,
        "palm_tilt_deg": {
            "last_contact": float(palm_angle[last]),
            "landing": float(palm_angle[catch]),
            "settling": float(palm_angle[1800 * n]),
            "show": float(palm_angle[-1]),
        },
        "final_center_palm_mm": pos[-1].tolist(),
        "final_tilt_deg": tilt,
        "final_drift_mm": quiet,
        "final_support_fraction": support,
        "peak_palm_force_n": float(f[:, 0].max()),
        "palm_mean_normal_n": float(np.mean(f[-300 * n :, 0])),
    }, {"local_mm": pos, "in_contact": contact}


def perform(
    *,
    guard=True,
    saved=None,
    angle=9.0,
    preload=0.38,
    mass=MASS,
    level=False,
    **options,
):
    m = model(mass=mass, **options)
    cmd, path = plan(m, preload=preload, level=level)
    eye = Eye(m, lambda: model(True, mass=mass, **options), saved)
    observations = {}

    def capture(q, tag):
        rgb, R, o = eye.read(q, tag)
        estimate = read_coin(rgb, R, o, palm_pose(m, q), held=LOOK[tag] < 1400)
        observations[tag] = {"ms": LOOK[tag], **estimate}
        if tag in ("pinch", "ready", "reveal") and not estimate["accepted"]:
            raise ValueError("Cannot confirm the coin at " + tag)

    step = round(0.001 / m.opt.timestep)
    try:
        gate = (
            {
                ms * step: (lambda q, key=key: capture(q, key))
                for key, ms in LOOK.items()
            }
            if guard
            else {}
        )
        r = simulate(m, ("token",), initial(angle), cmd, path, guard=gate)
    finally:
        eye.close()
    info, extra = analyze(m, r)
    info.update(
        level_arm=level,
        friction=float(m.geom("token").friction[0]),
        integrator="implicit",
    )
    if guard:
        for key, h in observations.items():
            if h["accepted"]:
                target = r["local"][h["ms"] * step, 22:25] * 1000.0
                h["audit_error_mm"] = float(np.linalg.norm(target - h["palm_mm"]))
        for key in ("crossing", "transfer", "closed", "empty"):
            if observations[key]["accepted"]:
                raise ValueError("Expected occlusion: " + key)
        info["rgb"] = observations
        extra.update(eye.photos)
    return m, r, info, extra


def record(check=False, saved=False, level=False):
    name = "leveldrop" if level else NAME
    mu = 0.45 if level else 0.75
    _, r, info, extra = perform(
        saved=OUT / (name + ".npz") if saved or check else None, level=level, mu=mu
    )
    print(info, flush=True)
    return archive(name, model(True, mu=mu), r, info, extra, check)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--saved", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--level", action="store_true")
    record(**vars(p.parse_args()))
