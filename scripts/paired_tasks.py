"""Retest single-hand skills on the 73-channel T800 without resampling prop states.

The 58-channel model supplies the original Cartesian task plan and dimension
conventions for archived skill metrics. Only the two-Wave model is stepped.
The left Wave maintains a relaxed, gravity-compensated finger posture.
"""

import argparse
import json

import mujoco as mj
import numpy as np
from dual_trial import physical, prove, simulate
from magic_drop_plan import SPREAD
from t800_dual import FROM_SINGLE, LH, NATIVE, NQ, RH, validate
from t800_model import OUT, PALM, build
from t800_plan import sample_plan
from t800_record import SCALES
from t800_trial import HAND, OBJECTS, clip, evaluate, relative, transform

TASKS = tuple(SCALES)
FOLDER = OUT / "paired"


def old_metric_layout(array):
    """Expose just shared channels and the measured free props for old metrics.

    Leave seven unused slots at zero. The independent 73-DOF actuator check
    always runs on the actual, unprojected output.
    """
    result = np.zeros((len(array), 58 + array.shape[1] - NQ))
    result[:, FROM_SINGLE] = array[:, NATIVE]
    result[:, HAND] = array[:, RH]
    result[:, 58:] = array[:, NQ:]
    return result


def setup(task, visual=True):
    # The vendor soft-stop time constant permits excursions beyond the
    # rated joint interval. The little finger's palm hinge needs a larger
    # buffer at 1 kHz. Joint ranges and position gains are unchanged.
    m = validate(build(task, visual))
    np.testing.assert_array_equal(m.jnt_margin[LH], m.jnt_margin[RH])
    np.testing.assert_array_equal(m.jnt_solref[LH], m.jnt_solref[RH])
    return m


def run(name):
    task = "pen" if name == "pen100" else name
    m = setup(task, False)
    base = build(task, False, dual=False)
    q, u, a = clip(task, 100 if name == "pen100" else 10)
    if task == "toss":
        # Keep a slight flexion reserve during the coin launch.
        u = u.copy()
        u[:, 17] = np.maximum(u[:, 17], 0.025)
        bend = [4, 7, 8, 11, 12, 15, 16, 20, 21]
        u[:, bend] = np.maximum(u[:, bend], 0.023)
    ticks = round(len(u) * m.opt.timestep * 1000.0)
    knots = sample_plan(base, task, ticks, SCALES[name])
    plan = np.zeros((3, ticks + 1, NQ))
    plan[:, :, NATIVE] = knots[:, :, FROM_SINGLE]
    d = mj.MjData(m)
    d.qpos[:NQ] = plan[0, 0]
    d.qpos[RH] = q[:22]
    d.qpos[LH] = SPREAD
    mj.mj_kinematics(m, d)
    b = d.body(PALM)
    d.qpos[NQ:] = transform(b.xpos, b.xmat.reshape(3, 3), q)[22:]
    mj.mj_forward(m, d)
    hold = SPREAD + d.qfrc_bias[LH] / m.actuator_gainprm[22:44, 0]
    cmd = np.c_[u, np.tile(hold, (len(u), 1))]
    r = simulate(m, d, plan, cmd, objects=OBJECTS[task])
    checks = physical(
        m, r, groups=("right_self", "right_object", "between_props", "other")
    )
    states = old_metric_layout(r["qpos"])
    h = r["palm"][:, 0]
    # For the old task scores the seven absent OEM channels carry no data.
    data = {
        "qpos": states,
        "qvel": old_metric_layout(r["qvel"]),
        "local": relative(states, h),
        "palm": h,
        "torque_nm": old_metric_layout(r["torque_nm"]),
        "normal_n": r["loads"],
        "contact": r["loads"].sum(-1) > 0.005,
        "plan": knots,
        "clip_count": np.r_[r["clip_count"]],
        "ctrl": cmd[:, :22],
        "penetration_m": r["overlap_m"],
    }
    stats = evaluate(base, task, data, a)
    keys = (
        "motion_passed",
        "hold_passed",
        "held_final500",
        "palm_relative_span_mm",
        "arm_travel_mm",
        "toss",
        "walk",
        "turns",
        "valid_turns",
        "angle_deg",
        "min_outline_mm",
        "min_depth_mm",
        "index_transfer_ok",
        "sat_overlap_mm",
    )
    report = {
        "task": name,
        "origin": "simulation",
        "finger_limit_solref": m.jnt_solref[RH[0]].tolist(),
        "finger_limit_margin_rad": m.jnt_margin[RH].tolist(),
        "left": "relaxed hold",
        "passed": bool(
            checks["actuator_checks"] and stats["passed"] and not r["other_contacts"]
        ),
        "body_mass_kg": float(m.body("LINK_BASE").subtreemass[0]),
        **checks,
        **{k: stats[k] for k in keys if k in stats},
    }
    print(
        name,
        report["passed"],
        checks["actuator_checks"],
        stats["motion_passed"],
        stats["hold_passed"],
        stats["physical_limits_ok"],
        checks["speed_fraction"],
        checks["other_contacts"],
        report.get("turns"),
        flush=True,
    )
    return task, r, report


def record(name, check=False):
    task, r, report = run(name)
    if not report["passed"]:
        raise ValueError(report)
    prove(setup(task), r["qpos"], r["ctrl"])
    body = json.dumps(report, indent=2, allow_nan=False) + "\n"
    archive = FOLDER / (name + ".npz")
    if check:
        assert body == archive.with_suffix(".json").read_text()
        with np.load(archive) as src:
            for k in ("qpos", "ctrl", "dt"):
                np.testing.assert_array_equal(r[k], src[k])
    else:
        FOLDER.mkdir(parents=True, exist_ok=True)
        temp = archive.with_suffix(".part.npz")
        np.savez_compressed(temp, qpos=r["qpos"], ctrl=r["ctrl"], dt=r["dt"])
        temp.replace(archive)
        archive.with_suffix(".json").write_text(body)
    print(name, "73 actuator replay OK", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tasks", nargs="*")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    for name in args.tasks or TASKS:
        if name not in TASKS:
            p.error("Unknown task " + name)
        record(name, args.check)
