"""Measure actual contact wrenches and repeat with each set of commands held fixed."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import mujoco as mj
import numpy as np
from demo import OUT, profile, simulate
from fruit import FINGER_DOF, PERIOD, motion_args, play, specimen
from hand import model
from weighted import OUTPUT, build

FINGERS = tuple(FINGER_DOF)
DIGITS = ("hand", *FINGERS)
CASES = [
    ((), False),
    *(((f,), False) for f in FINGERS),
    (("thumb", "index"), False),
    (("thumb",), True),
    (("index",), True),
    (("thumb", "index"), True),
]


def contact_history(m, data):
    q, u = data["qpos"], data["ctrl"]
    n = len(u)
    d = mj.MjData(m)
    d.qpos[:] = q[0]
    gid = m.geom("skin").id
    item = m.body("item").id
    groups = [
        DIGITS.index(m.body(b).name.split("_")[1])
        if m.body(b).name.startswith("right_")
        else -1
        for b in m.geom_bodyid
    ]
    moment = np.zeros((n, len(DIGITS)))
    collisions = np.zeros((n, len(DIGITS), len(DIGITS)))
    total = np.zeros((n, 6))
    normal = np.zeros_like(moment)
    loads = np.zeros((n, m.nbody))
    # Store the largest normal contact of each digit and its world-space position.
    strongest = np.zeros((n, len(DIGITS), 4))
    force = np.zeros(6)
    error = 0.0
    for i, cmd in enumerate(u):
        d.ctrl[:] = cmd
        mj.mj_step(m, d)
        for index, c in enumerate(d.contact):
            if c.efc_address < 0:
                continue
            if gid not in c.geom:
                a, b = sorted((groups[c.geom1], groups[c.geom2]))
                collisions[i, a, b] += max(d.efc_force[c.efc_address], 0.0)
                continue
            # MuJoCo reports the wrench on geom 2 in the contact basis.
            sign = 1 if c.geom2 == gid else -1
            other = c.geom1 if sign == 1 else c.geom2
            digit = groups[other]
            mj.mj_contactForce(m, d, index, force)
            basis = c.frame.reshape(3, 3).T * sign
            f = basis @ force[:3]
            tau = basis @ force[3:] + np.cross(c.pos - d.xipos[item], f)
            normal[i, digit] += max(force[0], 0.0)
            loads[i, m.geom_bodyid[other]] += max(force[0], 0.0)
            if force[0] > strongest[i, digit, 3]:
                strongest[i, digit, :3] = c.pos
                strongest[i, digit, 3] = force[0]
            moment[i, digit] += tau[0]
            total[i, :3] += tau
            total[i, 3:] += f
        # A free single-body object has its subtree COM exactly at its own COM.
        mj.mj_rnePostConstraint(m, d)
        error = max(error, float(np.abs(total[i] - d.cfrc_ext[item]).max()))
    if error > 1e-9:
        raise AssertionError(f"Contact wrench mismatch {error}")
    np.testing.assert_allclose(normal, data["normal_n"], atol=1e-10)
    np.testing.assert_allclose(d.qpos, q[-1], atol=1e-10)
    return moment, collisions, error, loads, strongest


def phase_data(m, data, *, record=None):
    moment, collisions, err, loads, strongest = contact_history(m, data)
    if record is not None:
        np.savez_compressed(
            record,
            names=[m.body(j).name for j in range(m.nbody)],
            force_by_link_n=loads,
            strongest_xyz_n=strongest,
            digits=DIGITS,
        )
    q = data["qpos"]
    start = int(data["settle_steps"])
    stop = int(data["stop_steps"])
    report = {"max_wrench_residual": err}
    for a, b, phase in [
        (0, start, "grasp"),
        (start, stop, "turn"),
        (stop, len(moment), "hold"),
    ]:
        force = data["normal_n"][a:b]
        disp = np.abs(np.diff(q[a : b + 1, :22], axis=0)).sum(0)
        delta = np.degrees(disp)
        item = {
            "duration_ms": b - a,
            "contacts": {},
            "joint_travel_deg": {},
            "digit_collisions_ms": {},
        }
        for j, name in enumerate(DIGITS):
            f = force[:, j]
            tau = moment[a:b, j]
            item["contacts"][name] = {
                "ms_gt_10mN": int((f > 0.01).sum()),
                "peak_n": float(f.max()),
                "normal_impulse_Ns": float(f.sum() * 0.001),
                # N m x 1 ms per sample = mN m s.
                "positive_mNms": float(np.maximum(tau, 0).sum()),
                "negative_mNms": float(np.minimum(tau, 0).sum()),
                "net_mNms": float(tau.sum()),
            }
            if name in FINGER_DOF:
                item["joint_travel_deg"][name] = float(delta[FINGER_DOF[name]].sum())
            for k in range(j + 1, len(DIGITS)):
                hit = int((collisions[a:b, j, k] > 0.01).sum())
                if hit:
                    item["digit_collisions_ms"][name + "_" + DIGITS[k]] = hit
        item["links"] = {
            m.body(j).name: {
                "ms_gt_10mN": int((f > 0.01).sum()),
                "peak_n": float(f.max()),
                "normal_impulse_Ns": float(f.sum() * 0.001),
            }
            for j, f in enumerate(loads[a:b].T)
            if np.any(f > 0.0)
        }
        if phase == "turn":
            # Include a stronger 0.1 N threshold to separate sustained load from grazing hits.
            item["cycles_gt_100mN_ms"] = {
                name: (force[:, j].reshape(-1, PERIOD) > 0.1).sum(1).tolist()
                for j, name in enumerate(DIGITS)
            }
        report[phase] = item
    return report, moment


def evaluate(job):
    kind, version, frozen, early = job
    m = specimen(kind)
    spec = profile(kind + "_" + version) if version != "original" else None
    r, data = play(kind, m=m, **motion_args(spec), freeze=frozen, before_grip=early)
    folder = OUTPUT / version if version != "original" else OUTPUT
    if not frozen:
        folder.mkdir(exist_ok=True, parents=True)
    detail, torque = phase_data(
        m, data, record=None if frozen else folder / (kind + "_links.npz")
    )
    if not frozen:
        np.savetxt(
            folder / (kind + "_torque.csv"),
            np.column_stack((np.arange(len(torque)), torque)),
            delimiter=",",
            comments="",
            header="tick_ms," + ",".join(f"{name}_Nm" for name in DIGITS),
            fmt="%.10g",
        )
    key = ("open_" if early else "hold_") + "_".join(frozen) if frozen else "baseline"
    return kind, version, key, {"result": r, **detail}


def pen_contacts(m, data):
    d = mj.MjData(m)
    d.qpos[:] = data["qpos"][0]
    gid = m.geom("barrel").id
    loads = np.zeros((len(data["ctrl"]), len(FINGERS)))
    for i, u in enumerate(data["ctrl"]):
        d.ctrl[:] = u
        mj.mj_step(m, d)
        for c in d.contact:
            if c.efc_address < 0 or gid not in c.geom:
                continue
            other = c.geom1 if c.geom2 == gid else c.geom2
            name = m.body(m.geom_bodyid[other]).name.split("_")[1]
            if name in FINGERS:
                loads[i, FINGERS.index(name)] += max(0.0, d.efc_force[c.efc_address])
    np.testing.assert_allclose(d.qpos, data["qpos"][-1], rtol=0, atol=1e-10)
    return loads


def toss_sample(shift):
    m = model()
    r, data = simulate("flip", m, offset_mm=shift)
    hold, smaller = simulate("flip", m, offset_mm=shift, simple=True)
    target = smaller["ctrl"].copy()
    target[295:, 5:9] = target[139, 5:9]
    both, _ = simulate("flip", m, replay=(data["qpos"][0], target))
    return {
        "offset_mm": shift,
        "original": r["passed"],
        "no_middle_catch": hold["passed"],
        "no_index_middle_catch": both["passed"],
        "max_pen_state_delta": float(
            np.abs(data["qpos"][:, 22:] - smaller["qpos"][:, 22:]).max()
        ),
        "original_deg": float(
            np.rad2deg(np.abs(np.diff(data["qpos"][:, :22], axis=0))).sum()
        ),
        "simple_deg": float(
            np.rad2deg(np.abs(np.diff(smaller["qpos"][:, :22], axis=0))).sum()
        ),
    }


def pen_roles():
    """Pair the saved motor actions with one-finger holds, including brief toss contacts."""
    recordings = {}
    for name in ("charge", "weighted", "flip"):
        weighted = name == "weighted"
        folder = OUTPUT if weighted else OUT
        m = build() if weighted else model()
        task = "charge" if weighted else name
        with np.load(folder / (name + ".npz")) as d:
            u, q, start = d["ctrl"], d["qpos"], int(d["settle_steps"])
        baseline, data = simulate(task, m, replay=(q[0], u))
        np.testing.assert_allclose(data["qpos"], q, atol=1e-10, rtol=0)
        loads = pen_contacts(m, data)
        row = {"baseline": baseline, "after_settle_ms": start, "fingers": {}}
        for j, (digit, sl) in enumerate(FINGER_DOF.items()):
            changed = u.copy()
            changed[start:, sl] = u[start - 1, sl]
            summary, trial = simulate(task, m, replay=(q[0], changed))
            np.testing.assert_array_equal(q[: start + 1], trial["qpos"][: start + 1])
            item = {
                "moving": bool(np.any(changed != u)),
                "ms_gt_10mN": int((loads[:, j] > 0.01).sum()),
                "peak_n": float(loads[:, j].max()),
                "contact_ms": int((data["contacts"][:, j] > 0).sum()),
                "contact_after_settle_ms": int((data["contacts"][start:, j] > 0).sum()),
                "hold": summary,
            }
            if name == "flip":
                for phase, period in (
                    ("no_launch", slice(140, 295)),
                    ("no_catch", slice(295, None)),
                ):
                    item[phase + "_ms_gt_10mN"] = int((loads[period, j] > 0.01).sum())
                    changed = u.copy()
                    changed[period, sl] = u[139, sl]
                    item[phase], _ = simulate(task, m, replay=(q[0], changed))
            row["fingers"][digit] = item
        recordings[name] = row
    return recordings


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument("--jobs", type=int, default=10)
    opt = arg.parse_args()
    versions = {"apple": ("original", "simple", "five"), "ball": ("original", "simple")}
    tests = [
        (k, small, group, early)
        for k in versions
        for small in versions[k]
        for group, early in CASES
    ]
    records = {kind: {v: {} for v in versions[kind]} for kind in versions}
    with ProcessPoolExecutor(max_workers=opt.jobs) as pool:
        for kind, version, key, row in pool.map(evaluate, tests):
            records[kind][version][key] = row
            print(
                kind,
                version,
                key,
                round(row["result"]["turns"], 4),
                row["result"]["passed"],
                flush=True,
            )
        grid = list(pool.map(toss_sample, np.round(np.linspace(-1, 1, 81), 4).tolist()))
    records["pens"] = pen_roles()
    records["pens"]["flip"]["offset_checks"] = grid
    (OUTPUT / "roles.json").write_text(json.dumps(records, indent=1) + "\n")


if __name__ == "__main__":
    main()
