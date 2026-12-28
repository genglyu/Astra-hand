"""Paired mono-vs-blind trials. Keep camera, workspace, block and grasp identical."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from chop_camera import Camera, estimate
from chop_model import CACHE, OUT
from chop_trial import BALANCED, LANDING, Station, evaluate, motion, reference
from t800_trial import HAND

ST = None
FINGERS = {
    "thumb": slice(0, 5),
    "index": slice(5, 9),
    "middle": slice(9, 13),
    "ring": slice(13, 17),
    "pinky": slice(17, 22),
}


def ablate(s, which):
    """Change only motor targets. Never disable geometry, gravity or contacts."""
    drive = motion(s.ctrl)
    if which == "no_pressure":
        return motion(s.ctrl, (1.0, 0.0, 0.0, 0.0))
    if which == "no_preload":
        return np.clip(
            drive - s.ctrl["u"] + s.ctrl["q"][:22], s.ctrl["lo"], s.ctrl["hi"]
        )
    if which == "hold_all":
        drive[:] = drive[0]
    if which.startswith("hold_") and which != "hold_all":
        indices = FINGERS[which[5:]]
        drive[:, indices] = drive[0, indices]
    if which.startswith("relax_"):
        indices = FINGERS[which[6:]]
        drive[:, indices] += (s.ctrl["q"][:22] - s.ctrl["u"])[indices]
        drive = np.clip(drive, s.ctrl["lo"], s.ctrl["hi"])
    if which.startswith("retract_"):
        from chop_design import Fit
        from chop_plan import smooth

        # Withdraw the distal ring contact along its initial surface normal.
        # This is a target distance at the initial Jacobian, not a command
        # for the actual separation. Both sticks can move with the fingers.
        idx = FINGERS["ring"]
        _, jac = Fit().measure(s.ctrl["x"])
        g = jac[2, idx]
        amount = float(which.split("_")[1])
        dq = amount * g / (g @ g)
        t = np.arange(len(drive) // 4) * 2.0
        drive[:, idx] += smooth((t - 180) / 440).repeat(4)[:, None] * dq
        drive = np.clip(drive, s.ctrl["lo"], s.ctrl["hi"])
    return drive


def init(plan, setup):
    global ST
    ST = {
        "standard": Station(plan),
        "slow": Station(plan, slow=True),
        "landing": Station(plan, **LANDING),
        "balanced": Station(plan, **BALANCED),
    }
    if setup == "envelope":
        for grams in (3, 8, 10, 12):
            ST[f"mass{grams}"] = Station(plan, weight=grams * 0.001, **BALANCED)


def case(row):
    j, setup, offset, shift, mu = row
    if shift is None:
        return {
            "index": j,
            "mode": setup,
            "start_offset_mm": offset,
            "passed": False,
            "reason": "no detection",
        }
    if np.linalg.norm(shift) > 0.019:
        return {
            "index": j,
            "mode": setup,
            "start_offset_mm": offset,
            "passed": False,
            "reason": "out of bounds",
        }
    variant, _, detail = setup.partition("_")
    s = ST["balanced"] if variant == "yaw" else ST.get(variant, ST["standard"])
    s.cube_yaw_deg = float(detail) if variant == "yaw" else 0.0
    if setup.startswith("ablate_"):
        s.fingers = ablate(s, setup[7:])
    s.m.geom("morsel").friction[0] = mu
    d = s.run(offset, shift)
    r = evaluate(s.m, d)
    out = {
        k: r[k]
        for k in (
            "passed",
            "physical_limits_ok",
            "rise_mm",
            "goal_error_mm",
            "above_1mm_ms",
            "position_estimate_error_mm",
            "human_grip_criteria",
            "continuous_grip_above_1mm",
            "max_rotation_deg",
            "start_offset_mm",
            "peak_speed_fraction",
        )
    }
    out.update(
        index=j,
        mode=setup,
        coefficient=mu,
        peak_block_n=max(r["peak_on_block_n"]),
        command_shift_m=np.asarray(shift).tolist(),
        pose_passed=r["passed"] and r["max_rotation_deg"] <= 20.0,
        tip_depth_mm=r["penetration_mm"][2],
        last_grip_ms=r["last_grip_ms"],
        table_ms=r["destination_table_ms"],
        min_tip_clearance_mm=float(
            (d["tips"][:, :, 2].min() - d["table"][2]) * 1e3 - 4
        ),
        sticks_on_table_n=r["sticks_on_table_n"],
    )
    if setup.startswith("ablate_"):
        travel = np.diff(d["qpos"][:, HAND], axis=0)
        work = np.abs(d["torque_nm"][:, HAND] * travel)
        out.update(
            mean_carry_load_n=d["normal_n"][3000:6400, :2, :].mean(0).tolist(),
            ring_contact_fraction_preclose=float(
                (d["normal_n"][1300:1700, 0, 4] > 0.005).mean()
            ),
            ring_contact_fraction_1500_3200=float(
                (d["normal_n"][3000:6400, 0, 4] > 0.005).mean()
            ),
            finger_abs_work_j=[float(work[:, idx].sum()) for idx in FINGERS.values()],
            finger_travel_rad=[
                float(np.abs(travel[:, idx]).sum()) for idx in FINGERS.values()
            ],
            finger_command_rad=[
                float(np.abs(np.diff(s.fingers[:, idx], axis=0)).sum())
                for idx in FINGERS.values()
            ],
        )
    return out


def benchmark(n, jobs, seed, setup, spread=12.0):
    rng = np.random.default_rng(seed)
    xy = rng.uniform(-spread, spread, (n, 2))
    phi = rng.uniform(-np.pi, np.pi, n)
    surfaces = rng.uniform(0.35, 0.8, n)
    radius_error = rng.uniform(0.0, 2.0, n)
    plan = reference()
    s = Station(plan, visual=True)
    eye = Camera(s.m)
    tests = []
    filters = []
    try:
        for j, offset in enumerate(xy):
            s.cube_yaw_deg = 0.0
            read, p = s.locate(offset, eye)
            shift = None if read is None else (read["center"] - s.prior)[:2]
            if setup == "paired":
                tests.append((j, "blind", offset.tolist(), [0.0, 0.0], 0.68))
                tests.append((j, "left_rgb", offset.tolist(), shift, 0.68))
                if read is not None:
                    # Cover the left part of the silhouette without changing
                    # its location. A malformed mask must not produce a pose.
                    mask = p["rgb"].copy()
                    x = round(read["uv"][0] - 8)
                    mask[:, :x] = 0
                    filt = estimate(mask, p["rotation"], p["camera"], s.prior, s.Z)
                    filters.append({"index": j, "accepted": filt is not None})
            elif setup == "envelope":
                tests.append((j, "balanced_nominal", offset.tolist(), shift, 0.68))
                for grams in (3, 8, 10, 12):
                    tests.append((j, f"mass{grams}", offset.tolist(), shift, 0.68))
                for angle in (-8.0, -3.0, 3.0, 8.0):
                    s.cube_yaw_deg = angle
                    # The detector still assumes the nominal yaw and has to
                    # infer the translation again, from this new exposure.
                    read, _ = s.locate(offset, eye)
                    est = None if read is None else (read["center"] - s.prior)[:2]
                    tests.append((j, f"yaw_{angle:+g}", offset.tolist(), est, 0.68))
            elif setup == "balance":
                unit = np.array([np.cos(phi[j]), np.sin(phi[j])])
                for name in ("landing", "balanced"):
                    for radius, mu, label in [
                        (2.0, 0.68, "2mm"),
                        (radius_error[j], surfaces[j], "mixed"),
                        (3.0, surfaces[j], "3mm"),
                    ]:
                        noisy = None if shift is None else shift + unit * radius * 0.001
                        tests.append(
                            (j, name + "_" + label, offset.tolist(), noisy, float(mu))
                        )
                for mu in (0.35, 0.50, 0.68, 0.80):
                    tests.append(
                        (j, f"balanced_mu{mu:.2f}", offset.tolist(), shift, mu)
                    )
            elif setup == "validation":
                # Every perturbation is shared between designs. The perturbed
                # estimate is passed to the arm, never used to spawn the cube.
                unit = np.array([np.cos(phi[j]), np.sin(phi[j])])
                for name in ("standard", "landing"):
                    for mu in (0.35, 0.50, 0.68, 0.80):
                        tests.append(
                            (j, f"{name}_mu{mu:.2f}", offset.tolist(), shift, mu)
                        )
                    for radius, mu, label in [
                        (2.0, 0.68, "2mm"),
                        (radius_error[j], surfaces[j], "mixed"),
                    ]:
                        noisy = None if shift is None else shift + unit * radius * 0.001
                        tests.append(
                            (j, name + "_" + label, offset.tolist(), noisy, float(mu))
                        )
            elif setup in ("ablation", "supports", "retraction"):
                keys = (
                    "full",
                    "no_pressure",
                    "no_preload",
                    "hold_all",
                    *("hold_" + k for k in FINGERS),
                )
                if setup == "supports":
                    keys = ("full", *("relax_" + k for k in FINGERS))
                if setup == "retraction":
                    keys = (
                        "full",
                        *("retract_" + str(k) for k in (1, 2, 3, 4, 5, 6, 8, 10)),
                    )
                for key in keys:
                    tests.append((j, "ablate_" + key, offset.tolist(), shift, 0.68))
            elif setup == "sensitivity":
                unit = np.array([np.cos(phi[j]), np.sin(phi[j])])
                for name in ("standard", "slow"):
                    for radius in (0.0, 0.5, 1.0, 2.0, 3.0):
                        bias = unit * radius * 0.001
                        tests.append(
                            (
                                j,
                                f"{name}_{radius:.1f}mm",
                                offset.tolist(),
                                None if shift is None else shift + bias,
                                0.68,
                            )
                        )
                    for mu in (0.35, 0.50, 0.80):
                        tests.append(
                            (j, f"{name}_mu{mu:.2f}", offset.tolist(), shift, mu)
                        )
            else:
                for mu in (0.35, 0.50, 0.68, 0.80):
                    tests.append((j, f"mu{mu:.2f}", offset.tolist(), shift, mu))
    finally:
        eye.close()
    print("measured images", n, "rollouts", len(tests), "seed", seed, flush=True)
    rows = []
    with ProcessPoolExecutor(jobs, initializer=init, initargs=(plan, setup)) as pool:
        for j, r in enumerate(pool.map(case, tests, chunksize=1)):
            rows.append(r)
            if (j + 1) % 32 == 0:
                print("completed", j + 1, "of", len(tests), flush=True)
    stats = {}
    for k in sorted({r["mode"] for r in rows}):
        data = [r for r in rows if r["mode"] == k]
        pos = [
            r["position_estimate_error_mm"]
            for r in data
            if "position_estimate_error_mm" in r
        ]
        goal = [r["goal_error_mm"] for r in data if r["passed"]]
        force = [r["peak_block_n"] for r in data if "peak_block_n" in r]
        stats[k] = {
            "tests": len(data),
            "success": sum(r["passed"] for r in data),
            "pose_success": sum(r.get("pose_passed", False) for r in data),
            "rejected": sum("reason" in r for r in data),
            "lift65": sum(r.get("rise_mm", 0) > 65.0 for r in data),
            "p50_p95_max_peak_block_n": np.percentile(force, [50, 95, 100]).tolist()
            if force
            else None,
            "p50_p95_max_initial_mm": np.percentile(pos, [50, 95, 100]).tolist()
            if pos
            else None,
            "p50_p95_max_goal_success_mm": np.percentile(goal, [50, 95, 100]).tolist()
            if goal
            else None,
        }
    return {
        "seed": seed,
        "samples": n,
        "xy_uniform_plus_minus_mm": spread,
        "regime": setup,
        "mask_challenges": len(filters),
        "mask_accepted": sum(f["accepted"] for f in filters),
        "stats": stats,
        "results": rows,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=10)
    p.add_argument("--n", type=int, default=96)
    p.add_argument("--seed", type=int, default=906118)
    p.add_argument("--spread", type=float, default=12.0)
    p.add_argument(
        "--mode",
        choices=[
            "paired",
            "friction",
            "sensitivity",
            "ablation",
            "validation",
            "balance",
            "supports",
            "retraction",
            "envelope",
        ],
        default="paired",
    )
    p.add_argument("--scratch", action="store_true")
    a = p.parse_args()
    result = benchmark(a.n, a.jobs, a.seed, a.mode, a.spread)
    print(result["stats"], flush=True)
    folder = CACHE if a.scratch else OUT
    folder.mkdir(exist_ok=True, parents=True)
    (folder / (a.mode + ".json")).write_text(json.dumps(result, indent=2) + "\n")
