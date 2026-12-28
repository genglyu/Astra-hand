"""Move a single wrist camera to recover coin position and support height."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from magic_model import OUT
from magic_record import archive, physical
from magic_vision import palm_pose
from nail_coin import perform
from nail_coin_model import O, model
from nail_vision import LOOK, sweep
from scipy.spatial.transform import Rotation
from wrist_coin import brass
from wrist_preflight import require_alignment

NAME = "scanpick"
RAISE = 1.8


def record(*, check=False, saved=False):
    require_alignment(fresh=not (check or saved), nails=True)
    src = np.load(OUT / (NAME + ".npz")) if saved or check else None
    try:
        _, trial, info, data = perform(saved=src, scan=True, surface_mm=RAISE)
    finally:
        if src is not None:
            src.close()
    info["passed"] &= abs(info["height_error_mm"]) < 0.18
    print(info, flush=True)
    return archive(NAME, model(True, surface_mm=RAISE), trial, info, data, check)


def probes():
    """Reprocess recorded pictures, including missing views and FK errors."""
    with np.load(OUT / (NAME + ".npz")) as src:
        m = model(surface_mm=RAISE)
        poses = [palm_pose(m, src["qpos"][4 * t, :58]) for t in LOOK]
        images = [src["wrist_" + str(t)] for t in LOOK]
        truth = src["qpos"][0, 58:61] - [0.0, 0.0, 0.00105]

    def evaluate(rgb=images, p=poses):
        data = sweep(list(zip(rgb, p, strict=True)), O)
        if data["accepted"]:
            error = (data["surface_m"] - truth) * 1000.0
            data.update(
                error_mm=float(np.linalg.norm(error)), height_error_mm=float(error[2])
            )
        return data

    result = {
        "nominal": evaluate(),
        "frozen": evaluate([images[0]] * 3),
        "stationary": evaluate(p=[poses[0]] * 3),
    }
    for i in range(3):
        for label, portion in [("half", 0.5), ("small", 0.1), ("all", 1.0)]:
            frames = [v.copy() for v in images]
            rows, cols = np.nonzero(brass(frames[i]))
            take = cols <= cols.min() + np.ptp(cols) * portion
            frames[i][rows[take], cols[take]] = 0
            result[label + str(i)] = evaluate(frames)
    for key, dp, angle, last in [
        ("offset", 1.0, 0.0, False),
        ("tilt", 0.0, 0.5, False),
        ("last", 1.0, 0.0, True),
    ]:
        adjusted = list(poses)
        for i, (pos, rot) in enumerate(poses):
            if last and i != 2:
                continue
            # Bias the assumed calibration, without moving the target.
            adjusted[i] = (
                pos + rot[:, 0] * dp * 0.001,
                rot @ Rotation.from_euler("y", angle, degrees=True).as_matrix(),
            )
        result[key] = evaluate(p=adjusted)
    return result


def jobs():
    yield "nominal", True, {"surface_mm": RAISE}
    yield "fine", True, {"surface_mm": RAISE, "dt": 0.000125}
    rng = np.random.default_rng(4001)
    for i, h in enumerate(
        (-0.3, 0.3, -0.6, 0.6, -1.0, 1.0, -1.8, 1.8, -2.5, 2.5, -3.0, 3.0)
    ):
        for j in range(2):
            angle = rng.uniform(-np.pi, np.pi)
            shift = (np.r_[np.cos(angle), np.sin(angle)] * (2.0 + 3.0 * j)).tolist()
            params = {
                "surface_mm": h,
                "shift": shift,
                "spin": float(rng.uniform(0.0, 7.5)),
            }
            for active in (False, True):
                yield f"raised_{2 * i + j}", active, params


def case(job):
    key, active, params = job
    row = {"key": key, "scan": active, "settings": params}
    try:
        m, r, stats, _ = perform(scan=active, watch=False, **params)
    except ValueError as e:
        if "Unreliable" not in str(e):
            raise
        row.update(passed=False, refused=True, reason=str(e))
    else:
        checks = physical(m, r)
        row.update(
            {
                k: stats[k]
                for k in (
                    "height_error_mm",
                    "registration_mm",
                    "placement_error_mm",
                    "lift_mm",
                    "peak_tilt_deg",
                    "peak_digit_n",
                    "contacts",
                )
            }
        )
        row.update(
            passed=stats["passed"] and checks["actuator_checks"],
            refused=False,
            actuators=checks["actuator_checks"],
            state_sha256=checks["state_sha256"],
            overlap_mm=checks["peak_overlap_mm"],
        )
    print(
        key,
        active,
        row["passed"],
        round(row.get("height_error_mm", 999), 4),
        flush=True,
    )
    return row


def summary(rows):
    stats = {}
    for flag, key in ((False, "plane"), (True, "moving")):
        group = [
            r for r in rows if r["key"].startswith("raised_") and r["scan"] == flag
        ]
        errors = [abs(r["height_error_mm"]) for r in group if not r["refused"]]
        stats[key] = {
            "count": len(group),
            "pass": sum(r["passed"] for r in group),
            "refuse": sum(r["refused"] for r in group),
            "contact_table": sum(
                r.get("contacts", {}).get("table_hand_steps", 0) > 0 for r in group
            ),
            "median_abs_z_mm": float(np.median(errors)) if errors else None,
            "peak_abs_z_mm": max(errors, default=None),
        }
    return stats


def check_trials():
    data = json.loads((OUT / "scan_trials.json").read_text())
    rows = data["trials"]
    for r, (name, active, params) in zip(rows, jobs(), strict=True):
        assert (r["key"], r["scan"], r["settings"]) == (name, active, params)
    assert (
        rows[0]["state_sha256"]
        == json.loads((OUT / (NAME + ".json")).read_text())["state_sha256"]
    )
    assert rows[0]["passed"] and rows[1]["passed"]
    assert data["summary"] == summary(rows) and data["probes"] == probes()
    for key, o in data["probes"].items():
        if key.startswith(("small", "all", "half", "frozen", "stationary")):
            assert not o["accepted"]
    print(data["summary"])


def trials(workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(case, jobs()))
    data = {"trials": rows, "summary": summary(rows), "probes": probes()}
    (OUT / "scan_trials.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )
    check_trials()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--saved", action="store_true")
    p.add_argument("--trials", action="store_true")
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    if args.trials:
        if args.check:
            check_trials()
        else:
            trials(args.workers)
    else:
        record(check=args.check, saved=args.saved)
