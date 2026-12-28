"""Paired exposure and force tests after moving the grip 24 mm towards the tail.

The starting arm pose changes with the grip, so photograph both approaches.
For the two long-lever trials only the timed three-joint offset changes.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from chop_camera import SIZE, Camera, free_pose
from chop_design import TAIL_GRIP
from chop_model import CACHE, OUT
from chop_trial import BALANCED, TAIL, Station, evaluate, reference
from chop_yaw import crop_bounds
from t800_trial import HAND

SETUPS = {"balanced": BALANCED, "untrimmed": {**TAIL, "trim": None}, "tail": TAIL}
CONDITIONS = ("nominal", "slippery", "mixed")
CAMS = ("balanced", "tail")
TABLE = None


def scenarios(n, seed):
    rng = np.random.default_rng(seed)
    for i in range(n):
        a = rng.uniform(-np.pi, np.pi)
        yield {
            "index": i,
            "offset_mm": rng.uniform(-12.0, 12.0, 2).tolist(),
            "yaw_deg": rng.uniform(-8.0, 8.0),
            "bias_mm": (
                rng.uniform(0.0, 2.0) * np.array([np.cos(a), np.sin(a)])
            ).tolist(),
            "mu": rng.uniform(0.35, 0.80),
        }


def photograph(s, scenes):
    cam = Camera(s.m)
    images = []
    try:
        for case in scenes:
            s.cube_yaw_deg = case["yaw_deg"]
            _, p = s.locate(case["offset_mm"], cam)
            if not images:
                R = p["rotation"]
                org = p["camera"]
                crop = crop_bounds(s.prior, R, org)
            np.testing.assert_array_equal(p["rotation"], R)
            np.testing.assert_array_equal(p["camera"], org)
            images.append(p["rgb"][crop].copy())
    finally:
        cam.close()
    return np.array(images), R, org


def localize(images, R, org, prior, Z):
    rgb = np.zeros((*SIZE[::-1], 3), np.uint8)
    crop = crop_bounds(prior, R, org)
    for frame in images:
        rgb[crop] = frame
        fit = free_pose(rgb, R, org, prior, Z)
        if fit is None:
            yield None
        else:
            yield {
                "xy_mm": ((fit["center"] - prior)[:2] * 1000.0).tolist(),
                "yaw_deg": fit["yaw_deg"],
                "rmse": fit["error_px"],
            }


def init(plans):
    global TABLE
    TABLE = {
        name: Station(plans["balanced" if name == "balanced" else "tail"], **opts)
        for name, opts in SETUPS.items()
    }


def inputs(case, name, condition):
    camera = "balanced" if name == "balanced" else "tail"
    fit = case[camera]
    mu = {"nominal": 0.68, "slippery": 0.35, "mixed": case["mu"]}[condition]
    if fit is None:
        return None
    shift = np.array(fit["xy_mm"])
    if condition == "mixed":
        shift += case["bias_mm"]
    if np.linalg.norm(shift) > 19.0:
        return None
    return mu, shift, fit["yaw_deg"]


def run(row):
    case, name, condition = row
    action = inputs(case, name, condition)
    r = {"index": case["index"], "profile": name, "condition": condition}
    if action is None:
        return dict(**r, rejected=True, passed=False, pose_passed=False)
    mu, shift, yaw = action
    s = TABLE[name]
    s.m.geom("morsel").friction[0] = mu
    s.cube_yaw_deg = case["yaw_deg"]
    d = s.run(case["offset_mm"], shift * 0.001, yaw)
    result = evaluate(s.m, d)
    for k in (
        "passed",
        "physical_limits_ok",
        "human_grip_criteria",
        "continuous_grip_above_1mm",
        "above_1mm_ms",
        "rise_mm",
        "goal_error_mm",
        "max_rotation_deg",
        "peak_speed_fraction",
        "first_grip_ms",
        "last_grip_ms",
        "destination_table_ms",
        "peak_on_block_n",
        "penetration_mm",
        "tip_motion_mm",
        "shaft_swing_deg",
    ):
        r[k] = result[k]
    hand = d["qpos"][:, HAND]
    du = np.diff(hand, axis=0)
    w = d["torque_nm"][:, HAND] * du
    # Include zeros if the sample slips during this common transport window.
    load = d["contact_force"][3300:6400, :2]
    r.update(
        rejected=False,
        mu=mu,
        shift_mm=shift.tolist(),
        yaw_command_deg=yaw,
        pose_passed=result["passed"] and result["max_rotation_deg"] <= 20.0,
        positive_hand_work_j=float(w.clip(min=0.0).sum()),
        total_finger_motion_rad=float(abs(du).sum()),
        min_normal_n=float(load.min()),
        median_normal_n=float(np.median(load)),
        peak_on_block_n_max=max(result["peak_on_block_n"]),
    )
    return r


def stats(rows):
    by_group = {}
    for key in CONDITIONS:
        for name in SETUPS:
            items = [r for r in rows if r["condition"] == key and r["profile"] == name]
            good = [r for r in items if r["pose_passed"]]
            info = {
                "total": len(items),
                "accepted": sum(not r["rejected"] for r in items),
                "lift65": sum(r.get("rise_mm", 0.0) > 65 for r in items),
                "passed": sum(r["passed"] for r in items),
                "pose_passed": len(good),
            }
            for metric in (
                "goal_error_mm",
                "max_rotation_deg",
                "positive_hand_work_j",
                "total_finger_motion_rad",
                "min_normal_n",
                "median_normal_n",
                "peak_on_block_n_max",
            ):
                info["success_median_" + metric] = (
                    float(np.median([r[metric] for r in good])) if good else None
                )
            by_group[name + "_" + key] = info
    return by_group


def bench(n, seed, jobs, folder):
    scenes = list(scenarios(n, seed))
    plans = {"balanced": reference(), "tail": reference(TAIL_GRIP)}
    photo = {}
    for name in CAMS:
        s = Station(plans[name], visual=True, **SETUPS[name])
        if "prior" not in photo:
            photo.update(prior=s.prior, Z=s.Z)
        np.testing.assert_array_equal(photo["prior"], s.prior)
        np.testing.assert_array_equal(photo["Z"], s.Z)
        frame, R, org = photograph(s, scenes)
        photo[name] = frame
        photo[name + "_R"] = R
        photo[name + "_org"] = org
        for case, fit in zip(
            scenes, localize(frame, R, org, s.prior, s.Z), strict=True
        ):
            case[name] = fit
        print(
            name,
            "accepted",
            sum(c[name] is not None for c in scenes),
            "/",
            n,
            flush=True,
        )
    tasks = [
        (c, name, regime) for c in scenes for regime in CONDITIONS for name in SETUPS
    ]
    results = []
    folder.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(folder / "tail_images.npz", **photo)
    with ProcessPoolExecutor(jobs, initializer=init, initargs=(plans,)) as pool:
        for r in pool.map(run, tasks):
            results.append(r)
            if len(results) % 36 == 0:
                print("Scored", len(results), "/", len(tasks), flush=True)
    summary = stats(results)
    doc = {
        "n": n,
        "seed": seed,
        "plans": SETUPS,
        "scenarios": scenes,
        "stats": summary,
        "results": results,
    }
    (folder / "tail_test.json").write_text(
        json.dumps(doc, indent=2, allow_nan=False) + "\n"
    )
    for k, values in summary.items():
        print(k, values["pose_passed"], "/", values["total"], flush=True)


def check(folder=OUT):
    doc = json.loads((folder / "tail_test.json").read_text())
    rows = doc["results"]
    cases = doc["scenarios"]
    assert doc["plans"] == json.loads(json.dumps(SETUPS))
    assert stats(rows) == doc["stats"]
    assert len(rows) == len(cases) * len(CONDITIONS) * len(SETUPS)
    for known, c in zip(scenarios(doc["n"], doc["seed"]), cases, strict=True):
        assert all(c[k] == v for k, v in known.items())
    with np.load(folder / "tail_images.npz") as z:
        for key in CAMS:
            poses = localize(z[key], z[key + "_R"], z[key + "_org"], z["prior"], z["Z"])
            for c, fit in zip(cases, poses, strict=True):
                assert fit == c[key]
    seen = set()
    for r in rows:
        key = r["index"], r["profile"], r["condition"]
        assert key not in seen
        seen.add(key)
        cmd = inputs(cases[key[0]], *key[1:])
        assert (cmd is None) == r["rejected"]
        if cmd is None:
            assert not r["passed"] and not r["pose_passed"]
            continue
        mu, x, yaw = cmd
        assert (
            r["mu"] == mu
            and r["shift_mm"] == x.tolist()
            and r["yaw_command_deg"] == yaw
        )
        assert r["pose_passed"] == (r["passed"] and r["max_rotation_deg"] <= 20.0)
        if r["passed"]:
            assert (
                r["physical_limits_ok"]
                and r["continuous_grip_above_1mm"]
                and r["human_grip_criteria"]
            )
            assert r["goal_error_mm"] < 6.0 and r["above_1mm_ms"] >= 1500.0
            assert r["last_grip_ms"] >= r["destination_table_ms"]
    print(
        "Verified both starting views, paired arm inputs, grip variants and outcomes for",
        len(rows),
        "trials.",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    p.add_argument("--n", type=int, default=96)
    p.add_argument("--seed", type=int, default=834927)
    p.add_argument("--jobs", type=int, default=10)
    p.add_argument("--scratch", action="store_true")
    a = p.parse_args()
    if min(a.n, a.jobs) < 1:
        p.error("Use positive counts for samples and jobs")
    dst = CACHE if a.scratch else OUT
    if a.check:
        check(dst)
    else:
        bench(a.n, a.seed, a.jobs, dst)
