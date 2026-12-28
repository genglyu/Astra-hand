"""Compare three controllers from exactly the same initial photograph.

The first knows an assumed orientation, the second fits the entire silhouette
and uses only translation, the third also turns the seven-axis arm. Refusals
are counted as failures. Only the simulator and scorer see the actual pose.
"""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from chop_camera import SIZE, Camera, estimate, free_pose, project, silhouette
from chop_model import CACHE, OUT
from chop_trial import BALANCED, Station, evaluate, reference

ANGLES = (-8.0, -3.0, 3.0, 8.0)
MODES = ("fixed", "translate", "align")
MASKS = ("left", "right", "top", "bottom", "middle", "blank")
SCENE = None


def init(plan):
    global SCENE
    SCENE = Station(plan, **BALANCED)


def crop_bounds(prior, R, org):
    u, v = np.round(project(prior, R, org)).astype(int)
    return np.s_[v - 95 : v + 95, u - 95 : u + 95]


def occlusion_test(rgb, R, org, prior, Z):
    pixels = silhouette(rgb, R, org, prior)
    if pixels is None:
        return None
    (u, v) = np.floor(pixels.min(0)).astype(int)
    w, h = np.ceil(pixels.max(0)).astype(int) - [u, v]
    patches = (
        np.s_[:, : u + round(w / 4)],
        np.s_[:, u + w - round(w / 4) :],
        np.s_[: v + round(h / 4), :],
        np.s_[v + h - round(h / 4) :, :],
        np.s_[:, u + round(0.4 * w) : u + round(0.6 * w)],
        np.s_[:, :],
    )
    accepted = []
    sample = rgb.copy()
    for k, region in zip(MASKS, patches, strict=True):
        sample[region] = 0
        if free_pose(sample, R, org, prior, Z) is not None:
            accepted.append(k)
        sample[region] = rgb[region]
    return accepted


def control(read, prior, mode):
    if read is None:
        return None
    return (read["center"] - prior)[:2], read["yaw_deg"] if mode == "align" else 0.0


def trial(scene, offset, mode, read):
    command = control(read, scene.prior, mode)
    if command is None:
        return {"passed": False, "pose_passed": False, "rejected": True}
    shift, yaw = command
    result = evaluate(scene.m, scene.run(offset, shift, yaw))
    metrics = {
        k: result[k]
        for k in (
            "passed",
            "goal_error_mm",
            "rise_mm",
            "max_rotation_deg",
            "peak_speed_fraction",
            "position_estimate_error_mm",
            "physical_limits_ok",
            "human_grip_criteria",
            "continuous_grip_above_1mm",
            "above_1mm_ms",
            "first_grip_ms",
            "last_grip_ms",
            "destination_table_ms",
            "peak_on_block_n",
            "penetration_mm",
        )
    }
    metrics.update(
        rejected=False,
        shift_mm=(1000 * shift).tolist(),
        yaw_command_deg=yaw,
        pose_passed=result["passed"] and result["max_rotation_deg"] <= 20.0,
    )
    return metrics


def run(row):
    record, frame, R, org = row
    scene = SCENE
    # Keep only the estimator's input region in the archive. The pixels
    # outside this region cannot affect either vision algorithm.
    rgb = np.zeros((*SIZE[::-1], 3), np.uint8)
    rgb[crop_bounds(scene.prior, R, org)] = frame
    args = (rgb, R, org, scene.prior, scene.Z)
    fixed = estimate(*args)
    fit = free_pose(*args)
    record["occlusion_accepts"] = occlusion_test(*args)
    record["yaw_estimate_deg"] = None if fit is None else fit["yaw_deg"]
    record["contour_rms_px"] = None if fit is None else fit["error_px"]
    scene.cube_yaw_deg = record["yaw_deg"]
    scene.m.geom("morsel").friction[0] = record["mu"]
    record["trials"] = {
        k: trial(scene, record["offset_mm"], k, fixed if k == "fixed" else fit)
        for k in MODES
    }
    return record


def summary(rows):
    def errors(data):
        return np.percentile(data, [50, 95, 100]).tolist() if data else None

    result = {"samples": len(rows)}
    for k in MODES:
        test = [row["trials"][k] for row in rows]
        result[k] = {
            "accepted": sum(not t["rejected"] for t in test),
            "lift65": sum(t.get("rise_mm", 0.0) >= 65 for t in test),
            "passed": sum(t["passed"] for t in test),
            "pose_passed": sum(t["pose_passed"] for t in test),
            "p50_p95_max_goal_mm": errors(
                [t["goal_error_mm"] for t in test if t["pose_passed"]]
            ),
        }
    result["p50_p95_max_yaw_error_deg"] = errors(
        [
            abs(row["yaw_estimate_deg"] - row["yaw_deg"])
            for row in rows
            if row["yaw_estimate_deg"] is not None
        ]
    )
    result["p50_p95_max_position_error_mm"] = errors(
        [
            row["trials"]["align"]["position_estimate_error_mm"]
            for row in rows
            if row["yaw_estimate_deg"] is not None
        ]
    )
    result["mask_tests"] = len(MASKS) * sum(
        row["occlusion_accepts"] is not None for row in rows
    )
    result["mask_accepted"] = sum(len(row["occlusion_accepts"] or ()) for row in rows)
    return result


def scenarios(n, seed, random_n, random_seed):
    rng = np.random.default_rng(seed)
    for i, xy in enumerate(rng.uniform(-12.0, 12.0, (n, 2))):
        for a in ANGLES:
            yield {
                "index": i,
                "group": f"{a:+g}",
                "offset_mm": xy.tolist(),
                "yaw_deg": a,
                "mu": 0.68,
            }
    rng = np.random.default_rng(random_seed)
    for i in range(random_n):
        yield {
            "index": i,
            "group": "random",
            "offset_mm": rng.uniform(-12.0, 12.0, 2).tolist(),
            "yaw_deg": rng.uniform(-8.0, 8.0),
            "mu": rng.uniform(0.35, 0.80),
        }


def benchmark(n, seed, random_n, random_seed, jobs, folder):
    plan = reference()
    station = Station(plan, visual=True, **BALANCED)
    eye = Camera(station.m)
    scenes = list(scenarios(n, seed, random_n, random_seed))
    frames = []
    try:
        for row in scenes:
            station.cube_yaw_deg = row["yaw_deg"]
            _, photo = station.locate(row["offset_mm"], eye)
            if not frames:
                R = photo["rotation"]
                org = photo["camera"]
                crop = crop_bounds(station.prior, R, org)
            np.testing.assert_array_equal(R, photo["rotation"])
            np.testing.assert_array_equal(org, photo["camera"])
            frames.append(photo["rgb"][crop].copy())
            if len(frames) % 32 == 0:
                print("Images", len(frames), "/", len(scenes), flush=True)
    finally:
        eye.close()
    rows = []
    with ProcessPoolExecutor(jobs, initializer=init, initargs=(plan,)) as pool:
        for r in pool.map(
            run, ((row, img, R, org) for row, img in zip(scenes, frames, strict=True))
        ):
            rows.append(r)
            if len(rows) % 16 == 0:
                print("Completed", len(rows), "/", len(scenes), flush=True)
    stats = {
        k: summary([r for r in rows if r["group"] == k])
        for k in sorted({r["group"] for r in rows})
    }
    report = {
        "n": n,
        "seed": seed,
        "random_n": random_n,
        "random_seed": random_seed,
        "angles": ANGLES,
        "masks": MASKS,
        "stats": stats,
        "total": summary(rows),
        "results": rows,
    }
    folder.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        folder / "yaw_images.npz",
        images=frames,
        rotation=R,
        camera=org,
        prior=station.prior,
        nominal=station.Z,
    )
    (folder / "yaw.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(stats, indent=2), flush=True)


def check(folder=OUT):
    """Replay vision and command generation on every saved crop, including masks."""
    report = json.loads((folder / "yaw.json").read_text())
    rows = report["results"]
    cases = scenarios(*(report[k] for k in ("n", "seed", "random_n", "random_seed")))
    assert report["masks"] == list(MASKS) and report["angles"] == list(ANGLES)
    assert report["total"] == summary(rows)
    for group in {r["group"] for r in rows}:
        assert report["stats"][group] == summary(
            [r for r in rows if r["group"] == group]
        )
    with np.load(folder / "yaw_images.npz") as z:
        R, org, prior, Z = (z[k] for k in ("rotation", "camera", "prior", "nominal"))
        crop = crop_bounds(prior, R, org)
        rgb = np.zeros((*SIZE[::-1], 3), np.uint8)
        for row, case, frame in zip(rows, cases, z["images"], strict=True):
            assert all(row[k] == v for k, v in case.items())
            rgb[crop] = frame
            args = (rgb, R, org, prior, Z)
            fixed = estimate(*args)
            pose = free_pose(*args)
            assert row["occlusion_accepts"] == occlusion_test(*args)
            assert row["yaw_estimate_deg"] == (
                None if pose is None else pose["yaw_deg"]
            )
            for k in MODES:
                t = row["trials"][k]
                action = control(fixed if k == "fixed" else pose, prior, k)
                assert t["rejected"] == (action is None)
                if action is None:
                    assert not t["passed"] and not t["pose_passed"]
                    continue
                offset, angle = action
                assert angle == t["yaw_command_deg"]
                np.testing.assert_array_equal(offset * 1000, t["shift_mm"])
                np.testing.assert_allclose(
                    np.linalg.norm(offset * 1000 - row["offset_mm"]),
                    t["position_estimate_error_mm"],
                )
                assert t["pose_passed"] == (
                    t["passed"] and t["max_rotation_deg"] <= 20.0
                )
                if t["passed"]:
                    assert t["physical_limits_ok"] and t["human_grip_criteria"]
                    assert t["continuous_grip_above_1mm"] and t["goal_error_mm"] < 6.0
                    assert (
                        t["above_1mm_ms"] >= 1500
                        and t["destination_table_ms"] <= t["last_grip_ms"]
                    )
    print(
        "Checked",
        len(rows),
        "images, all occlusions, three command paths and paired scores.",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=32)
    p.add_argument("--seed", type=int, default=409456)
    p.add_argument("--random-n", type=int, default=96)
    p.add_argument("--random-seed", type=int, default=267031)
    p.add_argument("--jobs", type=int, default=10)
    p.add_argument("--scratch", action="store_true")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.check:
        check(CACHE if a.scratch else OUT)
        raise SystemExit
    if min(a.n, a.jobs) < 1 or a.random_n < 0:
        p.error("Use positive samples and jobs, and nonnegative random sample count")
    benchmark(
        a.n, a.seed, a.random_n, a.random_seed, a.jobs, CACHE if a.scratch else OUT
    )
