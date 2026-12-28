"""Record the same off-axis pick twice, changing only arm alignment."""

import argparse
import json

import numpy as np
from chop_camera import Camera, estimate, free_pose
from chop_loads import reconstruct
from chop_model import OUT
from chop_record import OFFSET, meta
from chop_trial import BALANCED, Station
from chop_yaw import control
from PIL import Image
from scipy.spatial.transform import Rotation
from t800_record import prove
from t800_trial import initial

MODES = ("translate", "align")
ANGLE = 8.0
COLUMNS = (
    "qpos",
    "ctrl",
    "center",
    "goal",
    "table",
    "dt",
    "clearance_mm",
    "height_mm",
    "contact_force",
    "tips",
)
PHOTO = OUT / "angled.png"


def stamps():
    return np.union1d(np.arange(0, 4420, 40), np.arange(1200, 1680, 10))


def exposure(s, check):
    if check:
        d = initial(s.m, s.opening(OFFSET), s.plan)
        eye = d.body("LINK_O2S_LEFT_RGB")
        rgb = np.asarray(Image.open(PHOTO))
        R = eye.xmat.reshape(3, 3).copy()
        org = eye.xpos.copy()
    else:
        camera = Camera(s.m)
        try:
            _, photo = s.locate(OFFSET, camera)
        finally:
            camera.close()
        rgb = photo["rgb"]
        R = photo["rotation"]
        org = photo["camera"]
        Image.fromarray(rgb).save(PHOTO)
    args = (rgb, R, org, s.prior, s.Z)
    fit = free_pose(*args)
    if fit is None:
        raise RuntimeError("An identifiable contour is required for the comparison")
    return fit, estimate(*args) is not None


def mechanics(scene, run):
    # Recompute all wrenches without feeding any of them to the policy.
    z = reconstruct(scene.m, run["qpos"], run["ctrl"])
    assert np.max(np.abs(z["residual"])) < 1e-4
    loads = z["wrench"][:, 2, :2]
    obj = run["qpos"][:-1, -7:]
    R = Rotation.from_quat(obj[:, 3:], scalar_first=True).inv().as_matrix()
    local = np.einsum("tij,tkj->tki", R, z["points"][:, 2, :2, :] - obj[:, None, :3])
    return {
        "vertical_n": loads[:, :, 2],
        "moment_nm": loads[:, :, 3:],
        "contact_local_mm": local * 1000,
    }


def record(check=False):
    OUT.mkdir(exist_ok=True, parents=True)
    scene = Station(visual=True, **BALANCED)
    scene.cube_yaw_deg = ANGLE
    fit, fixed = exposure(scene, check)
    start = None
    fingers = None
    for key in MODES:
        shift, yaw = control(fit, scene.prior, key)
        run = scene.run(OFFSET, shift, yaw)
        report = meta(scene.m, run)
        assert report["physical_limits_ok"]
        assert report["passed"] == (key == "align")
        if start is not None:
            np.testing.assert_array_equal(start, run["qpos"][0])
            np.testing.assert_array_equal(fingers, run["ctrl"][:, :22])
        start = run["qpos"][0]
        fingers = run["ctrl"][:, :22]
        prove(scene.m, run["qpos"], run["ctrl"])
        transfer = mechanics(scene, run)
        v = transfer["vertical_n"]
        report.update(
            mode=key,
            yaw_start_deg=ANGLE,
            yaw_estimate_deg=fit["yaw_deg"],
            yaw_command_deg=yaw,
            contour_rms_px=fit["error_px"],
            fixed_accepted=fixed,
            contact_local_mm_1280ms=transfer["contact_local_mm"][2 * 1280].tolist(),
            mean_vertical_n_1435_1445ms=v[2870:2890].mean(0).tolist(),
        )
        data = {k: run[k] for k in COLUMNS}
        data.update(transfer, outline=fit["outline"], uv=fit["uv"])
        path = OUT / (key + ".npz")
        info = OUT / (key + ".json")
        if check:
            assert report == json.loads(info.read_text())
            with np.load(path) as z:
                for k, value in data.items():
                    np.testing.assert_array_equal(value, z[k])
        else:
            info.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            np.savez_compressed(path, **data)
        print(
            key,
            "yaw",
            round(yaw, 2),
            "deg, rise",
            round(report["rise_mm"], 2),
            "mm, checked",
            len(run["ctrl"]),
            "steps",
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    record(args.check)
