"""Check wrist-camera alignment with two repeatable, empty-hand silhouettes.

Use a clean, dark background, fixed intrinsics and exactly the reference
encoder poses. This is a drift check, not an intrinsic/extrinsic calibration.
"""

import argparse
import json

import numpy as np
from magic_drop_plan import FOLD, SPREAD, plan
from magic_model import OUT, compile_xml, euler
from PIL import Image
from scipy.spatial.transform import Rotation
from t800_model import assemble
from t800_trial import HAND
from wrist_contour import compare
from wrist_sensor import CAM, LOW, SIZE, F, P, R, Reader, attach

OPTICS = (
    ("nominal", [0.0, 0.0, 0.0], 0.0, 1.0),
    ("shift", [0.8, -0.6, 0.0], 0.0, 1.0),
    ("tilt", [0.0, 0.0, 0.0], 1.0, 1.0),
    ("focal", [0.0, 0.0, 0.0], 0.0, 1.02),
    ("combined", [0.8, -0.6, 0.0], 1.0, 1.02),
    ("large", [-1.2, 1.6, 0.0], -3.0, 0.97),
)
NAME = "wrist_preflight"


def set_optics(m, dp, yaw, focal, *, origin=P):
    """Simulate a shifted camera with stale calibration, for validation only."""
    k = m.camera(CAM).id
    m.cam_pos[k] = (origin + dp) * 0.001
    m.cam_quat[k] = Rotation.from_matrix(
        R @ euler("y", yaw) @ np.diag([1.0, -1.0, -1.0])
    ).as_quat(scalar_first=True)
    m.cam_fovy[k] = np.degrees(2.0 * np.arctan(SIZE[1] * 0.5 / (F * focal)))


def simulated(options=OPTICS[:1], *, nails=False, low=False):
    root = attach(assemble("empty", True, dual=False), low=low)
    if nails:
        from nails import attach as mount

        mount(root)
    m = compile_xml(root)
    _, path = plan(m)
    poses = path[0, [4380, 2240]].copy()
    poses[:, HAND] = [SPREAD, FOLD]
    rng = np.random.default_rng(563)
    data = {"poses_rad": poses}
    sensor = Reader(m)
    try:
        for key, dp, angle, focal in options:
            set_optics(m, dp, angle, focal, origin=LOW if low else P)
            q = poses.copy()
            if key == "repeat":
                q[:, HAND] += rng.normal(0.0, 0.004, (2, len(HAND)))
            data[key] = np.stack([sensor.read(x) for x in q])
    finally:
        sensor.close()
    return data


def archive(nails, low=False):
    if low:
        if nails:
            return OUT / "low_nail_preflight.npz"
        return OUT / "low_preflight.npz"
    return OUT / ("nail_preflight.npz" if nails else NAME + ".npz")


def require_alignment(fresh=True, *, nails=False, low=False):
    with np.load(archive(nails, low)) as src:
        reference = src["nominal"]
        current = simulated(nails=nails, low=low)["nominal"] if fresh else src["repeat"]
        report = compare(reference, current)
    if not report["aligned"]:
        raise ValueError("Wrist alignment is no longer valid. Withhold the trick.")
    return report


def record(check=False, *, nails=False, low=False):
    path = archive(nails, low)
    if not check:
        data = simulated(
            (
                *OPTICS,
                ("repeat", [0.0, 0.0, 0.0], 0.0, 1.0),
                ("small", [0.0, 0.0, 0.0], 0.12, 1.0),
            ),
            nails=nails,
            low=low,
        )
        np.savez_compressed(path, **data)
    with np.load(path) as src:
        template = src["nominal"]
        records = {
            key: compare(template, src[key]) for key in src.files if key != "poses_rad"
        }
        records["empty"] = compare(template, np.zeros_like(template))
        records["wrong_pose"] = compare(template, template[::-1])
        records["frozen"] = compare(template, [template[0], template[0]])
    for key, report in records.items():
        print(key, report, flush=True)
        assert report["aligned"] == (key in ("nominal", "small", "repeat"))
    output = path.with_suffix(".json")
    content = json.dumps(records, indent=2, allow_nan=False) + "\n"
    if check:
        assert output.read_text() == content
    else:
        output.write_text(content)


def load(paths):
    frames = []
    for path in paths:
        with Image.open(path) as f:
            frames.append(np.asarray(f.convert("RGB")))
    return frames


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reference", nargs=2, metavar=("OPEN", "CLOSED"))
    ap.add_argument("--current", nargs=2, metavar=("OPEN", "CLOSED"))
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--nails", action="store_true")
    ap.add_argument("--low", action="store_true")
    args = ap.parse_args()
    if args.reference or args.current:
        if not (args.reference and args.current) or args.check:
            ap.error("Provide both pairs of images to compare")
        result = compare(load(args.reference), load(args.current))
        print(json.dumps(result, indent=2))
        raise SystemExit(0 if result["aligned"] else 1)
    record(args.check, nails=args.nails, low=args.low)
