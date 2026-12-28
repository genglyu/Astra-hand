"""Estimate each camera-to-palm transform from empty-hand silhouettes.

The template consists of signed distances sampled along projected hand edges
and their derivatives with respect to six small extrinsic errors. At use
time only RGB and the specified repeatable encoder poses are required.
"""

import argparse
import itertools
from functools import lru_cache

import numpy as np
from dual_trial import NQ, SIDES, SIGNS
from dual_vision import CAMERAS, MATS
from magic_drop_plan import FOLD, GRIP, SPREAD
from magic_model import OUT
from scipy.ndimage import (
    distance_transform_edt,
    gaussian_filter,
    median_filter,
)
from scipy.spatial.transform import Rotation
from t800_dual import AL, AR, LH, RH
from t800_model import build
from wrist_sensor import SIZE, Reader

PATH = OUT / "dual_alignment.npz"
STEP = np.array(
    [0.48, 0.48, 0.66, 0.28, 0.28, 0.38]
)  # mm, degrees (local MuJoCo camera)
CONVENTION = np.diag([1.0, -1.0, -1.0])


def poses():
    angles = np.zeros((4, NQ))
    angles[:, AR] = [-0.65, -0.38, -0.2, -1.1, -1.7, 0, 0.16]
    angles[:, AL] = angles[:, AR] * SIGNS
    angles[:, RH] = angles[:, LH] = [SPREAD, FOLD, GRIP, 0.5 * (SPREAD + FOLD)]
    return angles


def signed(image):
    if image.dtype != np.uint8 or image.shape != (*SIZE[::-1], 3):
        raise ValueError("Need an unscaled RGB image")
    y = image.mean(axis=2, dtype=np.float32)
    mask = median_filter(y > 53.0, 3)
    if not 0.20 < mask.mean() < 0.90:
        raise ValueError("Unusable silhouette")
    raw = distance_transform_edt(mask) - distance_transform_edt(~mask)
    return gaussian_filter(raw - 0.5 * np.sign(raw), 0.90)


def render_basis(viewer, side):
    cam = viewer.m.camera(CAMERAS[SIDES.index(side)])
    origin = cam.pos.copy()
    base = Rotation.from_quat(cam.quat, scalar_first=True)
    viewer.camera = cam.name

    def capture(x):
        cam.pos[:] = origin + x[:3] * 0.001
        cam.quat[:] = (base * Rotation.from_rotvec(np.deg2rad(x[3:]))).as_quat(
            scalar_first=True
        )
        fields = []
        for q in poses():
            fields.append(signed(viewer.read(q)))
            if viewer.d.ncon:
                raise RuntimeError("Collision in reference pose")
        return np.stack(fields)

    zero = capture(np.zeros(6))
    band = abs(zero) < 1.25
    band[:, :9, :] = band[:, -9:, :] = False
    band[:, :, :9] = band[:, :, -9:] = False
    columns = []
    for x, h in zip(np.diag(STEP), STEP, strict=True):
        columns.append((capture(x)[band] - capture(-x)[band]) / (2 * h))
    cam.pos[:] = origin
    cam.quat[:] = base.as_quat(scalar_first=True)
    return {
        side + "_points": np.array(np.nonzero(band), dtype=np.int16),
        side + "_distance": zero[band].astype(np.float32),
        side + "_jacobian": np.stack(columns, axis=-1).astype(np.float32),
    }


def build_basis(check=False):
    viewer = Reader(build(visual=True, wrists=True))
    try:
        data = {"encoders": poses()}
        for side in SIDES:
            data.update(render_basis(viewer, side))
    finally:
        viewer.close()
    if check:
        for k, v in basis().items():
            np.testing.assert_array_equal(data[k], v)
    else:
        OUT.mkdir(exist_ok=True, parents=True)
        np.savez_compressed(PATH, **data)
        basis.cache_clear()
    print(PATH, {s: data[s + "_jacobian"].shape for s in SIDES})


@lru_cache(maxsize=1)
def basis():
    with np.load(PATH) as values:
        data = dict(values)
    np.testing.assert_array_equal(data["encoders"], poses())
    return data


def fit(images, side):
    """Use three postures to fit and reserve the fourth for validation."""
    data = basis()
    points = data[side + "_points"]
    used = points[0] < 3
    y0 = data[side + "_distance"]
    J = data[side + "_jacobian"].astype(float)
    # A scalar nuisance term allows a small uniform edge shift from blur.
    A = np.column_stack([J, np.ones(len(J))])
    if len(images) != 4 or any(
        np.array_equal(a, b) for a, b in itertools.pairwise(images)
    ):
        return {"ok": False, "reason": "missing or repeated view"}
    try:
        value = np.stack([signed(x) for x in images])[tuple(points)] - y0
    except ValueError:
        return {"ok": False, "reason": "silhouette"}
    B = A[used]
    y = value[used]
    w = np.ones(len(y))
    for _ in range(5):
        normal = B.T @ (w[:, None] * B)
        step = np.linalg.solve(
            normal + np.diag([110, 110, 100, 320, 320, 300, 40]), B.T @ (w * y)
        )
        w = 1.0 / (1.0 + ((B @ step - y) / 0.65) ** 2)
    err = abs(A[~used] @ step - value[~used])
    p90 = float(np.percentile(err, 90))
    ok = bool(
        p90 < 1.2
        and np.linalg.norm(step[:3]) < 1.4
        and np.linalg.norm(step[3:6]) < 0.68
    )
    return {
        "ok": ok,
        "offset": step[:6].tolist(),
        "dilation_px": float(step[6]),
        "validation_p90_px": p90,
    }


def corrected(views, calibration):
    result = []
    for (origin, A, c, B), side, S in zip(views, SIDES, MATS, strict=True):
        if not calibration[side]["ok"]:
            raise ValueError("No reliable calibration")
        x = np.array(calibration[side]["offset"])
        E = Rotation.from_rotvec(np.deg2rad(x[3:])).as_matrix()
        result.append((origin, A, c + A @ S @ x[:3], B @ CONVENTION @ E @ CONVENTION))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    build_basis(p.parse_args().check)
