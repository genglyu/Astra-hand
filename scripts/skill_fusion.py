"""Fit both wrist silhouettes together, then validate each view independently."""

import numpy as np
from dual_trial import SIDES
from dual_vision import extrinsics
from scipy.ndimage import label
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from wrist_coin import DIRECTIONS, PINCH_NORMAL, brass, phase, unit
from wrist_profile import CHAMFER, DIAMETER, DISK, SIZE, THICKNESS, UV, F, disk


def rays(rgb, view):
    """Support planes in robot coordinates from a native, unclipped silhouette."""
    if rgb.shape != (SIZE[1], SIZE[0], 3):
        raise ValueError("Native wrist RGB required")
    labels, _ = label(brass(rgb))
    sizes = np.bincount(labels.ravel())[1:]
    if np.count_nonzero(sizes > 240) != 1:
        return None
    v, u = np.nonzero(labels == sizes.argmax() + 1)
    points = np.c_[u + 0.5, v + 0.5] - UV
    if not (
        3600 <= len(points) <= 5150
        and np.min(np.ptp(points, 0)) >= 54
        and np.all(np.abs(points) <= UV - 3)
    ):
        return None
    hull = ConvexHull(points)
    if not 0.99 < len(points) / hull.volume < 1.055:
        return None
    support = (points[hull.vertices] @ DIRECTIONS.T).max(0) + 0.26
    _, _, camera, orientation = view
    planes = np.c_[DIRECTIONS, -support / F] @ orientation.T
    return planes, (planes**2).sum(1), camera, orientation[:, 2], len(points)


def extent(ray, normal):
    planes, sq, *_ = ray
    axis = np.abs(planes @ normal)
    length = np.sqrt(np.maximum(sq - axis**2, 0.0))
    return 0.5 * (DIAMETER * length + THICKNESS * axis) - CHAMFER * np.minimum(
        length, axis
    )


def residual(ray, xyz, normal):
    planes, _, camera, axis, _ = ray
    return (planes @ (xyz - camera) + extent(ray, normal)) * (
        F / ((xyz - camera) @ axis)
    )


def angle(a, b):
    return float(np.degrees(np.arccos(np.clip(abs(a @ b), 0.0, 1.0))))


def infer(m, encoders, images):
    """Return optical evidence only. Encoder arrays must have exactly 73 entries."""
    views = extrinsics(m, encoders)
    data = [rays(images[k], v) for k, v in zip(SIDES, views, strict=True)]
    if any(r is None for r in data):
        return (
            {k: {"phase": "unknown", "accepted": False} for k in SIDES},
            {"accepted": False},
            {"accepted": False, "reason": "missing or incomplete silhouette"},
        )
    slot = [p + A @ DISK for p, A, *_ in views]
    nominal = np.mean(slot, axis=0)
    n0 = unit((views[0][1] - views[1][1]) @ PINCH_NORMAL)
    basis = views[0][1] @ disk()[:, :2]

    def normal(x):
        return unit(n0 + basis @ x)

    def error(x):
        return np.concatenate(
            [residual(ray, nominal + x[:3], normal(x[3:])) for ray in data]
        )

    ans = least_squares(
        error, np.zeros(5), loss="soft_l1", f_scale=0.26, max_nfev=35, ftol=1e-7
    )
    xyz, n = nominal + ans.x[:3], normal(ans.x[3:])
    rms = np.sqrt(np.mean(ans.fun.reshape(2, -1) ** 2, axis=1))
    worst = abs(ans.fun.reshape(2, -1)).max(1)
    independent = []
    readings = {}
    offsets = {}
    for key, ray, (p, A, _, _) in zip(SIDES, data, views, strict=True):
        # Given the common normal, the tangent planes estimate a center
        # in each image alone. At that center, fit the orientation from
        # the same image and check mutual agreement below.
        center = ray[2] + np.linalg.lstsq(ray[0], -extent(ray, n), rcond=None)[0]
        fit = least_squares(
            lambda z, r=ray, c=center: residual(r, c, normal(z)),
            ans.x[3:],
            loss="soft_l1",
            f_scale=0.26,
            max_nfev=15,
        )
        axis = normal(fit.x)
        independent.append((center, axis))
        local = A.T @ axis
        if local @ PINCH_NORMAL < 0:
            local = -local
        row = {
            "center_mm": (A.T @ (center - p)).tolist(),
            "normal": local.tolist(),
            "accepted": bool(fit.success),
            "pixels": ray[4],
        }
        row["phase"] = phase(row)
        readings[key] = row
        offsets[key] = (A.T @ (xyz - p) - DISK).tolist()
    span = float(np.linalg.norm(independent[0][0] - independent[1][0]))
    tilt = angle(independent[0][1], independent[1][1])
    comparison = {
        "accepted": span < 1.5 and tilt < 6.0,
        "center_difference_mm": span,
        "normal_angle_deg": tilt,
    }
    displacement = max(float(np.linalg.norm(center - xyz)) for center, _ in independent)
    alignment = min(abs(n @ (A @ PINCH_NORMAL)) for _, A, *_ in views)
    accepted = bool(
        ans.success
        and alignment > 0.98
        and max(np.linalg.norm(x) for x in offsets.values()) < 1.5
        and displacement < 1.35
        and rms.max() <= 0.49
        and worst.max() <= 2.15
    )
    fit = {
        "accepted": accepted,
        "center_world_mm": xyz.tolist(),
        "normal_world": n.tolist(),
        "slot_error_mm": offsets,
        "view_difference_mm": displacement,
        "converged": bool(ans.success),
        "evaluations": ans.nfev,
        "max_slot_tilt_deg": float(np.degrees(np.arccos(np.clip(alignment, 0.0, 1.0)))),
        "rms_px": rms.tolist(),
        "worst_px": worst.tolist(),
    }
    return readings, comparison, fit


def clear(rows):
    """Test the original optical gates before requesting a second fit."""
    from wrist_review import pair

    if not all(r["comparison"]["accepted"] and r["fit"]["accepted"] for r in rows):
        return False
    if not all(
        pair(rows[0]["reading"][s], rows[1]["reading"][s], "pinch") for s in SIDES
    ):
        return False
    delta = np.subtract(*[row["fit"]["slot_error_mm"]["right"] for row in rows])
    return bool(np.linalg.norm(delta) < 0.45)


def retry(m, frames, images, rows):
    """Use exactly the same two exposures. Retain the original monocular results."""
    if clear(rows):
        return
    for f, views, row in zip(frames, images, rows, strict=True):
        row["original"] = {k: row[k] for k in ("reading", "comparison", "fit")}
        row["reading"], row["comparison"], row["fit"] = infer(m, f.q, views)
