"""Fit one beveled disk to simultaneous RGB contours on both Wave wrists.

Fit in the T800 frame. The position of either receiving slot is derived
from joint encoders alone. No token link data enters this module.
"""

import numpy as np
from dual_trial import SIDES
from dual_vision import extrinsics
from scipy.ndimage import label
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from wrist_coin import DIRECTIONS, PINCH_NORMAL, brass, unit
from wrist_profile import CHAMFER, DIAMETER, DISK, THICKNESS, UV, F


def fit(m, encoders, images, readings):
    if any(readings[k]["phase"] != "pinch" for k in SIDES):
        return {"accepted": False, "reason": "unresolved outline"}
    views = extrinsics(m, encoders)
    rays = []
    estimates = []
    normals = []
    for k, (p, A, c, B) in zip(SIDES, views, strict=True):
        observed = readings[k]
        labels, _ = label(brass(images[k]))
        sizes = np.bincount(labels.ravel())[1:]
        if np.count_nonzero(sizes > 240) != 1:
            return {"accepted": False, "reason": "isolated object required"}
        v, u = np.nonzero(labels == sizes.argmax() + 1)
        pts = np.c_[u + 0.5, v + 0.5] - UV
        if (
            not 3600 <= len(pts) <= 5150
            or np.min(np.ptp(pts, axis=0)) < 54
            or np.any(abs(pts) > UV - 3)
        ):
            return {"accepted": False, "reason": "clipped or small disk"}
        hull = ConvexHull(pts)
        if not 0.99 < len(pts) / hull.volume < 1.055:
            return {"accepted": False, "reason": "incomplete contour"}
        support = (pts[hull.vertices] @ DIRECTIONS.T).max(0) + 0.26
        planes = np.c_[DIRECTIONS, -support / F] @ B.T
        rays.append((planes, (planes**2).sum(1), c, B[:, 2]))
        estimates.append(p + A @ observed["center_mm"])
        normals.append(A @ observed["normal"])
    center = np.mean(estimates, axis=0)
    n0 = unit(normals[0] - normals[1])
    u = unit(np.cross(n0, np.eye(3)[np.argmin(abs(n0))]))
    v = np.cross(n0, u)

    def unpack(x):
        return center + x[:3], unit(n0 + u * x[3] + v * x[4])

    def project(x):
        point, n = unpack(x)
        result = []
        for planes, sq, c, axis in rays:
            a = abs(planes @ n)
            b = np.sqrt(np.maximum(sq - a * a, 0.0))
            delta = point - c
            thickness = (
                DIAMETER * 0.5 * b + THICKNESS * 0.5 * a - CHAMFER * np.minimum(a, b)
            )
            result.append((planes @ delta + thickness) * (F / (axis @ delta)))
        return np.concatenate(result)

    ans = least_squares(
        project, np.zeros(5), max_nfev=35, loss="soft_l1", f_scale=0.26, ftol=1e-7
    )
    xyz, normal = unpack(ans.x)
    support = ans.fun.reshape(2, -1)
    maximum = abs(support).max(1)
    rms = np.sqrt(np.mean(support**2, axis=1))
    delta = {}
    for k, (p, A, _, _) in zip(SIDES, views, strict=True):
        delta[k] = (A.T @ (xyz - p) - DISK).tolist()
    angle = float(np.degrees(np.arccos(np.clip(-normals[0] @ normals[1], -1.0, 1.0))))
    departure = max(np.linalg.norm(x) for x in delta.values())
    agreement = min(abs((A @ PINCH_NORMAL) @ normal) for _, A, _, _ in views)
    disagreement = max(np.linalg.norm(xyz - x) for x in estimates)
    accepted = bool(
        ans.success
        and disagreement < 1.35
        and angle < 6.0
        and agreement > 0.98
        and departure < 1.5
        and rms.max() <= 0.49
        and maximum.max() <= 2.15
    )
    return {
        "accepted": accepted,
        "center_world_mm": xyz.tolist(),
        "slot_error_mm": delta,
        "normal_world": normal.tolist(),
        "max_shift_from_mono_mm": float(disagreement),
        "normal_angle_deg": angle,
        "rms_px": rms.tolist(),
        "worst_px": maximum.tolist(),
    }
