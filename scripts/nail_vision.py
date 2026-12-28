"""Wrist-camera table registration and two-hypothesis lift test for the coin."""

import numpy as np
from magic_coin import CHAMFER, DIAMETER, THICKNESS
from scipy.ndimage import label
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from wrist_coin import DIRECTIONS, brass
from wrist_sensor import SIZE, UV, F, P, R


def contours(rgb, minimum=1800):
    """Extract a single brass silhouette. Do not join fragments across occlusion."""
    if rgb.dtype != np.uint8 or rgb.shape != (SIZE[1], SIZE[0], 3):
        raise ValueError("Unscaled wrist RGB frame required")
    ids, _ = label(brass(rgb))
    groups = np.bincount(ids.ravel())[1:]
    if np.count_nonzero(groups > 100) != 1:
        return None
    v, u = np.nonzero(ids == groups.argmax() + 1)
    if not minimum < len(v) < 5600:
        return None
    pts = np.c_[u + 0.5, v + 0.5] - UV
    if np.any(abs(pts) > UV - 3.0):
        return None
    hull = ConvexHull(pts)
    support = (pts[hull.vertices] @ DIRECTIONS.T).max(0) + 0.26
    return pts, support, hull.volume


def intrinsics(correction):
    if correction is None:
        return P, R, F
    x = np.asarray(correction)
    if x.shape != (7,) or not np.isfinite(x).all():
        raise ValueError("Expected seven finite optical trim values")
    return (
        P + x[:3],
        R @ Rotation.from_rotvec(x[3:6], degrees=True).as_matrix(),
        F * (1.0 + 0.01 * x[6]),
    )


def camera(palm, correction=None):
    p, A = palm
    origin, axes, f = intrinsics(correction)
    return p + A @ origin * 0.001, A @ axes, f


def tangent(normals, axis):
    """Support of a beveled disk. Normals need not have unit length."""
    z = abs(normals @ axis)
    radial = np.linalg.norm(normals - np.outer(normals @ axis, axis), axis=1)
    return (
        DIAMETER * 0.5 * radial + THICKNESS * 0.5 * z - CHAMFER * np.minimum(radial, z)
    )


def locate(rgb, palm, guess, *, minimum=1800, correction=None):
    """Pin the disk to a calibrated horizontal table. Recover XY from RGB."""
    a = contours(rgb, minimum)
    if a is None:
        return {"accepted": False, "reason": "missing, clipped or ambiguous"}
    pts, s, area = a
    obj, A, f = camera(palm, correction)
    normals = np.c_[DIRECTIONS, -s / f] @ A.T
    center = 1000.0 * (guess - obj) + [0.0, 0.0, THICKNESS * 0.5]
    offset = normals @ center + tangent(normals, np.r_[0.0, 0.0, 1.0])
    xy = np.linalg.lstsq(normals[:, :2], -offset, rcond=None)[0]
    error = (normals[:, :2] @ xy + offset) * (f / (center @ A[:, 2]))
    rms = float(np.sqrt(np.mean(error**2)))
    result = {"pixels": len(pts), "rms_px": rms, "worst_px": float(np.max(abs(error)))}
    if not (
        0.985 < len(pts) / area < 1.07
        and rms < 0.52
        and abs(error).max() < 1.6
        and np.linalg.norm(xy) < 12.0
    ):
        return {
            **result,
            "accepted": False,
            "reason": "incomplete rim or outside calibrated region",
        }
    return {
        **result,
        "accepted": True,
        "surface_m": (guess + 0.001 * np.r_[xy, 0.0]).tolist(),
    }


def carry(rgb, palm, ground, tip, *, correction=None):
    """Compare a partially occluded held disk to one left on the table.

    Test fixed alternatives only. No 3-D reconstruction from a partial contour.
    """
    a = contours(rgb)
    if a is None:
        return {"accepted": False, "reason": "missing, clipped or ambiguous"}
    pts, s, _ = a
    obj, A, f = camera(palm, correction)
    normals = np.c_[DIRECTIONS, -s / f] @ A.T
    shift = tangent(normals, np.r_[0.0, 0.0, 1.0])
    stats = {}
    for key, point in (("held", tip), ("table", ground)):
        delta = 1000.0 * (point - obj)
        err = (normals @ delta + shift) * (f / (delta @ A[:, 2]))
        stats[key + "_median_px"] = float(np.median(abs(err)))
        stats[key + "_covered"] = float(np.mean(abs(err) < 1.8))
    ok = (
        stats["held_covered"] > 0.78
        and stats["held_median_px"] < 0.9
        and stats["table_median_px"] > 5.0
    )
    return {"accepted": bool(ok), "pixels": len(pts), **stats}


SCAN_MS = 720
LOOK = (60, 370, 700)


def sweep(samples, base, *, correction=None):
    """Use a moving monocular camera to infer both table height and position.

    Each contour supplies 48 constraints on its tangent support. A shared
    subpixel dilation is an unknown, so silhouette scale alone cannot drive Z.
    Require parallax, a small residual in every view and leave-one-out agreement.
    """
    if len(samples) != 3:
        return {"accepted": False, "reason": "need three fresh views"}
    matrices = []
    targets = []
    origins = []
    regions = []
    for image, palm in samples:
        obs = contours(image)
        if obs is None:
            return {"accepted": False, "reason": "missing or clipped rim"}
        pts, s, area = obs
        if not 0.985 < len(pts) / area < 1.07:
            return {"accepted": False, "reason": "incomplete convex silhouette"}
        origin, A, focal = camera(palm, correction)
        normals = np.c_[DIRECTIONS, -s / focal] @ A.T
        center = (base - origin) * 1000.0 + [0.0, 0.0, THICKNESS * 0.5]
        k = focal / (center @ A[:, 2])
        matrices.append(np.c_[normals * k, -np.ones(len(normals))])
        targets.append(-k * (normals @ center + tangent(normals, np.r_[0.0, 0.0, 1.0])))
        origins.append(origin)
        regions.append(len(pts))
    baseline = float(np.linalg.norm(origins[0] - origins[-1]) * 1e3)
    if baseline < 60.0 or any(
        np.array_equal(samples[i][0], samples[j][0])
        for i, j in ((0, 1), (0, 2), (1, 2))
    ):
        return {"accepted": False, "reason": "insufficient independent viewpoints"}

    def fit(indices):
        M = np.vstack([matrices[i] for i in indices])
        b = np.hstack([targets[i] for i in indices])
        p = np.linalg.lstsq(M, b, rcond=None)[0]
        return p, M @ p - b

    params, error = fit([0, 1, 2])
    pairs = [fit(v)[0] for v in ((0, 1), (0, 2), (1, 2))]
    disagreement = float(
        np.max(np.linalg.norm(np.array(pairs)[:, :3] - params[:3], axis=1))
    )
    rms = np.sqrt(np.mean(error.reshape(3, -1) ** 2, axis=1))
    result = {
        "baseline_mm": baseline,
        "pixels": regions,
        "rms_px": rms.tolist(),
        "leave_one_out_mm": disagreement,
        "edge_bias_px": float(params[3]),
        "worst_px": float(abs(error).max()),
    }
    if (
        disagreement > 0.28
        or abs(error).max() > 1.55
        or rms.max() > 0.48
        or abs(params[3]) > 0.55
    ):
        return {**result, "accepted": False, "reason": "inconsistent rim across views"}
    if abs(params[2]) > 4.0 or np.linalg.norm(params[:2]) > 10.0:
        return {**result, "accepted": False, "reason": "outside working region"}
    return {
        **result,
        "accepted": True,
        "surface_m": (base + params[:3] * 0.001).tolist(),
    }
