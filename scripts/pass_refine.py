"""Refit a known pinched coin when unconstrained monocular inclination flips.

A pinched circular rim can project to the same ellipse at two different
inclinations. Seed a second fit with the prepared pinch direction. The
residual is optical only. Do not use this fit for flight or a palm catch.
"""

import numpy as np
from dual_vision import observe
from scipy.ndimage import label
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from wrist_coin import DIRECTIONS, PINCH_NORMAL, brass, unit
from wrist_profile import CHAMFER, DIAMETER, DISK, LOW, THICKNESS, UV, F, R, disk


def refit(image, side):
    normal = observe(image, side)
    if normal["phase"] == "pinch":
        return normal
    if normal.get("reason") not in {
        "outside the grasp or landing corridor",
        "not a complete disk",
    }:
        return normal
    mask = brass(image if side == "right" else image[::-1])
    labels, _ = label(mask)
    counts = np.bincount(labels.ravel())[1:]
    if np.count_nonzero(counts > 240) != 1:
        return normal
    v, u = np.nonzero(labels == counts.argmax() + 1)
    pts = np.c_[u + 0.5, v + 0.5] - UV
    if (
        not 3600 <= len(pts) <= 5150
        or np.min(np.ptp(pts, 0)) < 54
        or np.any(abs(pts) > UV - 3)
    ):
        return normal
    hull = ConvexHull(pts)
    if not 0.99 < len(pts) / hull.volume < 1.055:
        return normal
    support = (pts[hull.vertices] @ DIRECTIONS.T).max(0) + 0.26
    planes = np.c_[DIRECTIONS, -support / F] @ R.T
    sq = (planes**2).sum(1)
    dirs = disk()[:, :2]

    def solve(x):
        return DISK + x[:3], unit(PINCH_NORMAL + dirs @ x[3:])

    def residual(x):
        p, n = solve(x)
        a = abs(planes @ n)
        b = np.sqrt(np.maximum(sq - a * a, 0.0))
        correction = DIAMETER / 2 * b + THICKNESS / 2 * a - CHAMFER * np.minimum(a, b)
        return (planes @ (p - LOW) + correction) * (F / ((p - LOW) @ R[:, 2]))

    fit = least_squares(
        residual, np.zeros(5), max_nfev=25, loss="soft_l1", f_scale=0.26, ftol=1.0e-6
    )
    p, n = solve(fit.x)
    rms = float(np.sqrt(np.mean(fit.fun**2)))
    worst = float(abs(fit.fun).max())
    if not (
        fit.success
        and rms <= 0.40
        and worst <= 1.65
        and np.linalg.norm(p - DISK) < 2.0
        and n @ PINCH_NORMAL > 0.98
    ):
        return normal
    return {
        "phase": "pinch",
        "pixels": len(pts),
        "rms_px": rms,
        "worst_px": worst,
        "accepted": True,
        "center_mm": p.tolist(),
        "normal": n.tolist(),
        "restart": True,
    }
