"""Read the LOWER edge through an open-backed case, using only wrist RGB.

The thumb base often clips the unknown upper edge. The open end, two side
edges and known sheet length allow a second, independent estimate without
locating an occluded corner. The estimate is only valid while a horizontal
paper-to-box transition is visible inside the window.
"""

import numpy as np
from elastic_card import LENGTH
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from wrist_sensor import SIZE, UV, F, P, R, project

PRIOR = np.r_[62.0, 2.0, 111.0, 0.0, 0.0, 0.0]
SCALE = np.r_[4.0, 6.0, 3.0, 0.03, 0.12, 0.04]
CORNERS = np.array(
    [
        [-32.8, 45.7, -0.64],
        [-32.8, -33.0, -0.64],
        [32.8, 45.7, -0.64],
        [32.8, -33.0, -0.64],
    ]
)


def labels(rgb):
    r, g, b = rgb.astype(np.float32).transpose(2, 0, 1)
    ink = (b > 53.0) & (b > 1.46 * g) & (g > 1.57 * r)
    sheet = (
        (r > 125.0)
        & (g > 0.78 * r)
        & (g < 1.015 * r)
        & (b > 0.505 * r)
        & (b < 0.785 * r)
    )
    return ink, sheet


def pose(ink, origin=P):
    """Robust projection of the three visible outer edges of the case."""
    # Shift the search windows with the nominal case, in the calibrated
    # projection. Refine all corners at the new center in the solver.
    du = window_offset(origin)
    v = np.arange(177, 398, 3)
    rows = ink[v, 120 + du : 430 + du]
    left = rows.argmax(1) + 120.0
    right = 430.0 - rows[:, ::-1].argmax(1)
    keep = (
        rows.any(1)
        & (left > 125.0)
        & (left < 200.0)
        & (right > 350.0)
        & (right < 405.0)
    )
    v, left, right = v[keep] + 0.5, left[keep] - 0.25, right[keep] + 0.25
    left += du
    right += du
    u = np.arange(262, 366, 2) + du
    cols = ink[118:175, u]
    high = cols.argmax(0) + 118.0
    keep = cols.any(0) & (high < 170.0)
    u, high = u[keep] + 0.5, high[keep] - 0.25
    if len(u) < 20 or len(v) < 56:
        return None

    def residual(x):
        t = x[:3]
        B = Rotation.from_rotvec(x[3:]).as_matrix()
        X = project(CORNERS @ B.T + t, origin)

        def line(a, b, grid):
            i, j = a
            k, h = b
            return i + (grid - j) * (k - i) / (h - j)

        return np.r_[
            line(X[0], X[1], v) - right,
            line(X[2], X[3], v) - left,
            line(X[0, ::-1], X[2, ::-1], u) - high,
            (x - PRIOR) / SCALE * 0.4,
        ]

    w = least_squares(
        residual,
        PRIOR,
        x_scale=SCALE,
        bounds=(PRIOR - 3.0 * SCALE, PRIOR + 3.0 * SCALE),
        loss="soft_l1",
        f_scale=0.4,
        ftol=1e-7,
        max_nfev=30,
    )
    error = float(np.percentile(abs(w.fun), 90))
    if error > 1.5 or np.any(w.active_mask):
        return None
    return w.x[:3], Rotation.from_rotvec(w.x[3:]).as_matrix(), error


def window_offset(origin):
    return round(float((project(PRIOR[:3], origin) - project(PRIOR[:3]))[0]))


def read(rgb, *, origin=P):
    if rgb.shape != (SIZE[1], SIZE[0], 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected the original 640 x 400 wrist image")
    ink, sheet = labels(rgb)
    geom = pose(ink, origin)
    if not geom:
        return {"accepted": False, "reason": "box contour incomplete"}
    t, B, error = geom
    u = np.arange(198, 372) + window_offset(origin)
    bottom = (
        np.max(np.where(sheet[:, u], np.arange(SIZE[1])[:, None], -1), axis=0) + 1.0
    )
    xy = np.c_[u + 0.5, bottom]
    d = np.c_[(xy - UV) / F, np.ones(len(u))] @ R.T
    # A nominal 0.2 mm depth from the plane of the inside back wall.
    s = (np.dot(t - origin, B[:, 2]) + 0.20) / (d @ B[:, 2])
    local = (origin + d * s[:, None] - t) @ B
    x, y = local[:, :2].T
    keep = (
        (abs(x) < 19.8)
        & (y < -1.0)
        & (y > -32.0)
        & ink[(bottom + 2).astype(int).clip(0, 399), u]
    )
    info = {"box_p90_px": error, "columns": int(keep.sum())}
    if keep.sum() < 94 or np.ptp(x[keep]) < 32.0 or np.ptp(y[keep]) > 1.25:
        return {**info, "accepted": False, "reason": "missing or cropped lower edge"}
    height = float(np.median(y[keep]) + LENGTH * 1e3 - 45.7)
    return {
        **info,
        "accepted": True,
        "height_mm": height,
        "span_mm": float(np.ptp(y[keep])),
        "endpoints_px": xy[keep][[0, -1]].tolist(),
    }


def plateau(readings):
    if not all(r["accepted"] for r in readings) or len(readings) < 2:
        raise ValueError("Cannot establish a stable lower paper edge.")
    samples = np.array([r["height_mm"] for r in readings])
    if np.ptp(samples) > 1.2 or not 31.0 < samples.min() <= samples.max() < 41.0:
        raise ValueError("Motion outside the calibrated plateau.")
    return float(np.median(samples))
