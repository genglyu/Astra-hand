"""Overhead RGB localization on the calibrated table. No simulator dependency."""

from dataclasses import dataclass

import numpy as np
from spin_camera import BAND_WIDTH_MM, BANDS_MM, CODE, RADIUS

W, H = 1536, 1024
FX = 1310.0
DECK = 1.00
CAM = np.array([0.47, 0.0, 2.14])
CENTER = np.array([W / 2, H / 2])
CAM_AXES = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
DIST = CAM[2] - DECK - 0.006
MM_PER_PX = 1000 * DIST / FX
NOMINAL = BAND_WIDTH_MM * (RADIUS * 2000) / MM_PER_PX**2


@dataclass(frozen=True)
class Sight:
    t: int
    x: float
    y: float
    heading: float
    kept: tuple
    rms_mm: float

    def center(self):
        return np.array([self.x, self.y, DECK])


def clusters(rgb, offset=None):
    if (
        rgb.ndim != 3
        or rgb.shape[-1] != 3
        or (offset is None and rgb.shape != (H, W, 3))
        or rgb.dtype != np.uint8
    ):
        raise ValueError("Uncalibrated RGB input")
    r, g, b = rgb.reshape(-1, 3).T
    lo = np.minimum(np.minimum(r, g), b)
    hi = np.maximum(np.maximum(r, g), b)
    valid = np.flatnonzero(hi - lo > 55)
    values = rgb.reshape(-1, 3)[valid].astype(np.int16) - lo[valid, None]
    s = hi[valid, None].astype(np.int16) - lo[valid, None]
    keep = (np.minimum(values, s - values) * 6 < s).all(-1)
    mask = 2 * values[keep] > s[keep]
    labels = CODE[mask[:, 0] * 4 + mask[:, 1] * 2 + mask[:, 2]]
    v, u = np.divmod(valid[keep], rgb.shape[1])
    if offset is not None:
        u += int(offset[0])
        v += int(offset[1])
    return labels, np.stack([u + 0.5, v + 0.5], axis=1)


def patches(rgb, offset=None):
    labels, coords = clusters(rgb, offset)
    out = np.full((6, 6), np.nan)
    for i in range(6):
        uv = coords[labels == i]
        if not 0.67 * NOMINAL <= len(uv) <= 1.5 * NOMINAL:
            continue
        delta = uv - uv.mean(0)
        dims = (
            np.sqrt(12 * np.maximum(0.0, np.linalg.eigvalsh(delta.T @ delta / len(uv))))
            * MM_PER_PX
        )
        radius = np.linalg.norm(delta, axis=1).max() * MM_PER_PX
        out[i] = [*uv.mean(0), len(uv), *dims, radius]
    return out


def locate(p, t):
    """Discard short baselines, occlusion, inconsistent orientation or scale."""
    good = (
        (p[:, 3] > 4.65)
        & (p[:, 3] < 7.6)
        & (p[:, 4] > 10.45)
        & (p[:, 4] < 16.0)
        & (p[:, 5] < 9.4)
    )
    ids = np.flatnonzero(good)
    if len(ids) < 3 or ids.min() > 2 or ids.max() < 3:
        return None
    xy = (p[ids, :2] - CENTER) @ CAM_AXES[:2, :2] * (DIST / FX)
    s = BANDS_MM[ids] * 0.001
    if np.ptp(s) < 0.083:
        return None

    def solve(x, u):
        shift = u - u.mean()
        slope = shift @ x / (shift @ shift)
        mag = np.linalg.norm(slope)
        return x.mean(0) - slope * u.mean(), slope / max(mag, 1e-8), mag

    center, axis, _ = solve(xy, s)
    # The projected strip centroid lies nearer than the shaft in the axial
    # direction. In the transverse direction both silhouette edges cancel.
    cos = 1 / np.hypot(1.0, (center @ np.array([-axis[1], axis[0]])) / DIST)
    xy = xy - np.outer(xy @ axis, axis) * (0.25 * np.pi * RADIUS * cos / DIST)
    center, axis, scale = solve(xy, s)
    err = 1000 * np.linalg.norm(xy - center - s[:, None] * axis, axis=1)
    if abs(scale - 1) > 0.026 or np.max(err) > 1.1 or not np.all(np.isfinite(err)):
        return None
    center += CAM[:2]
    return Sight(
        t,
        float(center[0]),
        float(center[1]),
        float(np.arctan2(axis[1], axis[0])),
        tuple(map(int, ids)),
        float(np.sqrt((err**2).mean())),
    )


def detect(rgb, t):
    return locate(patches(rgb), t)


def stable(a, b):
    if a is None or b is None or not 25 <= b.t - a.t <= 90:
        return False
    return bool(
        np.linalg.norm(a.center() - b.center()) < 0.00125
        and np.cos(a.heading - b.heading) > np.cos(np.deg2rad(1.2))
    )
