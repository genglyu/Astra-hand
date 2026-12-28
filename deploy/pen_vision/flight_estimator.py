"""Estimate a signed axial mass offset from a monocular, freely spinning pen.

Only calibrated RGB measurements, gravity and exposure times enter the fit.
All positions and inferred distances are mm in camera coordinates.
"""

import numpy as np
from spin_camera import BAND_WIDTH_MM, FOCAL, PRINCIPAL, RADIUS, T, read


def measure(rgb, focal=FOCAL):
    """Fit the six-band code without assuming the in-hand side of the rotation axis."""
    marks = read(rgb)
    ids = np.flatnonzero((marks[:, 2] >= 45) & (marks[:, 6] < 19) & (marks[:, 7] > 1.0))
    if len(ids) < 5 or np.ptp(T[ids]) < 1.65:
        return None
    t = T[ids]
    xy = marks[ids, :2]
    axis = xy[-1] - xy[0]
    span = np.linalg.norm(axis)
    if span < 95.0:
        return None
    e = axis / span
    y = (xy - xy.mean(0)) @ e
    if (np.diff(y) / np.diff(t) < 27.0).any():
        return None
    k = np.linalg.lstsq(np.column_stack([np.ones(len(t)), t, -y * t]), y, rcond=None)[
        0
    ][2]
    if abs(k) > 0.158:
        return None
    A = np.column_stack([np.ones(len(t)), t / (1.0 + k * t)])
    center, slope = np.linalg.lstsq(A, xy, rcond=None)[0]
    residual = np.linalg.norm(xy - A @ np.stack([center, slope]), axis=1)
    if residual.max() > 0.86:
        return None
    ray = np.r_[(center - PRINCIPAL) / focal, 1.0]
    vec = np.r_[slope / focal, 0.0] + k * ray
    z = 60.0 / np.linalg.norm(vec)
    if not 370.0 < z < 710.0:
        return None
    direction = vec * (z / 60.0)
    facing = ray - (ray @ direction) * direction
    facing /= np.linalg.norm(facing)
    point = z * ray + np.pi * 0.25 * 1000.0 * RADIUS * facing
    # Reject truncated rings. A shortened strip cannot drag the center estimate.
    a, b, c = marks[ids, 3:6].T
    diam = np.sqrt(
        12 * np.maximum(0.0, a * e[1] ** 2 + b * e[0] ** 2 - 2 * c * e[0] * e[1])
    )
    projected = 2 * RADIUS * 1000 * focal / (z * (1 + k * t))
    area = projected * np.linalg.norm(slope) * BAND_WIDTH_MM / 60.0 / (1.0 + k * t) ** 2
    if (abs(diam / projected - 1.0) > 0.18).any() or (
        marks[ids, 2] / area < 0.92
    ).any():
        return None
    return np.r_[point, direction]


def balance(times, measured, gravity):
    """Weighted least squares with nuisance translation and velocity removed.

    A motionless shaft or a short, nearly straight sweep does not identify
    a balance point. Return no estimate in that case.
    """
    measured = np.asarray(measured)
    good = np.isfinite(measured).all(1)
    ts = np.asarray(times)[good]
    if len(ts) < 4:
        return None
    p = measured[good, :3]
    a = measured[good, 3:]
    t = (ts - ts.mean()) * 0.001
    # Radial depth is much noisier than transverse position. Whiten errors
    # along the viewing ray to avoid trusting a spurious monocular depth.
    W = np.tile(np.eye(3), (len(t), 1, 1))
    W[:, :2, 2] = -p[:, :2] / p[:, 2:3]
    W[:, 2, 2] = 0.085
    wt = W * t[:, None, None] / np.ptp(t)
    H = np.concatenate([W, wt], axis=2).reshape(-1, 6)
    y = np.einsum(
        "nij,nj->ni", W, p - 0.5 * t[:, None] ** 2 * np.asarray(gravity)
    ).ravel()
    v = np.einsum("nij,nj->ni", W, a).ravel()
    Z = np.column_stack([y, v])
    residual = Z - H @ np.linalg.lstsq(H, Z, rcond=None)[0]
    r, b = residual.T
    excitation = np.linalg.norm(b)
    if excitation < 0.22:
        return None
    est = -(r @ b) / (b @ b)
    rms = float(np.linalg.norm(r + est * b) / np.sqrt(3 * len(t) - 7))
    if not np.isfinite(est) or abs(est) > 28 or rms > 1.50:
        return None
    return float(est), float(excitation), rms
