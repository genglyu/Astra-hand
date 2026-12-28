"""Axial roll from four short longitudinal stripes in each of four separate windows.

Only RGB and calibration enter phase() and velocity(). The optical estimate is diagnostic,
separate from the steering policy and the stricter optional metric pose gate.
"""

import numpy as np
from spin_camera import FOCAL, PRINCIPAL, RADIUS, RAILS, W, observe, read

WINDOWS = np.array([-51.5, -35.0, 35.0, 51.5])


def stripe_colors(rgb):
    # No grayscale or primary ring colors can name a stripe.
    a = rgb.reshape(-1, 3)
    r, g, b = a.T
    low = np.minimum(np.minimum(r, g), b)
    span = np.maximum(np.maximum(r, g), b) - low
    idx = np.flatnonzero(span > 60)
    hue = (a[idx] - low[idx, None]) / span[idx, None]
    distance = np.max(abs(hue[:, None, :] - RAILS), axis=2)
    valid = np.min(distance, axis=1) < 0.145
    return idx[valid], np.argmin(distance[valid], axis=1)


def wrap(x):
    return (x + np.pi) % (2.0 * np.pi) - np.pi


def phase(rgb, fit=None):
    if fit is None:
        fit = observe(read(rgb))
    if fit is None:
        return
    raw = fit[0]
    ix, labels = stripe_colors(rgb)
    if not len(ix):
        return
    y, x = np.divmod(ix, W)
    v = np.column_stack([x, y]) + 0.5 - raw[6:8]
    length = np.linalg.norm(raw[8:10])
    e = raw[8:10] / length
    t = v @ e
    # Apparent distance from the axis estimates sin(stripe_angle - view_angle).
    depth = raw[2]
    position = 60.0 * t / (length - t * raw[10])
    normal = v @ np.array([-e[1], e[0]])
    angles = []
    weights = []
    points = []
    for z in WINDOWS:
        zoom = 1.0 + raw[10] * (z / 60.0)
        radius = RADIUS * FOCAL / (depth * zoom)
        span = length * 8.0 / 60.0 / zoom**2
        window = abs(position - z) < 6.0
        for j in range(4):
            ids = window & (labels == j)
            count = int(ids.sum())
            if count < 12:
                continue
            axis = position[ids]
            side = normal[ids]
            sine = side.mean() / radius
            if abs(sine) > 0.83 or side.std() > 1.45 or not 1.75 < axis.std() < 2.87:
                continue
            if abs(axis.mean() - z) > 1.65:
                continue
            facing = np.sqrt(1 - sine * sine)
            support = count / (span * radius * 1.84 / 6.045 * facing)
            if not 0.66 < support < 1.39:
                continue
            angles.append(j * np.pi / 2 - np.arcsin(sine))
            points.append(z)
            weights.append(count * facing**2)
    if len(angles) < 2 or min(points) > 0 or max(points) < 0:
        return
    theta = np.angle(np.average(np.exp(1j * np.array(angles)), weights=weights))
    err = abs(wrap(angles - theta))
    if err.max() > np.radians(5.0):
        return
    n = raw[3:6]
    sight = -np.r_[(raw[6:8] - PRINCIPAL) / FOCAL, 1.0]
    sight -= n * (n @ sight)
    sight /= np.linalg.norm(sight)
    return theta, n.copy(), sight, len(points), err.max()


def velocity(first, second, delta_ms):
    """The camera's viewing direction moves too. Transport the first sight line to the new normal."""
    if first is None or second is None or delta_ms <= 0 or delta_ms > 45:
        return
    theta, n, a = first[:3]
    phi, m, b = second[:3]
    if n @ m < 0.65:
        return
    r = np.cross(n, m)
    k = np.cross(r, a)
    w = a + k + np.cross(r, k) / (1.0 + n @ m)
    move = np.arctan2(m @ np.cross(w, b), w @ b)
    angle = wrap(move + theta - phi)
    if abs(angle) > 1.38:
        return
    return angle * 1000.0 / delta_ms
