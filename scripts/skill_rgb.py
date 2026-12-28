"""Estimate an unmarked card or coin in desk millimetres from calibrated RGB."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.optimize import minimize_scalar
from scipy.spatial import ConvexHull
from skill_world import EYE, FOCAL, SIZE

CARD = np.array([63.5, 88.9])
RADIUS = 14.0
THICK = {"card": 0.2, "coin": 2.1}


@dataclass(frozen=True)
class Sight:
    kind: str
    xy: np.ndarray
    yaw: float
    fraction: float

    @property
    def thickness(self):
        return THICK[self.kind]


def axes(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]])


def region(rgb, kind):
    """Keep connected regions of light stock or brass. Ignore the printed suit."""
    r, g, b = np.moveaxis(rgb.astype(np.int16), -1, 0)
    if kind == "card":
        mask = (r > 160) & (g > 145) & (g - b > 21) & (r - b > 33) & (r - g < 48)
    else:
        mask = (r > 170) & (g > 88) & (r - g > 53) & (g - b > 65)
    cc, n = ndimage.label(mask)
    if n == 0:
        return None
    counts = np.bincount(cc.ravel())
    keep = counts > (100 if kind == "card" else 50)
    keep[0] = False
    mask = keep[cc]
    if kind == "card":
        mask = ndimage.binary_fill_holes(mask)
    v, u = np.nonzero(mask)
    if (
        len(u) < 140
        or 0 in [u.min(), v.min()]
        or u.max() == SIZE[0] - 1
        or v.max() == SIZE[1] - 1
    ):
        return None
    return np.c_[u + 0.5 - SIZE[0] / 2, SIZE[1] / 2 - v - 0.5]


def rectangle(points, yaw):
    # A continuous fit of the unoccluded rectangle fixes the axis ordering.
    # While the index covers the centre, use spans of the visible edge segments.
    hull = points[ConvexHull(points).vertices]
    if yaw is None:
        _, v = np.linalg.eigh(np.cov(points.T))
        prior = np.arctan2(v[1, 0], v[0, 0])
        result = minimize_scalar(
            lambda a: np.prod(np.ptp(hull @ axes(a), axis=0)),
            bounds=(prior - 0.12, prior + 0.12),
            method="bounded",
        )
        yaw = (result.x + np.pi / 2) % np.pi - np.pi / 2
        p = hull @ axes(yaw)
        if np.max(abs(np.ptp(p, axis=0) - CARD)) > 1.4:
            return None
        return (p.max(0) + p.min(0)) * 0.5 @ axes(yaw).T, yaw

    p = points @ axes(yaw)
    xy = []
    for k, length in enumerate(CARD):
        x = p[:, k]
        lo, hi = x.min(), x.max()
        error = length - (hi - lo)
        if error < -3.5:
            return None
        if error < 1.0:
            xy.append(0.5 * (lo + hi))
            continue
        spans = [np.ptp(p[abs(x - u) < 1.1, 1 - k]) for u in (lo, hi)]
        if max(spans) < 9:
            return None
        xy.append(lo + length / 2 if spans[0] > spans[1] else hi - length / 2)
    return np.array(xy) @ axes(yaw).T, yaw


def circle(points):
    # The projected rim is still measurable beyond the pad. Drop the two
    # vertices of a short occlusion chord if they bias the least-squares fit.
    h = points[ConvexHull(points).vertices]
    for _ in range(2):
        if len(h) < 7:
            return None
        target = (h * h).sum(1)
        x, y, _ = np.linalg.lstsq(np.c_[2 * h, np.ones(len(h))], target, rcond=None)[0]
        xy = np.array([x, y])
        r = np.linalg.norm(h - xy, axis=1)
        h = h[abs(r - np.median(r)) < 0.6]
    if abs(np.median(r) - RADIUS) > 1.0 or np.std(r) > 0.65:
        return None
    return xy, 0.0


def locate(rgb, *, previous=None, lift=0.0):
    """Use full contours to authorize a pickup and partial ones for tracking."""
    if rgb is None or rgb.shape != (SIZE[1], SIZE[0], 3) or rgb.dtype != np.uint8:
        return None
    known = previous is not None
    choices = [previous.kind] if known else ("card", "coin")
    for kind in choices:
        pix = region(rgb, kind)
        if pix is None:
            continue
        scale = (EYE[2] - THICK[kind] - lift) / FOCAL
        area = CARD.prod() if kind == "card" else np.pi * RADIUS**2
        frac = len(pix) * scale**2 / area
        if not ((0.28 if known else 0.91) < frac < 1.08):
            continue
        points = EYE[:2] + scale * pix
        if np.min(np.ptp(points, axis=0)) < 9:
            continue
        result = (
            rectangle(points, previous.yaw if known else None)
            if kind == "card"
            else circle(points)
        )
        if result is not None:
            xy, yaw = result
            return Sight(kind, xy, float(yaw), float(frac))
    return None
