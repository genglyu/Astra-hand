"""Recover the center of an unmarked beveled token in one RGB exposure.

The disk has two plausible inclinations when viewed in perspective. A
calibrated thumb-index pose, and the palm support normal at short range,
supply the priors for this trick. No contact flags, depth or segmentation.
"""

import numpy as np
from scipy.ndimage import label
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from wrist_profile import CHAMFER, DIAMETER, DISK, SIZE, THICKNESS, UV, F, P, R, disk


def unit(x):
    return x / np.linalg.norm(x)


THETA = np.linspace(0.0, 2 * np.pi, 48, endpoint=False)
DIRECTIONS = np.c_[np.cos(THETA), np.sin(THETA)]
PINCH_NORMAL = disk()[:, 2]


def brass(rgb):
    r, g, b = rgb.transpose(2, 0, 1).astype(np.float32)
    return (r > 69.0) & (g > 0.38 * r) & (g < 0.75 * r) & (b < 0.33 * r)


def hypotheses(pts, bd, origin=P):
    # Pixel centers underestimate the support line by a fraction of a pixel.
    s = (bd @ DIRECTIONS.T).max(0) + 0.26
    planes = np.c_[DIRECTIONS, -s / F]
    squared = (planes * planes).sum(1)
    z = unit(np.r_[pts.mean(0), F])
    right = unit(np.cross(z, [0.0, 1.0, 0.0]))
    up = np.cross(z, right)
    w, V = np.linalg.eigh(np.cov(pts.T))
    radius = DIAMETER / 2
    half = THICKNESS / 2
    major = 2 * np.sqrt(w[-1])
    c = z * radius * F / (major * z[2])
    e = unit(np.r_[V[:, 0], 0.0] - (V[:, 0] @ z[:2]) * z)
    cos = np.clip(np.sqrt(w[0] / w[-1]) - 0.06, 0.04, 0.99)

    def normal(x):
        return unit(x[3] * right + x[4] * up + z)

    def residual(x):
        # A ray plane tangent to the silhouette touches the rim. The
        # support function accounts for both parallel faces and both bevels.
        u = abs(planes @ normal(x))
        v = np.sqrt(np.maximum(squared - u * u, 0.0))
        offset = radius * v + half * u - CHAMFER * np.minimum(u, v)
        return (planes @ x[:3] + offset) * (F / c[2])

    tangent = e * np.sqrt(1 - cos**2) / cos
    for sign in (1, -1):
        initial = np.r_[c, sign * (tangent @ right), sign * (tangent @ up)]
        ans = least_squares(
            residual, initial, max_nfev=18, ftol=1.0e-6, loss="soft_l1", f_scale=0.26
        )
        n = R @ normal(ans.x)
        yield (
            R @ ans.x[:3] + origin,
            n * np.sign(n[0]),
            float(np.sqrt(np.mean(ans.fun**2))),
            float(np.max(abs(ans.fun))),
        )


def locate(rgb, *, origin=P):
    if rgb.shape != (SIZE[1], SIZE[0], 3) or rgb.dtype != np.uint8:
        raise ValueError("Require one calibrated, unscaled RGB frame")
    f, _ = label(brass(rgb))
    sizes = np.bincount(f.ravel())[1:]
    if np.count_nonzero(sizes > 240) != 1:
        return {"accepted": False, "reason": "missing or multiple objects"}
    v, u = np.nonzero(f == sizes.argmax() + 1)
    pts = np.c_[u + 0.5, v + 0.5] - UV
    info = {"pixels": len(v)}
    if (
        not 1150 <= len(v) <= 11000
        or np.min(np.ptp(pts, 0)) < 10.0
        or np.any(abs(pts) > UV - 3.0)
    ):
        return {**info, "accepted": False, "reason": "extent or clipping"}
    hull = ConvexHull(pts)
    if not 0.985 < len(pts) / hull.volume < 1.07:
        return {**info, "accepted": False, "reason": "incomplete silhouette"}
    candidates = list(hypotheses(pts, pts[hull.vertices], origin))

    # The nominal pinch faces the wrist. At the near end of the corridor
    # the token tips toward the flat palm. Both priors are in hand coordinates.
    def rank(item):
        p, n, e, _ = item
        weight = np.clip((p[0] - 22.0) / 12.0, 0.0, 1.0)
        prior = unit(weight * PINCH_NORMAL + (1 - weight) * np.r_[1.0, 0.0, 0.0])
        return e + 0.30 * (1.0 - n @ prior)

    p, n, e, a = min(candidates, key=rank)
    info.update(rms_px=e, worst_px=a)
    if e > 0.49 or a > 2.15:
        return {**info, "accepted": False, "reason": "not a complete disk"}
    if not (
        16.0 < p[0] < 94.0
        and -28.0 < p[1] < 46.0
        and 43.0 < p[2] < 131.0
        and n[0] > 0.49
    ):
        return {
            **info,
            "accepted": False,
            "reason": "outside the grasp or landing corridor",
        }
    return {**info, "accepted": True, "center_mm": p.tolist(), "normal": n.tolist()}


def phase(measurement):
    if not measurement["accepted"]:
        return "unknown"
    p = np.array(measurement["center_mm"])
    if np.linalg.norm(p - DISK) < 3.0 and measurement["normal"] @ PINCH_NORMAL > 0.94:
        return "pinch"
    if (
        18.5 < p[0] < 24.0
        and abs(p[1]) < 17.0
        and 50.0 < p[2] < 86.0
        and measurement["normal"][0] > 0.96
    ):
        return "palm"
    return "between"
