"""Single T800 head RGB image, finger encoders and a calibrated disk template."""

import numpy as np
from chop_camera import project
from magic_coin import rim
from magic_vision import pixel_plane
from scipy.ndimage import label
from scipy.spatial import ConvexHull
from wrist_profile import DISK, PALM_UP, disk


def read_coin(image, R, o, palm, *, held):
    """Check a visible disk at the pinch, or locate it on the palm.

    These two poses have different plane and silhouette priors. Nothing
    is estimated during flight. All rejected reads have no position field.
    """
    base, frame = palm
    basis = disk() if held else PALM_UP.T @ np.diag([1.0, -1.0, -1.0])
    origin = DISK if held else np.r_[21.0, 5.0, 74.0]
    anchor = base + frame @ (origin * 0.001)
    axes = frame @ basis
    uv = project(anchor, R, o)
    hull = ConvexHull(project(anchor + 0.001 * (rim() @ axes.T), R, o))
    x, y = np.rint(uv).astype(int)
    H, W = image.shape[:2]
    if min(x, y, W - x, H - y) < 104:
        return {"accepted": False, "reason": "outside calibrated field"}
    window = image[y - 104 : y + 104, x - 104 : x + 104]
    r, g, b = window.astype(float).transpose(2, 0, 1)
    regions, count = label((r > 92) & (g > 0.40 * r) & (g < 0.73 * r) & (b < 0.30 * r))
    sizes = np.bincount(regions.ravel())[1:]
    if not count:
        return {"accepted": False, "reason": "no visible brass", "pixels": 0}
    k = np.argmax(sizes)
    area = float(sizes[k] / hull.volume)
    report = {"pixels": int(sizes[k]), "area_fraction": area}
    if np.sum(sizes > hull.volume * 0.08) != 1 or not 0.82 <= area <= 1.085:
        return {**report, "accepted": False, "reason": "ambiguous or incomplete disk"}
    v, u = np.nonzero(regions == k + 1)
    pixels = np.c_[u + 0.5 + x - 104, v + 0.5 + y - 104]
    local = pixel_plane(pixels, R, o, anchor, axes)
    span = np.ptp(local[:, :2], axis=0)
    center = local.mean(0)
    estimated = origin + basis @ center
    radius = np.linalg.norm(local[:, :2] - center[:2], axis=1)
    if min(span) < 24.0 or max(span) > 34.0 or np.percentile(radius, 97) > 17.6:
        return {**report, "accepted": False, "reason": "shape mismatch"}
    if (held and np.linalg.norm(center) > 4.0) or (
        not held and (abs(estimated[1]) > 23.0 or not 48.0 < estimated[2] < 92.0)
    ):
        return {**report, "accepted": False, "reason": "outside support region"}
    return {**report, "accepted": True, "palm_mm": estimated.tolist()}
