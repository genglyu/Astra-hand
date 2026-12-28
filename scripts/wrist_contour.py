"""Bidirectional outline comparison in an empty-hand calibration booth."""

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt, median_filter
from wrist_profile import SIZE


def edge(img):
    if img.shape != (SIZE[1], SIZE[0], 3) or img.dtype != np.uint8:
        raise ValueError("Unscaled 640 x 400 RGB images required")
    hand = median_filter(img.min(axis=2), 3) > 32
    return (hand ^ binary_erosion(hand))[6:-6, 6:-6]


def distance(a, b):
    left, right = edge(a), edge(b)
    if not (
        700 <= left.sum() <= 3200
        and 0.85 * left.sum() <= right.sum() <= 1.15 * left.sum()
    ):
        return None
    d = np.r_[
        distance_transform_edt(~left)[right], distance_transform_edt(~right)[left]
    ]
    return {
        "mean_clipped_px": float(np.minimum(d, 6.0).mean()),
        "p90_px": float(np.percentile(d, 90)),
    }


def compare(template, current):
    result = [distance(a, b) for a, b in zip(template, current, strict=True)]
    if len(result) != 2 or None in result:
        return {"aligned": False, "reason": "unusable empty-hand contours"}
    errors = [x["mean_clipped_px"] for x in result]
    ok = (
        max(errors) < 1.13
        and np.mean(errors) < 0.92
        and max(x["p90_px"] for x in result) <= 2.0
    )
    return {"aligned": bool(ok), "open": result[0], "closed": result[1]}
