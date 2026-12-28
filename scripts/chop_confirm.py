"""A synchronized pair of RGB crops authorizes horizontal travel after the lift.

Inputs are pixel colors, intrinsics, calibrated head pose and the last estimate
of the block on the table. The true position of the object is for scoring only.
"""

import numpy as np
from chop_camera import FOCAL, UV, Camera
from chop_pickup import calibration
from scipy.ndimage import label

CHECK_MS = 1820
CROP = np.s_[320:900, 500:1120]
EYES = ("left", "right")


def segment(rgb):
    r, g, b = rgb.astype(float).transpose(2, 0, 1)
    return (r > 110) & (g > 0.32 * r) & (g < 0.49 * r) & (b < 0.16 * r)


def ray(rgb, R, o):
    tags, n = label(segment(rgb))
    if not n:
        return None
    sizes = np.bincount(tags.ravel())[1:]
    y, x = np.nonzero(tags == 1 + sizes.argmax())
    uv = np.r_[x.mean() + 500.5, y.mean() + 320.5]
    unit = R @ np.r_[(uv - UV) / FOCAL, 1.0]
    crowded = np.count_nonzero(sizes >= 120) > 1
    return o, unit, len(x), uv, bool(crowded)


def stereo(pair, prior):
    beams = [ray(*p) for p in pair]
    count = [b[2] if b else 0 for b in beams]
    result = {"visible_px": count, "accepted": False}
    if not all(beams):
        return result | {"reason": "missing"}
    (o, p, _, _, a), (q, v, _, _, b) = beams
    M = np.column_stack([p, -v])
    depth = np.linalg.lstsq(M, q - o, rcond=None)[0]
    center = (o + q + depth[0] * p + depth[1] * v) * 0.5
    gap = float(1000 * np.linalg.norm(o - q + M @ depth))
    dx, dy, dz = (center - prior) * 1000
    result.update(
        center_mm=(center * 1000).tolist(),
        ray_gap_mm=gap,
        rise_mm=float(dz),
        shift_mm=float(np.hypot(dx, dy)),
    )
    if a or b:
        reason = "ambiguous"
    elif min(count) < 600 or min(count) < 0.8 * max(count):
        reason = "partial"
    elif gap > 1.6 or min(depth) < 0.1 or max(depth) > 1.2:
        reason = "mismatch"
    elif not 45 < dz < 95 or np.hypot(dx, dy) > 20:
        reason = "outside lift window"
    else:
        reason = "confirmed"
    return result | {"accepted": reason == "confirmed", "reason": reason}


def snapshots(cam, q):
    pair = []
    for side in EYES:
        photo, R, org = cam.image(q, side)
        pair.append((photo[CROP].copy(), R, org))
    return pair


def from_archive(m, q, src):
    pair = []
    for side in EYES:
        k = "lift_" + side
        R, o = calibration(m, q, side)
        np.testing.assert_array_equal(src[k + "_R"], R)
        np.testing.assert_array_equal(src[k + "_org"], o)
        pair.append((src[k], R, o))
    return pair


class Confirm:
    def __init__(self, b, saved):
        self.b = b
        self.saved = saved
        self.images = {}
        self.record = None

    def __call__(self, read):
        def decide(q):
            if self.saved is not None:
                with np.load(self.saved) as src:
                    pair = from_archive(self.b.m, q, src)
            else:
                cam = Camera(self.b.visual())
                try:
                    pair = snapshots(cam, q)
                finally:
                    cam.close()
            self.record = stereo(pair, read["center"])
            if not self.record["accepted"]:
                raise ValueError(f"Travel cancelled at lift check: {self.record}")
            for side, (rgb, R, org) in zip(EYES, pair, strict=True):
                k = "lift_" + side
                self.images.update({k: rgb, k + "_R": R, k + "_org": org})

        return round(CHECK_MS * 0.001 / self.b.m.opt.timestep), decide
