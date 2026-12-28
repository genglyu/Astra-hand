"""Two calibrated wrist cameras independently see a pinched disk.

All geometry in this module is computed from encoders and raw RGB. The
non-holding hand sees a thin edge. It can veto a release, but cannot use a
single near-edge-on silhouette to assert 3-D occupancy.
"""

import mujoco as mj
import numpy as np
from dual_trial import MIRROR, NQ, SIDES
from scipy.ndimage import label
from scipy.spatial import ConvexHull
from t800_dual import PALMS
from wrist_coin import DIRECTIONS, brass, unit
from wrist_profile import CHAMFER, DIAMETER, LOW, THICKNESS, UV, F, R
from wrist_review import detect
from wrist_sensor import CAM, LEFT_CAM, Reader

MATS = (np.eye(3), MIRROR)
CAMERAS = (CAM, LEFT_CAM)


def observe(rgb, side):
    # Keep native camera pixels on disk. Convert to the canonical frame
    # for the detector shared with the right-hand setup.
    canonical = rgb if side == "right" else rgb[::-1]
    return detect(canonical, LOW)


def extrinsics(m, encoders):
    if encoders.shape != (NQ,):
        raise ValueError("Expected 73 joint encoders only")
    d = mj.MjData(m)
    d.qpos[:NQ] = encoders
    mj.mj_kinematics(m, d)
    result = []
    for side, s in zip(SIDES, MATS, strict=True):
        h = d.body(PALMS[side])
        # The first transform maps canonical palm points to world. On the
        # left this includes reflection, but the physical optical frame
        # (last transform) is always a proper rotation.
        A = h.xmat.reshape(3, 3) @ s
        result.append((h.xpos.copy() * 1000.0, A, h.xpos * 1000.0 + A @ LOW, A @ R @ s))
    return result


def cross_check(view, primary, other, side):
    if primary["phase"] != "pinch":
        return {"accepted": False, "reason": "no reliable primary pinch"}
    i = SIDES.index(side)
    palm, rot, c1, _ = view[i]
    _, _, c2, B = view[1 - i]
    xyz = palm + rot @ primary["center_mm"]
    n = rot @ primary["normal"]
    ids, _ = label(brass(other))
    sizes = np.bincount(ids.ravel())[1:]
    if np.count_nonzero(sizes > 100) != 1:
        return {"accepted": False, "reason": "need one secondary silhouette"}
    v, u = np.nonzero(ids == 1 + sizes.argmax())
    pts = np.c_[u + 0.5, v + 0.5] - UV
    if (
        not 340 <= len(u) <= 4200
        or np.any(abs(pts) > UV - 3.0)
        or np.min(np.ptp(pts, axis=0)) < 5.0
    ):
        return {"accepted": False, "reason": "sliver or clipped edge"}
    hull = ConvexHull(pts)
    support = (pts[hull.vertices] @ DIRECTIONS.T).max(0) + 0.26
    planes = np.c_[DIRECTIONS, -support / F] @ B.T
    axial = abs(planes @ n)
    radial = np.sqrt(np.maximum(np.sum(planes * planes, axis=1) - axial**2, 0.0))
    extent = (
        DIAMETER * 0.5 * radial
        + THICKNESS * 0.5 * axial
        - CHAMFER * np.minimum(axial, radial)
    )
    delta = xyz - c2
    depth = delta @ B[:, 2]
    if depth < 35.0:
        return {"accepted": False, "reason": "behind opposite lens"}
    error = (planes @ delta + extent) * (F / depth)
    uv = (delta @ B[:, :2]) * F / depth
    mid = (pts.min(0) + pts.max(0)) / 2.0
    u1 = unit(xyz - c1)
    u2 = unit(B @ np.r_[mid, F])
    t = np.linalg.lstsq(np.c_[u1, -u2], c2 - c1, rcond=None)[0]
    a, b = c1 + t[0] * u1, c2 + t[1] * u2
    distance = float(np.linalg.norm(a - b))
    shift = float(np.linalg.norm((a + b) / 2.0 - xyz))
    angle = float(np.degrees(np.arccos(np.clip(abs(u1 @ u2), 0, 1))))
    rms = float(np.sqrt(np.mean(error**2)))
    worst = float(abs(error).max())
    miss = float(np.linalg.norm(mid - uv))
    fill = float(len(pts) / hull.volume)
    # Reject ambiguity. Never treat this near edge-on image as a second
    # frontal disk estimate. The midpoint is an independent diagnostic.
    ok = bool(
        (t > 0.0).all()
        and angle > 20.0
        and 0.975 < fill < 1.16
        and distance < 1.2
        and shift < 2.0
        and miss < 3.0
        and rms < 2.0
        and worst < 4.0
    )
    return {
        "accepted": ok,
        "pixels": len(u),
        "fill": fill,
        "ray_angle_deg": angle,
        "ray_gap_mm": distance,
        "midpoint_delta_mm": shift,
        "centroid_error_px": miss,
        "rms_px": rms,
        "worst_px": worst,
    }


class Pair:
    def __init__(self, make, saved=None):
        self.reader = Reader(make()) if saved is None else None
        self.saved = saved
        self.images = {}

    def read(self, q, side, t):
        key = f"{side}_rgb_{t}"
        if self.reader is not None:
            self.reader.camera = CAMERAS[SIDES.index(side)]
            im = self.reader.read(q)
        else:
            im = self.saved[key]
        self.images[key] = im
        return im

    def close(self):
        if self.reader:
            self.reader.close()
