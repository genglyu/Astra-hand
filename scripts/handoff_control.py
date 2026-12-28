"""Plan a left fingertip pinch from current robot encoders and wrist images.

Only a nominal object-free kinematic model is present in this module.
No environment parameters, future targets, contact data or prop poses.
All distances in the estimator and the IK are in millimetres.
"""

from functools import lru_cache

import mujoco as mj
import numpy as np
from dual_trial import MIRROR, NQ, SIDES
from dual_vision import extrinsics
from magic_drop_plan import EDGE
from pass_plan import MEETING, frames
from scipy.ndimage import label
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from t800_dual import AL, LEFT_PALM, PALMS
from t800_model import build
from wrist_coin import DIRECTIONS, PINCH_NORMAL, brass, unit
from wrist_profile import CHAMFER, DIAMETER, DISK, THICKNESS, UV, F


@lru_cache(maxsize=1)
def robot():
    m = build(visual=False, wrists=True)
    assert m.nq == m.nv == m.nu == NQ
    return m


def read(enc):
    m = robot()
    if enc.shape != (NQ,) or not np.all(np.isfinite(enc)):
        raise ValueError("Expected the 73 current robot angles")
    d = mj.MjData(m)
    d.qpos[:] = enc
    mj.mj_kinematics(m, d)
    return d


def pads(d, side):
    B = MIRROR if side == "left" else np.eye(3)
    pts = []
    for j, key in enumerate(("thumb", "index")):
        b = d.body(side + "_" + key + "_DP")
        pts.append(1000 * b.xpos + b.xmat.reshape(3, 3) @ B @ EDGE[j])
    return np.array(pts)


def slot(d):
    left = d.body(LEFT_PALM)
    return 1000 * left.xpos + left.xmat.reshape(3, 3) @ MIRROR @ DISK


def sense(enc):
    d = read(enc)
    donor, receiver = (pads(d, side) for side in SIDES)
    right = d.body(PALMS["right"])
    R = right.xmat.reshape(3, 3)
    mid = donor.mean(0)
    return {
        "finger_center": mid,
        "left_center": receiver.mean(0),
        "right_span": float(np.linalg.norm(donor[1] - donor[0])),
        "left_span": float(np.linalg.norm(receiver[1] - receiver[0])),
        "slot": slot(d),
        "R": R,
        "right_origin": 1000 * right.xpos,
    }


def solve(enc, center, ref=None):
    """Fit the receiving palm to the measured rim with seven joint limits."""
    m = robot()
    d = read(enc)
    left, right = frames(m)
    donor = d.body(PALMS["right"]).xmat.reshape(3, 3)
    target = donor @ right.T @ left
    if ref is None:
        ref = MEETING[:7]
    lo, hi = m.jnt_range[AL].T

    def error(q):
        d.qpos[AL] = q
        mj.mj_kinematics(m, d)
        b = d.body(LEFT_PALM)
        B = b.xmat.reshape(3, 3)
        return np.r_[
            slot(d) - center,
            120 * Rotation.from_matrix(B @ target.T).as_rotvec(),
            2.0 * (q - ref),
        ]

    fit = least_squares(
        error,
        ref,
        bounds=(lo + 0.014, hi - 0.014),
        max_nfev=24,
        ftol=1.0e-8,
        gtol=1.0e-8,
    )
    xyz = np.linalg.norm(fit.fun[:3])
    arc = np.rad2deg(np.linalg.norm(fit.fun[3:6]) / 120)
    return fit.x, {
        "ik_mm": float(xyz),
        "ik_degrees": float(arc),
        "reachable": bool(xyz < 0.3 and arc < 1.0),
    }


def outline(image, c, B):
    mask = brass(image)
    ids, _ = label(mask)
    sizes = np.bincount(ids.ravel())[1:]
    if sum(sizes > 200) != 1:
        return None
    v, u = np.nonzero(ids == 1 + sizes.argmax())
    pts = np.c_[u + 0.5, v + 0.5] - UV
    if (
        len(u) < 3000
        or len(u) > 5700
        or min(np.ptp(pts, axis=0)) < 48
        or np.any(np.abs(pts) > UV - 3)
    ):
        return None
    hull = ConvexHull(pts)
    if not 0.967 < len(u) / hull.volume < 1.06:
        return None
    support = (pts[hull.vertices] @ DIRECTIONS.T).max(0) + 0.26
    planes = np.c_[DIRECTIONS, -support / F] @ B.T
    return planes, np.sum(planes**2, axis=1), c, B[:, 2]


def stereo(enc, images):
    """Use the rim to correct an encoder-only estimate *before* closing.

    Each camera contributes tangent planes for the same known disk.
    The optical refinement must agree with the independent hand estimate.
    """
    views = extrinsics(robot(), enc)
    obs = sense(enc)
    center = obs["finger_center"]
    normal = obs["R"] @ PINCH_NORMAL
    u = unit(np.cross(normal, np.eye(3)[np.argmin(abs(normal))]))
    v = unit(np.cross(normal, u))
    planes = [
        outline(images[s], c, B) for s, (_, _, c, B) in zip(SIDES, views, strict=True)
    ]
    if any(z is None for z in planes):
        return {"ok": False, "reason": "ambiguous outline"}

    def residual(x):
        point = center + x[:3]
        n = unit(normal + u * x[3] + v * x[4])
        parts = []
        for M, sq, origin, axis in planes:
            a = abs(M @ n)
            b = np.sqrt(np.maximum(0, sq - a * a))
            delta = point - origin
            rad = DIAMETER / 2 * b + THICKNESS / 2 * a - CHAMFER * np.minimum(a, b)
            parts.append((M @ delta + rad) * (F / (axis @ delta)))
        return np.concatenate(parts)

    fit = least_squares(
        residual, np.zeros(5), max_nfev=28, loss="soft_l1", f_scale=0.30
    )
    px = fit.fun.reshape(2, -1)
    worst = float(np.max(np.abs(px)))
    rms = float(np.sqrt((px**2).mean(1)).max())
    shift = float(np.linalg.norm(fit.x[:3]))
    tilt = float(np.rad2deg(np.arctan(np.linalg.norm(fit.x[3:]))))
    ok = bool(fit.success and rms < 0.62 and worst < 2.7 and shift < 3.65 and tilt < 16)
    return {
        "ok": ok,
        "world_mm": (center + fit.x[:3]).tolist(),
        "rms_px": rms,
        "worst_px": worst,
        "encoder_disagreement_mm": shift,
        "tilt_deg": tilt,
    }
