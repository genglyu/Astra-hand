"""Geometric estimates from a rigid six-ring sleeve and rectified head images.

Coordinates are expressed at the right wrist. The fit has no access to the
object or the simulator. All dimensions are in meters, except image pixels.
"""

from itertools import combinations

import numpy as np
from spin_camera import BAND_WIDTH_MM, BANDS_MM, RADIUS

DIST = BANDS_MM * 0.001
OFFSETS = np.array([-0.060, 0.060])
CENTER_BOUND = np.array([0.0, -0.021, 0.145])
ALLOWED = np.array([0.058, 0.045, 0.043])
DEPTH_SHIFT = RADIUS * np.pi / 4


def monocular(points, principal, f):
    # Fit the projected ruler p(t) = c + d*t/(1+k*t).
    indices, uv = points
    t = BANDS_MM[indices] / 60.0
    y = uv - uv.mean(axis=0)
    chord = uv[-1] - uv[0]
    length = np.linalg.norm(chord)
    if length < 55.0 or np.ptp(t) < 1.65:
        return None
    along = y @ (chord / length)
    fit = np.column_stack([np.ones(len(t)), t, -along * t])
    k = np.linalg.lstsq(fit, along, rcond=None)[0][-1]
    if abs(k) > 0.23:
        return None
    b = np.column_stack([np.ones(len(t)), t / (1 + k * t)])
    center, slope = np.linalg.lstsq(b, uv, rcond=None)[0]
    err = np.linalg.norm(uv - b @ np.vstack([center, slope]), axis=1)
    if err.max() > 0.95:
        return None
    ray = np.r_[(center - principal) / f, 1.0]
    v = np.r_[slope / f, 0.0] + ray * k
    mag = np.linalg.norm(v)
    if mag < 1.0e-6:
        return None
    depth = 0.060 / mag
    if depth < 0.20 or depth > 0.58:
        return None
    n = v / mag
    off = ray - n * (ray @ n)
    p = ray * depth + DEPTH_SHIFT * off / max(np.linalg.norm(off), 1.0e-6)
    return p, n


def project(p, n, rot, org, pc, f):
    q = (p - org)[:, None, :] + DIST[None, :, None] * n
    perp = q - (q @ n)[..., None] * n
    radial = perp / np.maximum(np.linalg.norm(perp, axis=-1, keepdims=True), 1.0e-7)
    cam = (q - DEPTH_SHIFT * radial) @ rot
    dirs = np.einsum("i,kij->kj", n, rot)
    rays = cam[:, :, :2] / np.maximum(cam[:, :, 2:], 0.01)
    uv = pc[:, None] + rays * f
    tangent = dirs[:, None, :2] - rays * dirs[:, None, 2:]
    gain = f / np.maximum(cam[:, :, 2], 0.01)
    area = (
        2
        * RADIUS
        * (BAND_WIDTH_MM * 0.001)
        * gain**2
        * np.linalg.norm(tangent, axis=-1)
    )
    tangent /= np.maximum(np.linalg.norm(tangent, axis=-1, keepdims=True), 1.0e-6)
    return uv, area, tangent, 2 * RADIUS * gain, cam


def measure(p, n, rot, org, pc, f, v):
    uv, area, e, width, _ = project(p, n, rot, org, pc, f)
    err = np.linalg.norm(uv - v[:, :, :2], axis=-1)
    ratio = v[:, :, 2] / np.maximum(area, 1.0)
    dia = np.sqrt(
        12.0
        * np.maximum(
            v[:, :, 3] * e[:, :, 1] ** 2
            + v[:, :, 4] * e[:, :, 0] ** 2
            - 2.0 * v[:, :, 5] * e[:, :, 0] * e[:, :, 1],
            0.0,
        )
    )
    ok = (
        (v[:, :, 2] > 68)
        & (v[:, :, 7] > 1.1)
        & (ratio > 0.90)
        & (ratio < 1.27)
        & (dia > width * 0.87)
        & (dia < width * 1.15)
        & (v[:, :, 6] < 35.0)
    )
    return err, ok


def polish(p, n, rot, org, pc, f, v, used):
    k, j = np.where(used)
    for _ in range(3):
        uv, _, _, _, cam = project(p, n, rot, org, pc, f)
        xy = cam[k, j, :2] / cam[k, j, 2:]
        # Perspective Jacobian with an axial tangent-space constraint.
        J = (
            (rot[k, :, :2].transpose(0, 2, 1) - xy[:, :, None] * rot[k, None, :, 2])
            * f
            / cam[k, j, 2:, None]
        )
        tangent = np.eye(3) - np.outer(n, n)
        full = np.concatenate([J, DIST[j, None, None] * (J @ tangent)], axis=2)
        residual = v[k, j, :2] - uv[k, j]
        delta = np.linalg.lstsq(full.reshape(-1, 6), residual.ravel(), rcond=1.0e-8)[0]
        p = p + delta[:3]
        n = n + delta[3:]
        n = n / np.linalg.norm(n)
    return p, n


def valid(points, binocular):
    ids = np.flatnonzero(points.any(axis=0))
    if len(ids) < 4 or np.ptp(BANDS_MM[ids]) < 99 or ids[0] > 2 or ids[-1] < 3:
        return False
    return not (binocular and (points.all(axis=0).sum() < 2 or min(points.sum(1)) < 3))


def consistent_mono(p, n, mask, rot, org, pc, f, v):
    """Reject a depth solution if it depends on just one colored band.

    This bound is on the change in the fitted 3-D center, in metres. It
    supplements the image residual and area tests on partially visible bands.
    """
    for k in np.flatnonzero(mask[0]):
        subset = mask.copy()
        subset[0, k] = False
        center, axis = polish(p, n, rot, org, pc, f, v, subset)
        if np.linalg.norm(center - p) > 0.004 or n @ axis < 0.9998:
            return False
    return True


def estimate(v, rot, org, pc, f, stereo=True):
    if not stereo:
        v, rot, org, pc = v[:1], rot[:1], org[:1], pc[:1]
    if not np.isfinite(v).all():
        return None
    possible = (v[:, :, 2] > 68) & (v[:, :, 7] > 1.1) & (v[:, :, 6] < 35.0)
    if not valid(possible, stereo):
        return None
    guesses = []
    if stereo:
        ids = np.flatnonzero(possible.all(0))
        L = rot[0]
        base = (org[1] - org[0]) @ L
        if not np.allclose(base, [0.051, 0, 0], atol=1.0e-5) or not np.allclose(
            rot[0], rot[1], atol=1.0e-6
        ):
            raise ValueError("Rectified T800 Pro baseline expected")
        a = v[0, ids, :2] - pc[0]
        b = v[1, ids, :2] - pc[1]
        depth = f * base[0] / np.maximum(a[:, 0] - b[:, 0], 1.0)
        pts = (
            np.column_stack(
                [a[:, 0] / f, (a[:, 1] + b[:, 1]) / (2 * f), np.ones(len(a))]
            )
            * depth[:, None]
        ) @ L.T + org[0]
        for i, j in combinations(range(len(pts)), 2):
            if DIST[ids[j]] - DIST[ids[i]] < 0.052:
                continue
            slope = (pts[j] - pts[i]) / (DIST[ids[j]] - DIST[ids[i]])
            mag = np.linalg.norm(slope)
            if abs(mag - 1.0) > 0.095:
                continue
            n = slope / mag
            center = (pts[i] + pts[j] - (DIST[ids[i]] + DIST[ids[j]]) * n) * 0.5
            off = center - org.mean(0)
            off -= n * (off @ n)
            center += DEPTH_SHIFT * off / np.maximum(np.linalg.norm(off), 1.0e-6)
            guesses.append((center, n))
    if not guesses or not stereo:
        for k in range(len(v)):
            ids = np.flatnonzero(possible[k])
            for size in range(len(ids), 3, -1):
                for subset in combinations(ids, size):
                    ii = np.array(subset)
                    fit = monocular((ii, v[k, ii, :2]), pc[k], f)
                    if fit is not None:
                        center, axis = fit
                        guesses.append((org[k] + rot[k] @ center, rot[k] @ axis))
    candidates = []
    for p, n in guesses:
        # The known movement stays on the positive side of the palm.
        if np.any(abs(p - CENTER_BOUND) > ALLOWED) or n[0] < 0.32:
            continue
        err, shape = measure(p, n, rot, org, pc, f, v)
        keep = (err < (4.5 if stereo else 2.0)) & shape
        if not valid(keep, stereo):
            continue
        quality = keep.sum() - np.mean(err[keep]) * 0.22
        candidates.append((quality, p, n, keep))
    if not candidates:
        return None
    answers = []
    for _, p, n, keep in sorted(candidates, key=lambda x: -x[0])[:3]:
        p, n = polish(p, n, rot, org, pc, f, v, keep)
        err, shape = measure(p, n, rot, org, pc, f, v)
        good = (err < 1.0) & shape
        if not valid(good, stereo):
            continue
        if not np.array_equal(keep, good):
            p, n = polish(p, n, rot, org, pc, f, v, good)
            err, shape = measure(p, n, rot, org, pc, f, v)
        if err[good].max() > 0.9 or np.any((err > 5.0) & shape):
            continue
        if np.any(abs(p - CENTER_BOUND) > ALLOWED) or n[0] < 0.32:
            continue
        if not stereo and (len(np.where(good)[1]) < 5 or err[good].max() > 0.6):
            continue
        value = good.sum() - 0.35 * err[good].mean()
        answers.append((value, p, n, good, float(err[good].max())))
    if not answers:
        return None
    best = max(answers, key=lambda x: x[0])
    for _, p, n, good, e in answers:
        if np.linalg.norm(best[1] - p) > 0.004 or n @ best[2] < 0.999:
            return None
    if not stereo and not consistent_mono(*best[1:4], rot, org, pc, f, v):
        return None
    return best[1:]


def endpoints(result):
    if result is None:
        return np.full((2, 2), np.nan)
    from optics import RIG

    p, n, _, _ = result
    return RIG[2].project(p + OFFSETS[:, None] * n)
