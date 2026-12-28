"""One-sided ring geometry, conditioned on an earlier causal prediction.

Returns an inferred 2-D control cue, never a full RGB observation. The caller
keeps it out of age counters, braking evidence and the strict observer.
"""

import numpy as np
from observer import gate
from optics import RIG
from spin_camera import (
    BAND_WIDTH_MM,
    FOCAL,
    POLE_CAMERA,
    PRINCIPAL,
    RADIUS,
    VIEW,
    T,
)

CAMERA = RIG[VIEW]
BASIS = CAMERA.basis


def project(pose):
    p = pose[..., :3] * 0.001
    a = pose[..., 3:6]
    return CAMERA.project(
        p[..., None, :] + a[..., None, :] * np.array([[-0.060], [0.060]])
    )


def infer(v, prior, width, age):
    """Use two or three adjacent indexed bands, with a recent verified image.

    prior is the predicted 3-D geometry *at this exposure*, issued a tick
    earlier. Perspective depth-gradient is not identifiable from one pair,
    so retain the prior gradient and solve only the line and its span.
    """
    if age > 260 or width[0] > 15 or width[1] > 20:
        return
    if np.shape(v) != (6, 8) or not np.isfinite(v).all():
        return
    ids = np.flatnonzero((v[:, 2] >= 110) & (v[:, 6] <= 16.5) & (v[:, 7] > 1.0))
    if len(ids) not in (2, 3) or (ids[0] < 3 <= ids[-1]):
        return
    coords = v[ids, :2]
    ref = project(prior)
    line = coords[-1] - coords[0]
    length = np.linalg.norm(line)
    predicted = ref[1] - ref[0]
    if length < 18 or np.linalg.norm(predicted) < 90:
        return
    e = line / length
    if np.dot(e, POLE_CAMERA[:2]) < 0.40 or e @ predicted < 0.94 * np.linalg.norm(
        predicted
    ):
        return
    pc = BASIS @ (prior[:3] * 0.001 - CAMERA.pos)
    ac = BASIS @ prior[3:6]
    if not 0.48 < pc[2] < 0.62:
        return
    # The measured centroids are displaced toward the camera by the curved
    # barrel. Compute the perspective factor in the visible surface plane.
    k = 0.060 * ac[2] / (pc[2] - 0.25 * np.pi * RADIUS)
    t = T[ids]
    zeta = 1 + k * t
    u = t / zeta
    slope = line / (u[-1] - u[0])
    center = (coords - np.outer(u, slope)).mean(0)
    residual = np.linalg.norm(center + np.outer(u, slope) - coords, axis=1)
    if residual.max() > 0.50:
        return
    ray = np.r_[(center - PRINCIPAL) / FOCAL, 1.0]
    vec = np.r_[slope / FOCAL, 0.0] + ray * k
    depth = 0.060 / np.linalg.norm(vec)
    if abs(depth - pc[2]) > 0.030 or np.linalg.norm(slope) < 57.0:
        return
    direction = vec * (depth / 0.060)
    if direction @ POLE_CAMERA < 0.41:
        return
    A, B, C = v[ids, 3:6].T
    diam = np.sqrt(
        12.0 * np.maximum(0.0, A * e[1] ** 2 + B * e[0] ** 2 - 2.0 * C * e[0] * e[1])
    )
    diameter = 2 * RADIUS * FOCAL / (depth * zeta)
    extent = np.linalg.norm(slope) * BAND_WIDTH_MM / 60 / zeta**2
    fraction = v[ids, 2] / (diameter * extent)
    if np.min(fraction) < 0.965 or np.max(fraction) > 1.225:
        return
    if np.min(diam / diameter) < 0.93 or np.max(diam / diameter) > 1.12:
        return
    facing = ray - ray.dot(direction) * direction
    facing /= np.linalg.norm(facing)
    middle = depth * ray + 0.25 * np.pi * RADIUS * facing
    both = middle + np.outer([-0.06, 0.06], direction)
    xy = PRINCIPAL + FOCAL * both[:, :2] / both[:, 2:]
    if not gate(xy.ravel()) or np.linalg.norm(xy - ref, axis=1).max() > 24:
        return
    return xy
