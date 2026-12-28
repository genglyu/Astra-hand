"""Register the pair to one reference RGB exposure just before regrasping.

Only the nominal table frame, calibrated camera, RGB crops and reference plan
are used here. A color-difference template matches each stick independently.
The descent is vetoed if the view is inconsistent with two reachable shafts.
"""

import numpy as np
from chop_camera import FOCAL, UV, project
from chop_pickup_grip import yaw
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.optimize import least_squares
from t800_plan import smooth
from t800_trial import AR

# Left camera at the end of the snake-around movement. The crop includes
# both tips and both handles, plus the edge where the wood leaves the table.
ORIGIN = np.r_[630, 680]
WINDOW = np.s_[680:1010, 630:962]


def grid(rgb, R, o, b):
    y, x = np.indices(rgb.shape[:2])
    ray = (
        R[:, 2]
        + np.stack((x + ORIGIN[0] + 0.5 - UV[0], y + ORIGIN[1] + 0.5 - UV[1]), axis=-1)
        @ R[:, :2].T
        / FOCAL
    )
    p = o + ray * ((b.c0[2] - o[2]) / ray[:, :, 2:3])
    return (p - b.c0) @ b.B * 1000


def tone(rgb):
    return gaussian_filter(rgb[:, :, 0].astype(float) - rgb[:, :, 2], 0.7)


def basis(im, R, org, bench, stick):
    p = grid(im, R, org, bench)
    y = 42 * (stick - 0.5)
    xy = p[:, :, :2] - [1.15, y]
    keep = (abs(xy[:, :, 0]) < 109) & (abs(xy[:, :, 1]) < 9)
    # The edge of the index finger can mask part of the upper handle.
    if stick:
        keep &= xy[:, :, 0] > -91
    gray = tone(im)
    mask = (gray > 10) & keep
    if mask.sum() < 900:
        raise ValueError("No reference silhouette")
    return xy[mask], gray[mask], y


def fit(
    im,
    R,
    org,
    bench,
    tpl,
):
    xy, expected, y = tpl
    gray = tone(im)

    def f(params):
        a, b, w = params
        points = xy @ yaw(w)[:2, :2].T + np.array([1.15 + a, y + b])
        p = project(bench.c0 + points @ bench.B[:, :2].T * 0.001, R, org) - ORIGIN - 0.5
        values = map_coordinates(gray, p[:, ::-1].T, order=1, mode="nearest")
        return (values - expected) / 70.0

    x = np.zeros(3)
    r = least_squares(
        f,
        x,
        bounds=([-10.0, -7.0, -5.0], [10.0, 7.0, 5.0]),
        loss="soft_l1",
        f_scale=0.23,
        max_nfev=25,
        gtol=1.0e-5,
        ftol=1.0e-6,
    )
    return r.x, np.sqrt(np.mean(r.fun**2))


def templates(b, rgb, R, org):
    return [basis(rgb, R, org, b, k) for k in (0, 1)]


def estimate(b, ref, rgb, R, org):
    solved = [fit(rgb, R, org, b, region) for region in ref]
    x = np.array([d[0] for d in solved])
    errors = np.array([d[1] for d in solved])
    if (
        not np.isfinite(x).all()
        or not np.isfinite(errors).all()
        or errors.max() > 0.073
        or np.any(abs(x) > [5.0, 5.0, 4.0])
    ):
        return None
    if np.max(np.abs(x[1] - x[0]) / [6.5, 4.0, 4.5]) > 1.0:
        return None
    return x, errors


def correction(xy):
    # Anchor the approach to the supporting shaft. The fingertips that move
    # the other shaft can absorb small angle and gap differences.
    x0, y0, angle = xy[0]
    x1 = xy[1, 0]
    Q = yaw(angle)[:2, :2] - np.eye(2)
    a = np.r_[x0, y0] - Q @ [0.0, -21.0]
    c = x1 - (Q @ [0.0, 21.0])[0]
    return np.r_[0.5 * (a[0] + c), a[1], angle]


def adjust(b, app, correction):
    dx, dy, phi = correction
    if abs(correction).max() < 1.0e-5:
        return app
    tick = np.arange(0, 2461, 20)
    plan, u = app
    p = plan[0, tick][:, AR]
    pos, R = map(np.array, zip(*(b.ik.fk(z) for z in p)))
    w = smooth((tick - 32) / 712) * (1.0 - smooth((tick - 1800) / 540))
    for j, v in enumerate(w):
        Q = yaw(v * phi)
        pos[j] = b.c0 + Q @ (pos[j] - b.c0) + b.B @ np.r_[v * dx, v * dy, 0.0] * 0.001
        R[j] = Q @ R[j]
    # Solve Jacobian for the small correction and interpolate the delta only.
    out = np.zeros_like(p)
    ik = b.ik
    for i in np.flatnonzero(w > 0):
        out[i] = ik.solve(pos[i], R[i], ref=p[i], reg=0.006)[0] - p[i]
    spline = CubicSpline(tick * 0.001, out, bc_type="clamped")
    t = np.arange(2461) * 0.001
    cmd = plan.copy()
    for k in range(3):
        cmd[k][:, AR] += spline(t, k)
    return cmd, u
