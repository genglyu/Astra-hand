"""Single RGB exposure before reaching. Reconstruct an orange cube on a known plane."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
from itertools import product

import mujoco as mj
import numpy as np
from chop_model import EDGE
from scipy.ndimage import label
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

SIZE = (1600, 1200)
FOV = 72.0
FOCAL = 0.5 * SIZE[1] / np.tan(np.deg2rad(0.5 * FOV))
UV = np.array(SIZE) / 2.0
CORNERS = np.array(list(product([-0.5, 0.5], repeat=3))) * EDGE


def project(xyz, R, org):
    local = (xyz - org) @ R
    return UV + FOCAL * local[..., :2] / local[..., 2:3]


def hull(center, R, org, Q=None):
    uv = project(center + (CORNERS if Q is None else CORNERS @ Q.T), R, org)
    H = ConvexHull(uv)
    xy = uv[H.vertices]
    other = np.roll(xy, -1, axis=0)
    cross = xy[:, 0] * other[:, 1] - xy[:, 1] * other[:, 0]
    return np.sum((xy + other) * cross[:, None], axis=0) / (3 * cross.sum()), H


def silhouette(rgb, R, org, prior):
    # Nominal work area and table height are known. No object coordinates,
    # depth, segmentation flags or second camera are read by the estimator.
    u, v = np.round(project(prior, R, org)).astype(int)
    x0 = max(0, u - 95)
    y0 = max(0, v - 95)
    window = rgb[y0 : v + 95, x0 : u + 95]
    r, g, b = window.astype(float).transpose(2, 0, 1)
    mask = (r > 110) & (g > 0.32 * r) & (g < 0.49 * r) & (b < 0.16 * r)
    regions, count = label(mask)
    sizes = np.bincount(regions.ravel())[1:]
    if count == 0 or np.count_nonzero(sizes > 350) != 1:
        return None
    y, x = np.nonzero(regions == np.argmax(sizes) + 1)
    return np.c_[x + x0 + 0.5, y + y0 + 0.5]


def estimate(rgb, R, org, prior, Q=None):
    pixels = silhouette(rgb, R, org, prior)
    if pixels is None:
        return None
    return fixed_pose(pixels, R, org, prior, Q)


def fixed_pose(pixels, R, org, prior, Q):
    observed = pixels.mean(0)
    center = prior.copy()
    for _ in range(3):
        pred, H = hull(center, R, org, Q)
        uv = observed - pred + project(center, R, org)
        axis = R @ np.r_[(uv - UV) / FOCAL, 1.0]
        if axis[2] > -0.25:
            return None
        center = org + (prior[2] - org[2]) / axis[2] * axis
    _, H = hull(center, R, org, Q)
    ratio = len(pixels) / H.volume
    outside = np.max(pixels @ H.equations[:, :2].T + H.equations[:, 2], axis=1)
    if not 0.94 <= ratio <= 1.065 or (outside > 1.2).mean() > 0.025:
        return None
    if np.linalg.norm(center - prior) > 0.019:
        return None
    return {
        "center": center,
        "uv": observed,
        "ratio": ratio,
        "pixels": len(pixels),
        "outline": H.points[H.vertices],
    }


def free_pose(rgb, R, org, prior, Q):
    """Fit yaw and planar translation from a calibrated silhouette.

    The same area and outlier gate applies after estimating orientation. The
    solution is local to a table alignment, with the cube's 90-degree symmetry.
    """
    pixels = silhouette(rgb, R, org, prior)
    if pixels is None:
        return None
    edge = ConvexHull(pixels)
    if len(pixels) / edge.volume < 0.975:
        return None
    # Interpolate a contour halfway between the last foreground and first
    # background pixel on each scanline. Use both scan directions.
    observed = []
    for k in range(2):
        scan, idx = np.unique(pixels[:, k], return_inverse=True)
        lo = np.full(len(scan), np.inf)
        hi = np.full(len(scan), -np.inf)
        np.minimum.at(lo, idx, pixels[:, 1 - k])
        np.maximum.at(hi, idx, pixels[:, 1 - k])
        for boundary in (lo - 0.5, hi + 0.5):
            observed.append(np.column_stack([scan, boundary])[:, :: 1 - 2 * k])
    observed = np.vstack(observed)

    def pose(x):
        return prior + np.r_[x[:2] * 0.001, 0.0], Q @ Rotation.from_euler(
            "z", x[2], degrees=True
        ).as_matrix()

    def cost(x):
        c, A = pose(x)
        expected = project(c + CORNERS @ A.T, R, org)
        eq = ConvexHull(expected).equations
        # The RGB mask excludes partially covered boundary pixels.
        return np.max(observed @ eq[:, :2].T + eq[:, 2], axis=1) + 0.35

    found = []
    for yaw in (-10.0, 0.0, 10.0):
        solve = least_squares(
            cost,
            [0.0, 0.0, yaw],
            bounds=([-19.0, -19.0, -17.0], [19.0, 19.0, 17.0]),
            max_nfev=16,
        )
        found.append((np.mean(solve.fun**2) ** 0.5, solve.x))
    rmse, best = min(found, key=lambda p: p[0])
    if rmse > 0.34 or abs(best[2]) > 13.0:
        return None
    for err, x in found:
        if err < rmse + 0.08 and (
            abs(x[2] - best[2]) > 1.8 or np.linalg.norm(x[:2] - best[:2]) > 0.65
        ):
            return None
    _, A = pose(best)
    read = fixed_pose(pixels, R, org, prior, A)
    if read is None:
        return None
    if np.linalg.norm((read["center"] - prior)[:2] * 1000 - best[:2]) > 0.60:
        return None
    read.update(yaw_deg=float(best[2]), error_px=float(rmse))
    return read


class Camera:
    def __init__(self, m):
        self.m = m
        self.d = mj.MjData(m)
        m.vis.global_.offwidth, m.vis.global_.offheight = SIZE
        m.vis.quality.offsamples = 2
        m.vis.headlight.ambient[:] = 0.52
        m.vis.headlight.diffuse[:] = 0.64
        m.vis.headlight.specular[:] = 0.28
        m.vis.map.znear = 0.02
        self.opt = mj.MjvOption()
        self.opt.geomgroup[2:] = 0
        self.opt.sitegroup[:] = 0
        self.r = mj.Renderer(m, width=SIZE[0], height=SIZE[1])

    def image(self, q, side="left"):
        if side not in ("left", "right"):
            raise ValueError(f"Unknown eye {side!r}")
        self.d.qpos[:] = q
        mj.mj_fwdPosition(self.m, self.d)
        self.r.update_scene(self.d, camera=f"o2s_{side}_rgb", scene_option=self.opt)
        eye = self.d.body(f"LINK_O2S_{side.upper()}_RGB")
        return self.r.render(), eye.xmat.reshape(3, 3).copy(), eye.xpos.copy()

    def close(self):
        self.r.close()
