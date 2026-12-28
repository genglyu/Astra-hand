"""RGB observations before, during and after the nested-cup move.

A disappeared red circle is never evidence that a ball is inside the cup.
The two spots are not identifiable after full occlusion.
"""

import numpy as np
import wrist_sensor as wrist
from chop_camera import FOCAL, UV, project
from magic_cups_model import FAR, HT, NEAR, PITCH, RAD, UP, G, corners
from magic_cups_plan import AXES, POINT
from scipy.ndimage import label
from scipy.spatial import ConvexHull

HULL = corners()


def masks(rgb):
    r, g, b = rgb.astype(np.float32).transpose(2, 0, 1)
    blue = (r < 0.39 * g) & (b > 1.39 * g) & (b > 62.0) & (g > 26.0)
    red = (r > 115.0) & (g < 0.38 * r) & (b < 0.26 * r)
    return blue, red


def pixels(mask, threshold):
    component, _ = label(mask)
    sizes = np.bincount(component.ravel())[1:]
    out = []
    for i in np.flatnonzero(sizes >= threshold):
        y, x = np.nonzero(component == i + 1)
        out.append(np.c_[x + 0.5, y + 0.5])
    return out


def table_ray(uv, z, R, o, fx, origin, scale=1.0):
    ray = R @ np.r_[(uv - origin) / fx * scale, 1.0]
    if ray[2] >= -0.12:
        raise ValueError("Camera cannot see the calibrated table")
    return o + (z - o[2]) / ray[2] * ray


def ball(mask, R, o, prior, close=False):
    """Intersect with the expected support plane and verify sphere area and contour."""
    obs = pixels(mask, 70)
    if len(obs) != 1:
        return {
            "accepted": False,
            "reason": "no unique red region",
            "components": len(obs),
        }
    pts = obs[0]
    f, uv = (wrist.F, wrist.UV) if close else (FOCAL, UV)
    p = prior.copy()
    radius = RAD * 0.001
    for _ in range(3):
        z = (p - o) @ R[:, 2]
        p = table_ray(pts.mean(0), prior[2], R, o, f, uv, 1.0 - (radius / z) ** 2)
    depth = (p - o) @ R[:, 2]
    b = f * radius / np.sqrt(depth**2 - radius**2)
    a = b * np.sqrt((np.sum((p - o) ** 2) - radius**2) / (depth**2 - radius**2))
    ratio = float(len(pts) / (np.pi * a * b))
    directions = np.c_[(pts - uv) / f, np.ones(len(pts))] @ R.T
    errors = np.linalg.norm(np.cross(directions, p - o), axis=1) / np.linalg.norm(
        directions, axis=1
    )
    bound = float(np.percentile(errors, 99) / radius)
    report = {"area": ratio, "radius_p99": bound, "pixels": len(pts)}
    if not (
        0.90 < ratio < 1.075
        and 0.93 < bound < 1.07
        and np.linalg.norm(p - prior) < 0.012
        and np.all(pts > 1)
        and np.all(pts < 2 * uv - 1)
    ):
        return {
            **report,
            "accepted": False,
            "reason": "incomplete disk or inconsistent support plane",
        }
    return {**report, "accepted": True, "world_m": p.tolist()}


def cup(pts, prior, R, o):
    center = pts.mean(0)
    guess = prior.copy()
    for _ in range(5):
        uv = project(guess + 0.001 * HULL @ UP.T, R, o)
        hull = ConvexHull(uv)
        xy = uv[hull.vertices]
        following = np.roll(xy, -1, axis=0)
        cross = xy[:, 0] * following[:, 1] - xy[:, 1] * following[:, 0]
        predicted = np.sum((xy + following) * cross[:, None], axis=0) / (
            3.0 * cross.sum()
        )
        guess = table_ray(
            center - predicted + project(guess, R, o), prior[2], R, o, FOCAL, UV
        )
    dist = np.max(pts @ hull.equations[:, :2].T + hull.equations[:, 2], axis=1)
    ratio = float(len(pts) / hull.volume)
    if not (
        0.964 < ratio < 1.04
        and (dist > 1.1).mean() < 0.02
        and np.linalg.norm(guess - prior) < 0.012
    ):
        raise ValueError("No reliable initial cup registration")
    return {"base_m": guess.tolist(), "area": ratio, "pixels": len(pts)}


def register(rgb, R, o):
    blue, red = masks(rgb)
    regions = pixels(blue | red, 1500)
    if len(regions) != 2:
        raise ValueError("Two unobstructed outer cup contours required")
    regions.sort(key=lambda v: np.linalg.norm(v.mean(0) - project(NEAR, R, o)))
    left = cup(regions[0], NEAR, R, o)
    right = cup(regions[1], FAR, R, o)
    seen = ball(red, R, o, np.array(left["base_m"]) + G * (HT + RAD) * 0.001)
    if (
        not seen["accepted"]
        or np.linalg.norm(np.subtract(seen["world_m"], left["base_m"])[:2]) > 0.009
    ):
        raise ValueError("Cannot verify the ball on the near cup")
    return {"near": left, "far": right, "ball": seen}


def carried(blue, double=False, *, origin=wrist.P):
    """Wrist silhouette consistency only. Do not infer contents or a hidden pose."""
    v = np.vstack((HULL, HULL + G * PITCH)) if double else HULL
    hull = ConvexHull(wrist.project(POINT + v @ AXES.T, origin))
    components = pixels(blue, 2000)
    if len(components) != 1:
        return {"accepted": False, "reason": "missing or multiple blue silhouettes"}
    p = components[0]
    eq = hull.equations
    edge = (p @ eq[:, :2].T + eq[:, 2]).max(1)
    area = float(len(p) / hull.volume)
    extent = float(p[:, 0].max() - hull.points[:, 0].max())
    spill = float(np.mean(edge > 3.0))
    return {
        "accepted": bool(0.75 < area < 1.045 and spill < 0.026 and abs(extent) < 7.0),
        "area": area,
        "edge_error_px": extent,
        "outside": spill,
    }


def wrist_read(rgb, palm, near, stage, *, origin=wrist.P):
    p, B = palm
    blue, red = masks(rgb)
    result = {"cup": carried(blue, stage in ("regrip", "reveal"), origin=origin)}
    if stage in ("cover", "regrip"):
        result["ball"] = {
            "accepted": False,
            "reason": "opaque cover, contents unobserved",
        }
    elif stage in ("approach", "reveal"):
        z = RAD + (HT if stage == "approach" else 0.0)
        result["ball"] = ball(
            red, B @ wrist.R, p + B @ origin * 0.001, near + z * G * 0.001, True
        )
    return result
