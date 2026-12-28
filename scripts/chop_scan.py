"""A parked hand, one initial RGB exposure, then a complete center-of-table trial.

Only the environment places the two independent bodies. Both the first roll
and the length and direction of the carry are computed from one image.
The two subsequent exposures register the handles and the cube.
"""

import argparse

import numpy as np
from chop_camera import FOCAL, UV, Camera
from chop_chain import connect
from chop_mat import REVISED, program, rollout
from chop_mat_model import PaddedBench
from chop_model import LENGTH, OUT, RADIUS
from chop_pickup import audit, calibration
from chop_pickup_grip import yaw
from chop_pickup_plan import OFFSET
from chop_sort import GAP, pointing, spacing, spread, strokes
from scipy.optimize import least_squares
from t800_plan import defaults
from t800_trial import AR

NAME = "centered"
# Resolve the temporary pinch AND the subsequent support patch near the rim.
# The long cells outside the active region model the stiffer surrounding area.
GEOMETRY = {"center": 0.152, "halfwidth": 50.4, "pitch": 8.4, "span": 9}
WIN = np.s_[560:900, 688:1120]
PARK = np.r_[100.0, -130.0, 130.0]
REACH_MS = 1100
PRIOR = np.r_[184.0, 0.0]  # mm from a point 10 mm inboard of the edge
# A near-touching parallel pair with a nonzero displacement and yaw.
PAIR = (192.0, 2.7, 0.2, GAP)


def sticks(pair):
    """Return offsets for Bench.initial. This is the only use of the test placement."""
    px, py, angle, gap = pair
    offsets = np.array(spacing(gap))
    offsets[:, :2] += [px - 104.0, py]
    offsets[:, 2] = angle
    return offsets


def locate(b, rgb, R, o):
    """Fit two known capsules to a cropped left RGB view, with a common axis.

    For each pixel ray, evaluate the distance to each finite shaft segment.
    The union silhouette and a robust loss handle a merged foreground. Neither
    a visible line between the shafts nor a feature at an endpoint is needed.
    """
    colors = rgb.astype(float)
    yy, xx = np.indices(colors.shape[:2])
    pixels = np.stack((xx + WIN[1].start, yy + WIN[0].start), -1) + 0.5
    rays = R[:, 2] + (pixels - UV) @ R[:, :2].T / FOCAL
    p = (o + rays * ((b.c0[2] - o[2]) / rays[:, :, 2:]) - b.c0) @ b.B * 1000
    select = (abs(p[:, :, 0] - PRIOR[0]) < 148) & (abs(p[:, :, 1]) < 22)
    xy = p[select, :2]
    value = (colors[:, :, 0] - colors[:, :, 2])[select]
    opacity = np.clip((value + 30.0) / 150.0, 0.0, 1.0)
    foreground = value > 41
    obs = xy[foreground]
    if len(obs) < 1500 or not 201 < np.ptp(obs[:, 0]) < 219:
        return None
    center = (obs.max(0) + obs.min(0)) * 0.5
    direction = np.linalg.eigh(np.cov(obs.T))[1][:, 1]
    angle = (np.degrees(np.arctan2(*direction[::-1])) + 90) % 180 - 90
    radius = 1000 * RADIUS
    half = 500 * LENGTH - radius
    width = np.ptp(obs @ yaw(angle)[:2, 1]) - 2 * radius
    start = np.r_[center, angle, width]
    lo = [151.0, -12.0, -4.0, 7.5]
    hi = [217.0, 12.0, 4.0, 12.5]
    origin = (o - b.c0) @ b.B * 1000
    v = rays[select] @ b.B
    v /= np.linalg.norm(v, axis=1)[:, None]

    def render(x):
        px, py, theta, gap = x
        a = np.deg2rad(theta)
        X = np.r_[np.cos(a), np.sin(a), 0.0]
        Y = np.r_[-X[1], X[0], 0.0]
        along = v @ X
        alpha = []
        for j in (-0.5, 0.5):
            q = np.r_[px, py, 0.0] + Y * j * gap - origin
            t = v @ q
            h = np.clip((along * t - q @ X) / (1 - along**2), -half, half)
            dist = q + h[:, None] * X - (t + along * h)[:, None] * v
            norm = np.sqrt(np.einsum("ij,ij->i", dist, dist))
            alpha.append(np.clip((radius - norm) / 1.22 + 0.5, 0.0, 1.0))
        return 1 - (1 - alpha[0]) * (1 - alpha[1])

    fit = least_squares(
        lambda x: render(x) - opacity,
        start.clip(lo, hi),
        x_scale=[10.0, 5.0, 1.0, 1.0],
        bounds=(lo, hi),
        loss="soft_l1",
        f_scale=0.22,
        max_nfev=19,
        ftol=2e-5,
    )
    model = render(fit.x) > 0.5
    union = model | foreground
    iou = (model & foreground).sum() / union.sum()
    rmse = np.sqrt(np.mean(fit.fun[union] ** 2))
    px, py, theta, gap = fit.x
    # Conservative gates on projection consistency and the calibrated reach envelope.
    if not (
        iou >= 0.90
        and rmse <= 0.09
        and abs(px - PRIOR[0]) <= 14.0
        and abs(py) <= 5.0
        and abs(theta) < 1.0
        and 7.85 < gap < 10.5
    ):
        return None
    return {
        "center_mm": [float(px), float(py)],
        "yaw_deg": float(theta),
        "spacing_mm": float(gap),
        "iou": float(iou),
        "rmse": float(rmse),
    }


def park(b):
    q, R, finger, target = pointing()
    at = b.edge + b.B @ (PARK - finger) * 0.001
    A = b.B @ R
    arm, _ = b.ik.solve(at, A, reg=0.28)
    arm, err = b.ik.solve(at, A, ref=arm, reg=0.015)
    if err > 0.01:
        raise ValueError("Unreachable observation posture")
    left = np.zeros((3, 1, 58))
    left[0] = defaults(b.m, 1)
    left[0, 0, AR] = arm
    left[0, 0, b.ik.p.head] = b.look
    return left, q, target


def sweep_times(y, gap):
    # Wider initial separations need a gentler outward stroke. The two contact
    # patches of the index pad have different effective radii and loads.
    delta = np.clip(gap - GAP, 0.0, 1.8)
    return 695.0 + 14.0 * delta - 4.0 * y, 666.0 + 42.0 * delta


def sequence(b, home, xy, gap, design=None, *, moving=True):
    left, q, target = home
    dx, dy = np.asarray(xy) - [104.0, 0.0]
    point = spread(b, dx, dy, sweep_ms=sweep_times(dy, gap) if moving else None)
    _, seq, plan, cmd = program(
        b,
        design,
        revised=True,
        h=40.0,
        shift=dx - 5.0,
        grip=np.asarray(REVISED["grip"]) * 1.06,
        lateral=dy,
        pull=dx + 103.0,
        align=(0.0, -dy, REVISED["lower"]),
    )
    reach = connect(left, point[0], REACH_MS), np.tile(target, (2 * REACH_MS, 1))
    segments = {"reach": reach, **strokes(point, seq["pinch"]), **seq}
    return q, segments, plan, cmd


def scan(b, state, saved):
    if saved is None:
        cam = Camera(b.visual())
        try:
            rgb, R, o = cam.image(state.qpos)
            image = rgb[WIN].copy()
        finally:
            cam.close()
    else:
        R, o = calibration(b.m, state.qpos)
        with np.load(saved) as z:
            np.testing.assert_array_equal(z["scan_R"], R)
            np.testing.assert_array_equal(z["scan_org"], o)
            image = z["scan"]
    reading = locate(b, image, R, o)
    if reading is None:
        raise ValueError("No reliable pair in the first exposure. No reach issued.")
    return reading, {"scan": image, "scan_R": R, "scan_org": o}


def record(*, check=False, saved=False):
    b = PaddedBench(**GEOMETRY)
    path = OUT / (NAME + ".npz") if check or saved else None
    home = park(b)
    state = b.initial(home[0], home[1], OFFSET, sticks(PAIR))
    reading, images = scan(b, state, path)
    print("Initial RGB", reading, flush=True)
    plan = sequence(b, home, reading["center_mm"], reading["spacing_mm"])
    result, data = rollout(b, plan, path, guided=True, initial=state)
    result["scan"] = dict(
        reading,
        time_ms=0,
        input_mm_deg=list(PAIR),
        lateral_ramp_end_ms=list(
            sweep_times(reading["center_mm"][1], reading["spacing_mm"])
        ),
    )
    result["passed"] &= bool(not data["in_contact"][: REACH_MS * 2, :2].any())
    data.update(images)
    print("Rolling", result["sorting"], flush=True)
    return audit(b, NAME, result, data, check)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--saved", action="store_true")
    args = p.parse_args()
    record(check=args.check, saved=args.saved)
