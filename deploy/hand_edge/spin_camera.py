"""Coded sleeve and a conservative, stateless image-only observation gate. NumPy only."""

import numpy as np

W, H = 480, 360
BANDS_MM = np.array([-60.0, -43.0, -27.0, 27.0, 43.0, 60.0])
BAND_WIDTH_MM = 6.0
# Each color names one axial coordinate, even when the intervening colors are absent.
TINTS = np.array(
    [[0, 0, 1], [1, 0, 1], [1, 0, 0], [0, 1, 0], [0, 1, 1], [1, 1, 0]], float
)
RAILS = np.array([[1, 0.5, 0], [0.5, 0, 1], [0.5, 1, 0], [0, 0.5, 1]], float)
CODE = np.array([-1, 0, 3, 4, 2, 1, 5, -1])
VIEW = 2


def colors(rgb):
    """Locate hue-coded pixels. The intermediate hues of the roll marks are separate."""
    if rgb.shape != (H, W, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected a 480 x 360 RGB image with uint8 samples")
    c = rgb.reshape(-1, 3)
    r, g, b = c.T
    low = np.minimum(np.minimum(r, g), b)
    high = np.maximum(np.maximum(r, g), b)
    ix = np.flatnonzero((high - low) > 55)
    v = c[ix].astype(np.int16) - low[ix, None]
    scale = high[ix].astype(np.int16) - low[ix]
    mask = (np.minimum(v, scale[:, None] - v) * 6 < scale[:, None]).all(1)
    bits = 2 * v[mask] > scale[mask, None]
    return ix[mask], CODE[bits[:, 0] * 4 + bits[:, 1] * 2 + bits[:, 2]]


def read(rgb):
    ix, labels = colors(rgb)
    y, x = np.divmod(ix, W)
    v = np.zeros((6, 8))
    for j in range(6):
        k = labels == j
        n = int(k.sum())
        if n < 12:
            continue
        a = x[k] + 0.5
        b = y[k] + 0.5
        xx, yy = a.mean(), b.mean()
        dx, dy = a - xx, b - yy
        v[j] = (
            xx,
            yy,
            n,
            dx @ dx / n,
            dy @ dy / n,
            dx @ dy / n,
            np.hypot(dx, dy).max(),
            np.min(np.minimum.reduce([a, b, W - a, H - b])),
        )
    return v


FOCAL = 955.0
PRINCIPAL = np.array([W / 2, H / 2])
T = BANDS_MM / 60.0
# Projected visible side of the color band is closer to the camera than its physical axis.
RADIUS = 0.006045
# Known side of the hand for this repeated skill, expressed in the fixed camera frame.
POLE_CAMERA = np.array([-0.76338610, 0.63938302, -0.09182054])


def fits(v, indices):
    """Fit one projective 1-D coordinate to both image axes, then check full-ring support."""
    ids = np.asarray(indices)
    t = T[ids]
    a = v[ids, :2]
    if len(ids) < 4 or not (t.min() < 0 < t.max()) or np.ptp(t) < 100.0 / 60.0:
        return
    short = len(ids) == 4 and (ids[0] != 0 or ids[-1] != 5)
    e = a[-1] - a[0]
    span = np.linalg.norm(e)
    if span < 55.0:
        return
    e = e / span
    # Reversed labels, merged colors and implausible inter-band spacing are not depth cues.
    steps = np.diff(a, axis=0) @ e / np.diff(t)
    if np.min(steps) < 34.0 or np.max(steps) > 146.0:
        return
    y = (a - a.mean(0)) @ e
    m = np.column_stack([np.ones(len(t)), t, -y * t])
    k = np.linalg.lstsq(m, y, rcond=None)[0][-1]
    if abs(k) > 0.112:
        return
    b = np.column_stack([np.ones(len(t)), t / (1.0 + k * t)])
    center, slope = np.linalg.lstsq(b, a, rcond=None)[0]
    residual = np.linalg.norm(a - b @ np.vstack([center, slope]), axis=1)
    if residual.max() > (0.235 if short else 0.50 if len(ids) < 6 else 0.80):
        return
    ray = np.r_[(center - PRINCIPAL) / FOCAL, 1.0]
    vec = np.r_[slope / FOCAL, 0.0] + ray * k
    z = 0.060 / np.linalg.norm(vec)
    if not 0.46 < z < 0.63 or np.linalg.norm(slope) < 57.0:
        return
    n = vec * z / 0.060
    if n @ POLE_CAMERA < 0.41:
        return
    facing = ray - ray.dot(n) * n
    facing /= np.linalg.norm(facing)
    world = z * ray + 0.25 * np.pi * RADIUS * facing
    # Diameter transverse to projected axis, local perspective scale, and support area.
    A, B, C = v[ids, 3:6].T
    diam = np.sqrt(
        12.0 * np.maximum(0.0, A * e[1] ** 2 + B * e[0] ** 2 - 2.0 * C * e[0] * e[1])
    )
    zeta = 1.0 + k * t
    width = (2 * RADIUS) * FOCAL / (z * zeta)
    base = np.linalg.norm(slope) * BAND_WIDTH_MM / 60.0 / zeta**2
    ratio = v[ids, 2] / (width * base)
    if np.min(ratio) < (0.954 if short else 0.942) or np.max(ratio) > 1.265:
        return
    if np.min(diam / width) < 0.91 or np.max(diam / width) > 1.15:
        return
    geom = world[None] + n[None] * BANDS_MM[:, None] * 0.001
    uv = PRINCIPAL + FOCAL * geom[:, :2] / geom[:, 2:3]
    obs = np.r_[world, n, center, slope, k]
    return obs, uv, round(float(residual.max()), 6)


def observe(v):
    """Return None on a one-sided, malformed or ambiguous observation. No substitute zeros."""
    import itertools

    if v.shape != (6, 8) or not np.isfinite(v).all():
        return
    ids = np.where((v[:, 2] >= 96) & (v[:, 6] <= 17.0) & (v[:, 7] > 1.0))[0]
    if len(ids) < 4 or ids[0] >= 3 or ids[-1] < 3:
        return
    for count in range(len(ids), 3, -1):
        possible = []
        for subset in itertools.combinations(ids, count):
            res = fits(v, subset)
            if res is not None:
                possible.append((*res, subset))
        if not possible:
            continue
        # Competing correspondences that imply distinct corrections invalidate the frame.
        if len(possible) > 1:
            a = np.stack([x[0] for x in possible])
            if (
                np.linalg.norm(np.ptp(a[:, :3], axis=0)) > 0.006
                or np.linalg.norm(np.ptp(a[:, 3:6], axis=0)) > 0.05
            ):
                return
        choice = min(possible, key=lambda item: item[2])
        # Never silently discard a well-supported patch on the wrong side of the hand.
        excluded = np.setdiff1d(ids, np.array(choice[-1]))
        if len(excluded) and np.any(
            np.linalg.norm(v[excluded, :2] - choice[1][excluded], axis=1) > 21.0
        ):
            return
        return choice


def sensitivity(result, angular=False):
    """Local worst-case depth (mm/px) and axis direction (degrees/px) sensitivities."""
    raw, _uv, _res, ids = result
    t = T[np.asarray(ids)]
    p, slope, k = raw[6:8], raw[8:10], raw[10]
    l = np.linalg.norm(slope)
    e = slope / l
    u = t / (1.0 + t * k)
    d = np.column_stack([np.ones_like(u), u, -l * u * u])
    ray = np.r_[(p - PRINCIPAL) / FOCAL, 1.0]
    h = np.r_[e / FOCAL, 0.0]
    vec = l * h + k * ray
    z = 0.060 / np.linalg.norm(vec)
    deriv = np.column_stack([h * k, h, ray]) @ np.linalg.pinv(d)
    grad = -z * (vec @ deriv) / np.dot(vec, vec)
    depth = float(np.abs(grad).sum() * 1000.0)
    if not angular:
        return depth
    n = vec / np.linalg.norm(vec)
    direction = (np.eye(3) - np.outer(n, n)) @ deriv / np.linalg.norm(vec)
    return depth, float(np.degrees(np.linalg.norm(direction, axis=0).sum()))


def trusted(result):
    """Withhold sensitive depth estimates. The controller only uses the 2-D projection."""
    if result is None:
        return False
    _raw, _uv, res, ids = result
    if len(ids) < 5 or res > (0.21 if len(ids) < 6 else 0.32):
        return False
    depth, angle = sensitivity(result, angular=True)
    eps = max(0.16, 1.7 * res)
    return depth * eps < 5.2 and angle * eps < 2.6


def metric_pose(result):
    """A separately gated, optional estimate. Values are in the camera frame, in meters."""
    if not trusted(result):
        return None
    raw = result[0]
    return raw[:3].copy(), raw[3:6].copy()


def feature(image):
    result = observe(read(image))
    if result is None:
        return None
    return result[1][[0, -1]].copy()


LAGS_MS = np.array([100, 60, 20])


def vector(pixels, valid, mean):
    x = np.where(valid[..., None, None], pixels, mean)
    return np.concatenate([x.reshape(*x.shape[:-3], -1), valid.astype(float)], axis=-1)


def output(net, x, key):
    z = (x - net[key + "mu"]) * net[key + "scale"]
    z = np.clip(z, -5, 5)
    for i in range(3):
        z = z @ net[f"{key}w{i}"] + net[f"{key}b{i}"]
        if i < 2:
            z = np.maximum(z, 0.0)
    return z


def decide(net, pixels, mode="camera", phase="steer"):
    """The entire decision boundary. In particular, no metric depth or tactile data is passed in."""
    valid = np.isfinite(pixels).all(axis=(-1, -2))
    valid &= (abs(pixels - net["median"]) < net["spread"]).all(axis=(-1, -2))
    x = vector(pixels, valid, net["median"])
    pred = output(net, x, phase)
    score = pred[..., : len(net[phase])]
    default = int(net[phase + "fallback"])
    good = valid.sum(-1) >= 2
    choice = score.argmax(-1)
    pose = pred[..., len(net[phase]) :] * net[phase + "std"] + net[phase + "center"]
    if phase == "steer" and "feedback" in net:
        choice = np.full_like(choice, len(net["steer"]))
    elif phase == "steer" and "rule" in net:
        choice = switch(pose, net["rule"])
    if phase == "brake" and "common_brake" in net:
        choice = np.full_like(choice, default)
    if mode == "fixed":
        choice = np.full_like(choice, 0 if phase == "steer" else default)
    elif mode == "clock":
        choice = np.full_like(choice, default)
    elif mode == "camera":
        choice = np.where(good, choice, default)
    else:
        raise ValueError(mode)
    return choice, valid, np.where(good[..., None], pose, np.nan)


def command(net, stage, action, pose):
    """The last steering slot denotes the continuous, bounded feedback correction."""
    if stage == "steer" and "feedback" in net and int(action) == len(net["steer"]):
        if not np.isfinite(pose).all():
            return net["steer"][int(net["steerfallback"])]
        z = (pose[net["feedback_fields"]] - net["feedback_center"]) / net[
            "feedback_scale"
        ]
        coeff = net["feedback"]
        shift = coeff[0] + np.einsum("i,itj->tj", np.clip(z, -2.1, 2.1), coeff[1:])
        return np.clip(
            net["steer"][0] + np.clip(shift, -0.23, 0.23), net["lo"], net["hi"]
        )
    return net[stage][int(action)]


class Holdover:
    """Replay a previously accepted motor segment for at most one missed window.

    This stores commands, never a substitute position. A blind start uses the same
    fallback as the original policy. The next opportunity to update expires the memory.
    """

    def __init__(self):
        self.last = None

    def apply(self, time_ms, net, key, choice, valid, pose):
        raw = command(net, key, choice, pose)
        if key != "steer" or "feedback" not in net:
            self.last = None
        elif int(choice) == len(net["steer"]) and np.count_nonzero(valid) >= 2:
            self.last = (time_ms, raw.copy())
        else:
            old = self.last
            self.last = None
            if old is not None and time_ms - old[0] == int(net["period"]):
                return old[1], len(net["steer"]) + 1
        return raw, int(choice)


class Agent:
    """25 Hz RGB input. A 500 Hz servo plays one corrected segment at a time."""

    def __init__(self, path, retain=False):
        with np.load(path, allow_pickle=False) as f:
            self.net = dict(f)
        self.memory = Holdover() if retain else None

    def step(self, now, frames, stop=False):
        pixels = np.full((3, 2, 2), np.nan)
        for i, t in enumerate(now - LAGS_MS):
            if t < 0 or t not in frames:
                continue
            p = feature(frames[t])
            if p is not None:
                pixels[i] = p
        key = "brake" if stop else "steer"
        decision, valid, pose = decide(self.net, pixels, "camera", key)
        if self.memory is not None:
            u, a = self.memory.apply(now, self.net, key, decision, valid, pose)
            return u, a, valid, pose
        return command(self.net, key, decision, pose), int(decision), valid, pose


def switch(pose, parameters):
    """Decision tree on predicted seam state. Parameters are learned by multi-cycle rollouts."""
    a, b, c, d, e, f, g, h, k, emergency = np.moveaxis(np.asarray(parameters), -1, 0)
    x, z, v = pose[..., 0], pose[..., 2], pose[..., 5]
    error = v + (x - 7.0) * e + (z - f) * g
    mid = np.where(error < b, a, np.where(error > d, c, h))
    return np.where(x > k, emergency, mid).astype(int)
