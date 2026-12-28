"""Causal fixed-wrist observer. Only NumPy, the task clock and sensor packets.

Canonical coordinates are those of the existing right-hand turn skill. The
caller reflects a left-receiver image and orders the six indexed colors once,
at handover. Ballast estimates never determine the order of the two ends.
"""

import numpy as np
from spin_camera import POLE_CAMERA, H, W
from turn_sense import CAMERA, LAG, STEP, STEPS, recurrence, sigmoid, summarize

LEADS = (20, 40, 80)
SCALE = np.array([10, 6, 15, 0.16, 0.12, 0.16], dtype=np.float32)
TIME = np.arange(STEPS)
# raw layout: 3 x pose, log widths for center and angle at each horizon,
# local minimum radius, support / radius / still successful / pressure logits,
# signed COM offset, total mass, and friction. Units for the last three below.
OFFSET = 3 * len(LEADS) * 2
PROP_MEAN = np.array([0, 14, 0.70])
PROP_SCALE = np.array([14, 4, 0.24])


def gate(px):
    """Accept complete ordered endpoints in this fixed workspace, or abstain.

    This second check guards against damaged, reversed or partial packets
    *after* the multi-ring image fit. It never reorders an observation.
    """
    v = np.asarray(px)
    if v.shape[-1] != 4:
        raise ValueError("Expected four projected coordinates")
    xy = v.reshape(*v.shape[:-1], 2, 2)
    finite = np.isfinite(xy).all(axis=(-2, -1))
    inside = ((xy > 1) & (xy < [W - 1, H - 1])).all(axis=(-2, -1))
    line = np.where(finite[..., None], xy[..., 1, :] - xy[..., 0, :], 0)
    length = np.linalg.norm(line, axis=-1)
    return (
        finite
        & inside
        & (length >= 55)
        & (length <= 290)
        & (line @ POLE_CAMERA[:2] > 0.25 * length)
    )


def accepted(px):
    return np.where(gate(px)[..., None], px, np.nan)


def feature(model, i, q, prev, u, px, age, repeat):
    """Clock i means t = 20*i ms. Last request was issued at t-4 ms."""
    local = np.concatenate([q, q - prev, u - q], axis=-1)
    x = (local - model["base_q"][i]) / model["scale_q"]
    good = np.isfinite(px).all(axis=-1, keepdims=True)
    diff = np.where(good, (px - model["base_px"][i]) / model["scale_px"], 0)
    age = np.minimum(age, 420) / 200.0
    flags = np.stack(np.broadcast_arrays(repeat, age), axis=-1)
    timing = np.broadcast_to(model["timing"][i], (*q.shape[:-1], 8))
    combined = np.concatenate([x, diff, good, timing, flags], axis=-1)
    return np.clip(combined, -5.0, 5.0).astype("f")


def features(model, q, u, px, repeat):
    """Vectorized replay. Uses only current and past samples along axis 1."""
    if q.shape != u.shape or q.shape[1:] != (STEPS, 9):
        raise ValueError("Expected 168 nine-joint readings and prior targets")
    if px.shape != (len(q), STEPS // 2, 4):
        raise ValueError("Unexpected camera cadence")
    image = np.full((len(q), STEPS, 4), np.nan, dtype="f")
    image[:, ::2] = accepted(px)
    ok = np.isfinite(image).all(axis=-1)
    stamp = np.where(ok, TIME * STEP - LAG, -10000)
    age = TIME * STEP - np.maximum.accumulate(stamp, axis=1)
    prev = np.concatenate([q[:, :1], q[:, :-1]], axis=1)
    x = feature(model, TIME, q, prev, u, image, age, repeat[:, None])
    return x, ok, age


def decode(model, i, raw):
    step = np.minimum(np.asarray(i)[..., None] + np.array(LEADS) // STEP - 1, STEPS - 1)
    y = raw[..., :OFFSET].reshape(*raw.shape[:-1], len(LEADS), 6)
    pose = model["baseline"][step, :6] + SCALE * y
    axis = pose[..., 3:6]
    axis /= np.maximum(np.linalg.norm(axis, axis=-1, keepdims=True), 1.0e-6)
    # Learned log error scales are calibrated in mm and degrees on held-out
    # development scenes. No data from the RGB test enter this conversion.
    widths = raw[..., OFFSET : OFFSET + 6].reshape(*raw.shape[:-1], len(LEADS), 2)
    width = np.exp(np.clip(widths, -2.5, 4.0)) * model["quantile"]
    rest = raw[..., OFFSET + 6 :]
    radius = model["baseline"][i, 6] + 0.11 * rest[..., 0]
    flags = sigmoid(rest[..., 1:5])
    properties = PROP_MEAN + PROP_SCALE * rest[..., 5:]
    return {
        "pose": pose,
        "width": width,
        "radius": radius,
        "flags": flags,
        "properties": properties,
    }


def replay(model, q, u, px, repeat):
    x, valid, age = features(model, q, u, px, repeat)
    h = np.zeros((len(x), model["wh"].shape[0]), dtype="f")
    raw = []
    for i in TIME:
        h, value = recurrence(model, h, x[:, i])
        raw.append(value)
    return dict(decode(model, TIME, np.stack(raw, axis=1)), valid=valid, age=age)


def retained(q, u):
    """Conservative brake evidence from 20-ms differences of noisy angles.

    Uses the last three available ticks, at 3300, 3320 and 3340 ms. This
    deliberately does not use qvel or the original simulator retention bit.
    """
    a = q[..., -3:, :]
    err = ((u[..., -3:, :] - a)[..., [1, 6]]) * [1, -1]
    load = np.median(err, axis=-2)
    speed = np.max(np.abs(np.diff(a, axis=-2)), axis=(-2, -1)) * (1000 / STEP)
    return (
        (load.min(axis=-1) > 0.014)
        & (load.sum(axis=-1) > 0.06)
        & (load.sum(axis=-1) < 0.255)
        & (speed < 0.28)
    )


def permission(model, y, q, u):
    """Report evidence after braking. The caller retains all upstream vetoes."""
    # Reuse the old orientation convention and motion summarizer. Its column
    # seven is unused by summarize. Phase is unwrapped from directed axes.
    near = y["pose"][..., 0, :]
    radius = y["radius"][..., None]
    a = np.concatenate([near, radius, np.zeros_like(radius), y["flags"]], axis=-1)
    stats = summarize(a, y["valid"])
    hold = retained(q, u)
    evidence = (
        hold
        & (np.abs(stats["predicted_turns"] - 5.0) < 0.06)
        & (stats["readable"] >= 8)
        & (y["age"][..., -1] <= 160)
        & (stats["min_radius"] > 0.08)
        & (stats["brake_contact"] > 0.95)
    )
    score = stats["motion_confidence"] * (0.5 + 0.5 * stats["low_confidence"])
    return dict(
        **stats,
        retained=hold,
        eligible=evidence,
        score=score,
        approved=evidence & (score >= model["accept"]),
    )


class Tracker:
    """One attempt. No simulator import or physical labels, including at reset."""

    def __init__(self, model, repeat=False):
        self.model = model
        self.repeat = repeat
        self.h = np.zeros(model["wh"].shape[0], dtype="f")
        self.last = -10000
        self.values, self.q, self.u = [], [], []

    def update(self, t, q, previous_request, *, exposure=None, px=None):
        i = len(self.values)
        if i >= STEPS or t != i * STEP:
            raise ValueError("Out-of-order clock")
        if np.shape(q) != (9,) or not np.isfinite(q).all():
            raise ValueError("Expected nine finite joint angles")
        if i == 0:
            previous_request = q
        if (
            np.shape(previous_request) != (9,)
            or not np.isfinite(previous_request).all()
        ):
            raise ValueError("Invalid last motor request")
        image = np.full(4, np.nan)
        if exposure is not None or px is not None:
            if t % CAMERA or exposure != t - LAG:
                raise ValueError("Incorrect exposure time")
            if px is not None:
                if np.shape(px) != (2, 2):
                    raise ValueError("Expected two indexed endpoints")
                image = accepted(np.ravel(px))
        ok = bool(np.isfinite(image).all())
        if ok:
            self.last = exposure
        prev = self.q[-1] if i else q
        age = t - self.last
        x = feature(self.model, i, q, prev, previous_request, image, age, self.repeat)
        self.h, raw = recurrence(self.model, self.h, x)
        item = dict(decode(self.model, i, raw), valid=ok, age=age)
        self.q.append(q.copy())
        self.u.append(previous_request.copy())
        self.values.append(item)
        # Horizon outputs outside the attempt do not have labels or a meaning.
        return {
            h: (item["pose"][j].copy(), item["width"][j].copy())
            for j, h in enumerate(LEADS)
            if t + h <= STEP * STEPS
        }

    def report(self):
        if len(self.values) != STEPS:
            raise ValueError("Incomplete round")
        y = {key: np.stack([r[key] for r in self.values]) for key in self.values[0]}
        info = permission(self.model, y, np.stack(self.q), np.stack(self.u))
        return {key: value.item() for key, value in info.items()}
