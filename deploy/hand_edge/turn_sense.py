"""A causal 20 ms pen observer. NumPy, an RGB packet, nine joint positions
and the hand's own previous command. No physics object is needed on device.
"""

import numpy as np

STEP = 20
STEPS = 168
CAMERA = 40
LAG = 20
FORWARD = np.array([np.sin(0.42), 0.0, np.cos(0.42)])
DIGITS = slice(13, 22)
REVISE = 720 // STEP
SCALES = np.array([10.0, 6.0, 15.0, 0.16, 0.12, 0.16, 0.11, 0.045])
PROP_SCALE = np.array([4.0, 14.0, 0.24, 6.0])
CENTER = np.array([14.0, 0.0, 0.70, 38.0])


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(np.clip(-x, -32.0, 32.0)))


def feature(model, i, q, prev, u, px, d, repeat):
    """Single frame or vectorized leading axes. Pixel age is at least 20 ms."""
    angles = np.concatenate([q, q - prev, u - q], axis=-1)
    local = (angles - model["base_q"][i]) / model["scale_q"]
    observed = np.isfinite(px).all(axis=-1, keepdims=True)
    displacement = np.where(
        observed, (px - model["base_px"][i]) / model["scale_px"], 0.0
    )
    template = model["timing"][i]
    phase = np.broadcast_to(template, (*q.shape[:-1], template.shape[-1]))
    same = np.broadcast_to(repeat, q.shape[:-1])[..., None]
    x = np.concatenate(
        [local, displacement, observed, phase, (d - CENTER) / PROP_SCALE, same], axis=-1
    )
    return np.clip(x, -4.0, 4.0).astype(np.float32)


def recurrence(model, h, x):
    left = x @ model["wi"] + model["bi"]
    right = h @ model["wh"] + model["bh"]
    n = h.shape[-1]
    gates = sigmoid(left[..., : 2 * n] + right[..., : 2 * n])
    r, z = gates[..., :n], gates[..., n:]
    b = np.tanh(left[..., 2 * n :] + r * right[..., 2 * n :])
    h = b + z * (h - b)
    return h, h @ model["wo"] + model["bo"]


def decode(model, i, raw):
    # The template is the training median, not the future of this episode.
    value = model["baseline"][i] + SCALES * raw[..., :8]
    axis = value[..., 3:6]
    axis = axis / np.maximum(np.linalg.norm(axis, axis=-1, keepdims=True), 1.0e-6)
    return np.concatenate(
        [value[..., :3], axis, value[..., 6:], sigmoid(raw[..., 8:])], axis=-1
    )


def summarize(y, frames):
    """S2 observation of the previous motion, independent of offline scoring."""
    a = y[..., 3:6]
    cyc = np.unwrap(np.arctan2(-a[..., 1], a @ FORWARD), axis=-1) / (2.0 * np.pi)
    cyc = cyc - cyc[..., :1]
    return {
        "predicted_turns": cyc[..., -1],
        "min_radius": y[..., 6].min(axis=-1),
        "min_clear": y[..., 9].min(axis=-1),
        "brake_drift_deg": np.ptp(cyc[..., -25:], axis=-1) * 360.0,
        "readable": np.sum(frames, axis=-1),
        "motion_confidence": y[..., -1, 10],
        "low_confidence": y[..., 10].min(axis=-1),
        "brake_contact": y[..., -25:, 8].mean(axis=-1),
        "worst_contact": y[..., 8].min(axis=-1),
        "worst_pressure": y[..., 11].max(axis=-1),
    }


def decision(model, values):
    """Conservative stop permission. S0 must independently confirm retention."""
    return (
        (np.abs(values["predicted_turns"] - 5.0) < 0.06)
        & (values["readable"] >= model["require_frames"])
        & (values["min_radius"] > 0.08)
        & (values["low_confidence"] >= model["floor"])
        & (values["motion_confidence"] >= model["accept"])
        & (values["brake_contact"] > 0.95)
    )


class Horizon:
    def __init__(self, model, again):
        self.net = model
        self.again = again
        self.h = np.zeros(model["wh"].shape[0], dtype=np.float32)
        self.live = []
        self.good = []
        self.last = None

    def predict(self, t, q, request, px, estimate):
        if t != STEP * len(self.live) or t >= STEPS * STEP:
            raise ValueError("Clock error in pen observer")
        i = t // STEP
        if px is None:
            v = np.full(4, np.nan)
        else:
            if t % CAMERA or np.shape(px) != (2, 2):
                raise ValueError("Unexpected camera packet")
            v = np.ravel(px)
        a = q[DIGITS]
        b = a if self.last is None else self.last
        u = a if i == 0 else request[DIGITS]
        self.last = a.copy()
        x = feature(self.net, i, a, b, u, v, estimate, self.again)
        self.h, raw = recurrence(self.net, self.h, x)
        y = decode(self.net, i, raw)
        self.live.append(y)
        self.good.append(bool(np.isfinite(v).all()))
        return y

    def report(self):
        if len(self.live) != STEPS:
            raise ValueError("Incomplete turn")
        info = summarize(np.stack(self.live), np.asarray(self.good))
        return {
            **{k: float(v) for k, v in info.items()},
            "approved": bool(decision(self.net, info)),
        }
