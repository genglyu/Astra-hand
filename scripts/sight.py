"""Causal camera observer. Runtime input is an exposure history, plus a skill clock."""

from dataclasses import dataclass

import numpy as np

# A sample is (camera, interval, latency, exposure phase), units of milliseconds.
A = (0, 20, 20, 0)
B = (1, 20, 20, 10)
D = (2, 40, 40, 0)
TICKS = np.arange(240, 1581, 10)
BLANKS = ((630, 710), (1010, 1090))
JOINT = (A, B, D)


@dataclass(frozen=True)
class Setup:
    schedule: tuple
    depth: bool = False
    stripes: bool = True
    mask: bool = True
    n: int = 4
    blackout: tuple = ()


SETUPS = {
    "bands50": Setup(((2, 20, 20, 0),), stripes=False, mask=False),
    "no_stripe50": Setup(((2, 20, 20, 0),), stripes=False),
    "mono25": Setup(((2, 40, 20, 0),)),
    "mono50": Setup(((2, 20, 20, 0),)),
    "mono100": Setup(((2, 10, 20, 0),)),
    "fast100": Setup(((2, 10, 10, 0),)),
    "late50": Setup(((2, 20, 40, 0),)),
    "rgbd50": Setup(((2, 20, 20, 0),), depth=True),
    "outer25": Setup(((2, 40, 20, 0), (3, 40, 20, 0))),
    "outer50": Setup(((2, 20, 20, 0), (3, 20, 20, 0))),
    "outer100": Setup(((2, 10, 20, 0), (3, 10, 20, 0))),
    "wrist_sync": Setup((A, (1, 20, 20, 0))),
    "wrist": Setup((A, B)),
    "rgb": Setup(JOINT),
    "rig": Setup(JOINT, True),
    "blackout": Setup(JOINT, True, blackout=BLANKS),
    "outer_blackout": Setup(((2, 20, 20, 0), (3, 20, 20, 0)), blackout=BLANKS),
}


def exposures(config, time):
    result = {}
    for c, period, lag, offset in config.schedule:
        end = time - lag
        t = end - (end - offset) % period
        history = []
        while len(history) < config.n and t >= 0:
            if not any(l <= t < r for l, r in config.blackout):
                history.append(t)
            t -= period
        if not history or history[0] >= time:
            raise ValueError("No causal exposure")
        result[c] = np.array(history)
    return result


def sensor_noise(marks, rng, px=0.60, depth_mm=1.5, miss=0.02):
    """Independent detection errors, not a model of optical blur or clock drift."""
    obs = marks.astype(np.float32, copy=True)
    obs[..., :2] += rng.normal(scale=px, size=obs[..., :2].shape)
    obs[..., 3] += rng.normal(scale=depth_mm * 0.001, size=obs[..., 3].shape) * (
        marks[..., 3] > 0
    )
    missing = (obs[..., 2] == 0) | (rng.random(obs[..., 2].shape) < miss)
    obs[missing] = 0.0
    return obs


def unit(v):
    return v / np.maximum(1e-9, np.linalg.norm(v, axis=-1, keepdims=True))


def extract_end(m, depth):
    # Two oriented bands, each represented by centroid, footprint, visibility and optional depth.
    # m is batch x exposures x 6 colors x 7 moments.
    b = m[:, :, :2]
    ok = b[..., 2] > 0
    xx = np.sqrt(b[..., 4])
    yy = np.sqrt(b[..., 6])
    xy = b[..., 5] / np.maximum(1, xx * yy)
    scale = [4.0, 4.0, 1.8, 1.8, 0.5, 0.5]
    parts = [b[..., 0], b[..., 1], xx, yy, xy, np.log1p(b[..., 2])]
    if depth:
        parts.append(b[..., 3])
        scale.append(0.003)
    q = np.stack(parts, -1) / np.array(scale, np.float32)
    return np.concatenate(
        [np.where(ok[..., None], q, np.nan), ok[..., None].astype(np.float32)], axis=-1
    ).reshape(len(b), -1)


def extract_azimuth(m):
    counts = m[:, :, 2:, 2].astype(np.float32)
    total = counts.sum(2, keepdims=True)
    sig = unit(counts[:, :, :2] - counts[:, :, 2:])
    c, s = sig[..., 0], sig[..., 1]
    base = np.stack(
        [c, s, 2 * c * s, c * c - s * s, c**3 - 3 * c * s * s, 3 * s * c * c - s**3], -1
    )
    # Same-camera signed phase differences contain rotation-rate information.
    delta = np.stack(
        [
            s[:, 1:] * c[:, :1] - c[:, 1:] * s[:, :1],
            c[:, 1:] * c[:, :1] + s[:, 1:] * s[:, :1],
        ],
        -1,
    )
    return np.hstack(
        [
            v.reshape(len(m), -1)
            for v in (base, counts / np.maximum(1, total), 2 * delta)
        ]
    )


def extract(config, when, frames):
    """Only requests (camera, times) listed in 'when'. The input has no physics fields."""
    body = []
    paint = []
    for c, times in when.items():
        m, mask = frames(c, times)
        body.append(extract_end(m, config.depth and c == 2))
        if config.mask:
            body.append(mask.astype(np.float32).reshape(len(mask), -1) * 14.0)
        if config.stripes:
            paint.append(extract_azimuth(m))
    return np.concatenate(body, axis=1), np.concatenate(
        paint, axis=1
    ) if paint else None


@dataclass
class Linear:
    keep: np.ndarray
    avg: np.ndarray
    base: np.ndarray
    weights: np.ndarray

    def __call__(self, u):
        res = np.nan_to_num(u[:, self.keep] - self.avg, nan=0.0)
        return np.clip(res, -4, 4) @ self.weights + self.base

    @classmethod
    def fit(cls, x, y, alpha=25.0, threshold=0.006):
        valid = np.isfinite(x)
        anchor = np.nan_to_num(x).sum(axis=0) / np.maximum(valid.sum(axis=0), 1)
        a = np.clip(np.nan_to_num(x - anchor, nan=0.0), -4, 4)
        keep = np.flatnonzero(a.std(axis=0) > threshold)
        a = a[:, keep]
        mean = y.mean(axis=0)
        primal = a.shape[1] < a.shape[0]
        gram = a.T @ a if primal else a @ a.T
        gram.flat[:: len(gram) + 1] += alpha
        if primal:
            # Use sample space for few demonstrations and feature space for larger banks.
            weights = np.linalg.solve(gram, a.T @ (y - mean))
        else:
            weights = a.T @ np.linalg.solve(gram, y - mean)
        return cls(
            keep.astype(np.int32),
            anchor[keep].astype(np.float32),
            mean.astype(np.float32),
            weights.astype(np.float32),
        )

    def export(self, blob, key):
        for name, value in vars(self).items():
            blob[key + name] = value

    @classmethod
    def load(cls, blob, key):
        return cls(**{k: blob[key + k] for k in cls.__annotations__})


def normalize_state(y):
    # Columns: barrel midpoint (m), signed axis, finger contact scores, mean axial rate,
    # unit vector along the red longitudinal stripe, and translational velocity (m/s).
    y = y.copy()
    n = y[..., 3:6] = unit(y[..., 3:6])
    y[..., 6:8] = np.clip(y[..., 6:8], 0, 1)
    u = y[..., 9:12]
    y[..., 9:12] = unit(u - n * (u * n).sum(axis=-1, keepdims=True))
    return y


@dataclass
class FrameModel:
    geometry: Linear
    roll: Linear | None

    def __call__(self, x, z):
        y = self.geometry(x)
        if self.roll is not None:
            y[:, 8:12] += self.roll(z)
        return normalize_state(y)

    @classmethod
    def fit(cls, features, targets, alpha=25.0):
        x, z = features
        geom = Linear.fit(x, targets, alpha)
        roll = None
        if z is not None:
            # The axial paint rotation is randomized. Learn it independently from
            # geometry. For spin rate, predict the residual over the task prior.
            residual = targets[:, 8:12] - geom(x)[:, 8:12]
            residual[:, 1:] = targets[:, 9:12]
            geom.weights[:, 9:12] = 0.0
            geom.base[9:12] = 0.0
            roll = Linear.fit(z, residual, 12.0)
        else:
            # An unmarked circular cylinder has no observable roll.
            geom.weights[:, 9:12] = 0.0
            geom.base[9:12] = [1, 0, 0]
        return cls(geom, roll)

    def export(self, blob, time):
        self.geometry.export(blob, f"g{time}_")
        if self.roll is not None:
            self.roll.export(blob, f"r{time}_")


class Observer:
    """Replay a trained profile on synchronized real or simulated marker measurements."""

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as src:
            self.setup = SETUPS[str(src["setup"])]
            self.models = {
                t: FrameModel(
                    Linear.load(src, f"g{t}_"),
                    Linear.load(src, f"r{t}_") if self.setup.stripes else None,
                )
                for t in src["times"]
            }

    def predict(self, time, measurements):
        """measurements[(view,timestamp_ms)] = (moments, mask), both from RGB(D) only."""
        schedule = exposures(self.setup, time)

        def reader(c, times):
            batch = [measurements[c, int(t)] for t in times]
            return tuple(np.stack(channel)[None] for channel in zip(*batch))

        return self.models[time](*extract(self.setup, schedule, reader))[0]
