"""A synthetic, causal two-marker detector for Charge. Pixels are not a trained RGB detector."""

import mujoco as mj
import numpy as np
from cameras import BASIS, CAM, CANDIDATES, FOCAL, HEIGHT, MIN_GAP, PAD, WIDTH
from hand import axis

VIEW = int(np.flatnonzero((CANDIDATES == [60, 45]).all(axis=1))[0])
CAM_LAGS = np.arange(80, 9, -10)
SIGMA_PX = 1.0
MISS_PROB = 0.03
GROUPS = np.array([0, 1, 0, 0, 0, 0], dtype=np.uint8)


def noisy(measurements, rng, sigma=SIGMA_PX, miss=MISS_PROB):
    obs = measurements.copy()
    obs[..., :2] += rng.normal(scale=sigma, size=obs[..., :2].shape)
    obs[..., 2] *= rng.random(obs[..., 2].shape) >= miss
    obs[..., :2] *= obs[..., 2:3]
    return obs


def sample_mask(gate, period_ms):
    if period_ms not in (10, 20, 40):
        raise ValueError("Supported frame intervals are 10, 20 and 40 ms")
    return (gate - CAM_LAGS) % period_ms == 0


class Camera:
    """Only this simulated sensor sees poses. Its output is [u,v,visible] per end."""

    def __init__(self, m, seed=0, period_ms=10, sigma=SIGMA_PX, miss=MISS_PROB):
        self.model = m
        self.d = mj.MjData(m)
        self.pen = m.body("pen").id
        self.rng = np.random.default_rng(seed + 103179)
        self.period_ms = period_ms
        self.sigma = sigma
        self.miss = miss
        self.readings = []
        self.times = []

    def detect(self, poses):
        seq = poses.reshape(-1, 29)
        pts = (
            seq[:, None, 22:25]
            + np.array([-0.063, 0.063])[None, :, None] * axis(seq[:, 25:])[:, None, :]
        )
        rays = CAM[VIEW] - pts
        coords = -rays @ BASIS[VIEW].T
        uv = coords[:, :, :2] * FOCAL / np.maximum(coords[:, :, 2, None], 1e-6) + [
            WIDTH / 2,
            HEIGHT / 2,
        ]
        visible = ((uv >= PAD) & (uv < [WIDTH - PAD, HEIGHT - PAD])).all(-1) & (
            coords[:, :, 2] > 0.02
        )
        visible &= (np.linalg.norm(uv[:, 0] - uv[:, 1], axis=1) >= MIN_GAP)[:, None]
        hit = np.empty(1, dtype=np.int32)
        for i in np.flatnonzero(visible.any(1)):
            self.d.qpos[:] = seq[i]
            mj.mj_fwdPosition(self.model, self.d)
            for j in range(2):
                if visible[i, j]:
                    length = np.linalg.norm(rays[i, j])
                    dist = mj.mj_ray(
                        self.model,
                        self.d,
                        pts[i, j],
                        rays[i, j] / length,
                        GROUPS,
                        True,
                        self.pen,
                        hit,
                    )
                    visible[i, j] = dist < 0 or dist > length
        result = np.concatenate([uv * visible[:, :, None], visible[:, :, None]], axis=2)
        return result.reshape((*poses.shape[:-1], 2, 3))

    def capture(self, gate, history):
        # Gate and exposure timestamps share a clock. All samples are at least 10 ms old.
        times = gate - CAM_LAGS[sample_mask(gate, self.period_ms)]
        if times.min() < 0 or times.max() >= gate:
            raise ValueError("Invalid camera timing")
        exposure = noisy(self.detect(history[times]), self.rng, self.sigma, self.miss)
        self.readings.append(exposure)
        self.times.append(times)
        return exposure
