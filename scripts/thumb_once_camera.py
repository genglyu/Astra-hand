"""The simulator draws one noisy exposure. Only RGB reaches the image processor."""

import numpy as np
from thumb_movie import TOP, Camera


def exposure(cam, q, seed):
    clean = np.asarray(cam.frame(q, *TOP), dtype=np.int16)
    rng = np.random.default_rng([9321, seed])
    noise = rng.integers(-4, 5, size=clean.shape, dtype=np.int16)
    return np.clip(clean + noise, 0, 255).astype(np.uint8)


def observe(states, seeds):
    from thumb_once import features

    cam = Camera()
    try:
        return [
            features(exposure(cam, q, seed))
            for q, seed in zip(states, seeds, strict=True)
        ]
    finally:
        cam.renderer.close()
