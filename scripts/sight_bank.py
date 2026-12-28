"""Render past exposures for independent intervention labels at the four control times."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import argparse
import hashlib
from time import monotonic

import numpy as np
from edge import GATES
from hand import ROOT
from marker_camera import CAM_LAGS
from optics import RIG, Renderer, measure
from scipy.spatial.transform import Rotation

SOURCE = ROOT / ".cache" / "weight_learn"
BANK = ROOT / ".cache" / "sight" / "bank"
# Every image is at least 20 ms old. B can be staggered relative to A.
EXPOSURES = (
    (80, 60, 40, 20),
    (80, 70, 60, 50, 40, 30, 20),
    (80, 70, 60, 50, 40, 30, 20),
    (80, 60, 40, 20),
)


def acquire(rig, g, dest):
    f = SOURCE / f"data{g}.npz"
    with np.load(f) as src:
        poses = src["q"][:, :, 6:].copy()
        loss = src["loss"]
        bank = src["bank"]
    n, t, dim = poses.shape
    assert t == len(CAM_LAGS) and dim == 29
    rng = np.random.default_rng(7243 + g)
    # Move the decal around the cylinder. It cannot encode action, mass or friction.
    rot = Rotation.from_quat(poses[:, :, 25:].reshape(-1, 4), scalar_first=True)
    dr = Rotation.from_euler("z", rng.uniform(-np.pi, np.pi, n).repeat(t)[:, None])
    poses[:, :, 25:] = (rot * dr).as_quat(scalar_first=True).reshape(n, t, 4)
    marks = np.zeros((n, t, len(RIG), 6, 7), np.float32)
    masks = np.zeros((n, t, len(RIG), 15, 20), np.float16)
    start = monotonic()
    for i, p in enumerate(poses):
        for c, lags in enumerate(EXPOSURES):
            for lag in lags:
                j = (80 - lag) // 10
                image, depth = rig.image(p[j], c, depth=c == 2)
                marks[i, j, c], masks[i, j, c] = measure(image, depth)
        if (i + 1) % 256 == 0:
            print(g, i + 1, "of", n, round(monotonic() - start, 1), "s", flush=True)
    tmp = dest.with_suffix(".part.npz")
    np.savez_compressed(
        tmp,
        marks=marks,
        masks=masks,
        bank=bank,
        loss=loss,
        lags=CAM_LAGS,
        source_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
    )
    tmp.replace(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    BANK.mkdir(exist_ok=True, parents=True)
    rig = Renderer()
    try:
        for g in range(len(GATES)):
            dest = BANK / f"gate{g}.npz"
            if not args.reuse or not dest.exists():
                acquire(rig, g, dest)
    finally:
        rig.close()
