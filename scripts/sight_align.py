"""Tag-free, two-parameter registration at the start of a repeated skill."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import argparse
import json

import numpy as np
from hand import ROOT
from optics import RIG, Renderer, measure
from sight_data import CACHE, TICKS
from sight_eval import DEST, dataset, infer, stats
from weighted import OUTPUT

TEMPLATE = ROOT / "models" / "camera_alignment.npz"


def templates(path):
    """Precompute how a small camera mounting error changes expected observations."""
    with np.load(OUTPUT / "weighted.npz") as src:
        nominal = src["qpos"][TICKS]
    rig = Renderer()
    cells = (len(TICKS), len(RIG))
    marks = np.zeros((*cells, 5, 6, 7), np.float32)
    masks = np.zeros((*cells, 5, 15, 20), np.float32)
    try:
        for c, lens in enumerate(RIG):
            directions = np.vstack([np.zeros(3), lens.basis[:2], -lens.basis[:2]])
            for f, q in enumerate(nominal):
                for j, b in enumerate(directions):
                    rgb, z = rig.image(q, c, depth=c == 2, shift=0.001 * b)
                    marks[f, c, j], masks[f, c, j] = measure(rgb, z)
            print("Template", lens.name, flush=True)
    finally:
        rig.close()
    dm = 0.5 * (marks[:, :, 1:3] - marks[:, :, 3:5])
    # Avoid differentiating across occlusion boundaries. Correct centroids
    # with an approximate 2D image translation using the nominal range.
    valid = (marks[:, :, :, 0:2, 2] > 0).all(2)
    dm = dm[:, :, :, :2, :]
    dm = np.where(valid[:, :, None, :, None], dm, 0.0)
    dm[..., 2:] = 0.0
    for c, cam in enumerate(RIG):
        depth = ((nominal[:, 22:25] - cam.pos) @ cam.basis[2])[:, None, None, None]
        phys = -np.eye(2)[:, None, :] * 0.001 * cam.focal / np.maximum(depth, 0.05)
        bad = np.linalg.norm(dm[:, c, :, :, :2] - phys, axis=-1, keepdims=True) > 0.75
        dm[:, c, :, :, :2] = np.where(bad, phys, dm[:, c, :, :, :2])
    dh = 0.5 * (masks[:, :, 1:3] - masks[:, :, 3:5])
    # Use stable cells of the open hand as reference. Ignore cells varying
    # with initial pen placement, including color-dependent stripe pixels.
    files = sorted((CACHE / "fit").glob("[0-9]*.npz"))
    initial = []
    for file in files:
        with np.load(file) as d:
            initial.append(d["masks"][0])
    initial = np.asarray(initial, dtype=np.float32)
    anchor = initial.mean(0)
    gains = []
    for c in range(len(RIG)):
        derivative = dh[0, c].reshape(2, -1)
        derivative[:, initial[:, c].std(0).ravel() > 0.001] = 0.0
        gains.append(np.linalg.pinv(derivative, rcond=0.01))
    np.savez_compressed(
        path, anchor=anchor, gains=gains, dm=dm, dh=dh.astype(np.float16), ticks=TICKS
    )


class Alignment:
    def __init__(self, path=TEMPLATE):
        with np.load(path) as src:
            self.anchor = src["anchor"]
            self.gains = src["gains"]
            self.dm = src["dm"]
            self.dh = src["dh"].astype(np.float32)

    def estimate(self, mask, c):
        delta = (mask - self.anchor[c]).reshape(-1, 300) @ self.gains[c]
        return np.clip(delta, -1.5, 1.5)

    def correct(self, m, h, c, indices, delta):
        # All of the effects are fixed before deployment. Delta is estimated
        # at t=0 solely from segmented foreground pixels.
        adjust = np.einsum("na,taij->ntij", delta, self.dm[indices, c])
        out = m.copy()
        out[:, :, :2] -= adjust * (out[:, :, :2, 2:3] > 0)
        ref = h.astype(np.float32) - np.einsum(
            "na,taij->ntij", delta, self.dh[indices, c]
        )
        return out, np.clip(ref, 0.0, 1.0).astype(np.float16)


def analyze(split):
    align = Alignment()
    train = dataset("fit")
    report = {}
    for source in ("control", "shift"):
        folder = CACHE if source == "control" else CACHE / source
        m, h, y = dataset(split, folder=folder)
        shifts = np.zeros((len(m), 4, 3))
        if source == "shift":
            for i in range(len(m)):
                with np.load(folder / split / f"{i:04d}.npz") as d:
                    shifts[i] = d["shifts"]
        errors = {}
        for c, cam in enumerate(RIG):
            delta = align.estimate(h[:, 0, c], c)
            err = delta - 1000 * shifts[:, c] @ cam.basis[:2].T
            errors[cam.name] = stats(np.linalg.norm(err, axis=-1))
            m[:, :, c], h[:, :, c] = align.correct(
                m[:, :, c], h[:, :, c], c, np.arange(len(TICKS)), delta
            )
        report[source] = {"n": len(m), "residual_mount_mm": errors, "setups": {}}
        for mode in ("mono50", "outer50", "rig"):
            val, _ = infer(train, (m, h, y), mode)
            report[source]["setups"][mode] = val["now"]
            print(
                source,
                mode,
                "corrected mm",
                val["now"]["mm"],
                "axis",
                val["now"]["axis_deg"],
                flush=True,
            )
    DEST.mkdir(parents=True, exist_ok=True)
    (DEST / (split + "_alignment.json")).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--templates", action="store_true")
    p.add_argument("--split", choices=["val", "test"], default="val")
    args = p.parse_args()
    if args.templates:
        templates(TEMPLATE)
    analyze(args.split)
