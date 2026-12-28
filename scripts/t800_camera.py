"""Synchronized head crops. Aim the regions of interest with joint kinematics alone."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np
from spin_camera import read
from t800_head import Eye
from t800_model import CACHE, OUT, PALM

CENTER = np.array([0.0, -0.021, 0.145])


def crop_frame(d, side, focal, width=1600, height=1200):
    camera = d.body("LINK_O2S_" + side.upper() + "_RGB")
    R = d.body(PALM).xmat.reshape(3, 3)
    axes = R.T @ camera.xmat.reshape(3, 3)
    org = R.T @ (camera.xpos - d.body(PALM).xpos)
    v = (CENTER - org) @ axes
    center = np.round(focal * v[:2] / v[2]).astype(int)
    cx, cy = center + [width // 2, height // 2]
    cx = np.clip(cx, 240, width - 240)
    cy = np.clip(cy, 180, height - 180)
    principal = np.array([width // 2 - cx + 240, height // 2 - cy + 180])
    return axes, org, principal, cx, cy


class Head(Eye):
    def __init__(self):
        super().__init__(1600, 1200, 72.0)
        # Camera observations include the body and hand. No depth or
        # segmentation buffers leave the renderer.
        self.opt.geomgroup[2] = 0

    def frame(self, q, side):
        image = self.image(q, side, False)
        axes, org, principal, cx, cy = crop_frame(
            self.d, side, self.focal, self.width, self.height
        )
        crop = image[cy - 180 : cy + 180, cx - 240 : cx + 240].copy()
        return crop, axes, org, principal

    def pair(self, q, stereo=True):
        sides = ("left", "right") if stereo else ("left",)
        values = [self.frame(q, side) for side in sides]
        images, rot, org, pc = map(np.stack, zip(*values))
        return {"images": images, "rot": rot, "org": org, "principal": pc}


def capture(q, times):
    head = Head()
    try:
        frames = []
        for k, t in enumerate(times):
            frames.append(head.pair(q[t]))
            if k % 30 == 0:
                print("paired crops", k + 1, flush=True)
        result = {k: np.stack([frame[k] for frame in frames]) for k in frames[0]}
        result["features"] = np.array(
            [[read(im) for im in pair] for pair in result["images"]]
        )
        return dict(**result, times=times, f=head.focal)
    finally:
        head.close()


if __name__ == "__main__":
    with np.load(OUT / "pen.npz") as f:
        q = f["qpos"]
    CACHE.mkdir(parents=True, exist_ok=True)
    data = capture(q, np.arange(0, len(q), 40))
    np.savez_compressed(CACHE / "stereo.npz", **data)
