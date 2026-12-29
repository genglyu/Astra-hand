"""Read a T800 left-eye RGB exposure. The optional screen is optical only."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image
from thumb_attention_stats import read
from thumb_inspect_body import plant
from thumb_timing_data import write_csv


class Eye:
    def __init__(self):
        m = self.m = plant(True)
        self.d = mj.MjData(m)
        m.vis.global_.offwidth = 640
        m.vis.global_.offheight = 480
        m.cam_fovy[:] = 65
        m.vis.quality.offsamples = 2
        m.vis.map.znear = 0.02
        m.vis.headlight.ambient[:] = 0.54
        m.vis.headlight.diffuse[:] = 0.54
        m.geom("barrel").rgba[:] = [1, 0.26, 0.03, 1]
        self.opt = mj.MjvOption()
        self.opt.geomgroup[3:] = 0
        self.opt.sitegroup[:] = 0
        self.renderer = mj.Renderer(m, height=480, width=640)

    def frame(self, q, screen, seed):
        self.d.qpos[:] = q
        mj.mj_forward(self.m, self.d)
        self.renderer.update_scene(self.d, camera="o2s_left_rgb", scene_option=self.opt)
        scene = self.renderer.scene
        scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        if screen:
            mj.mjv_initGeom(
                scene.geoms[scene.ngeom],
                mj.mjtGeom.mjGEOM_BOX,
                np.array([0.125, 0.002, 0.10]),
                np.array([0.16, -0.18, 1.46]),
                np.eye(3).ravel(),
                np.array([0.19, 0.32, 0.42, 1], dtype="f"),
            )
            scene.ngeom += 1
        rgb = self.renderer.render()
        noise = np.random.default_rng(seed).integers(-4, 5, rgb.shape, dtype=np.int16)
        return np.clip(rgb + noise, 0, 255).astype(np.uint8)


def pixels(rgb):
    r, g, b = np.moveaxis(rgb.astype(np.int16), -1, 0)
    y, x = np.where((r - g > 70) & (g - b > 12))
    if len(x) == 0:
        return [0, 0, 0, 0]
    return [len(x), int(x.min()), int(x.max()), round(y.mean(), 3)]


def collect(folder):
    eye = Eye()
    rows = []
    try:
        for r, q in zip(
            read(folder / "body.csv"), np.load(folder / "body.npy"), strict=True
        ):
            if not int(r["held"]):
                continue
            t, seed, look, lift = map(int, (r["ms"], r["seed"], r["look"], r["lift"]))
            if t == 100 and (look or lift) or t == 600 and (lift or not look):
                continue
            for screen in (0, 1):
                rgb = eye.frame(q, screen, [8100, seed, t])
                n, x0, x1, y = pixels(rgb)
                rows.append(
                    {
                        "seed": seed,
                        "ms": t,
                        "look": look,
                        "lift": lift,
                        "screen": screen,
                        "n": n,
                        "x0": x0,
                        "x1": x1,
                        "y": y,
                    }
                )
                if seed == 5300032:
                    Image.fromarray(rgb).save(
                        folder / f"view_{screen}_{t}_{look}{lift}.png"
                    )
    finally:
        eye.renderer.close()
    write_csv(folder / "views.csv", rows)


if __name__ == "__main__":
    collect(Path(sys.argv[1]))
