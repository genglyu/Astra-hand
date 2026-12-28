"""Head-mounted simulated RGB from the optical link transforms supplied with T800 Pro."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco as mj
import numpy as np
from optics import paint
from PIL import Image
from spin_camera import feature
from t800_model import CACHE, build


class Eye:
    def __init__(self, width=1440, height=1080, fov=72.0):
        m = self.m = build("pen", True, dual=False)
        self.d = mj.MjData(m)
        self.height = height
        self.width = width
        self.focal = 0.5 * height / np.tan(np.deg2rad(0.5 * fov))
        m.vis.global_.offwidth = width
        m.vis.global_.offheight = height
        m.vis.quality.offsamples = 2
        m.vis.map.znear = 0.038
        m.cam_fovy[:] = fov
        m.vis.headlight.ambient[:] = 0.54
        m.vis.headlight.diffuse[:] = 0.54
        m.vis.headlight.specular[:] = 0.18
        m.geom("barrel").rgba[:] = [0.18, 0.18, 0.18, 1]
        self.opt = mj.MjvOption()
        self.opt.geomgroup[3:] = 0
        self.opt.sitegroup[:] = 0
        self.renderer = mj.Renderer(m, width=width, height=height)

    def close(self):
        self.renderer.close()

    def image(self, q, side="left", crop=True):
        d = self.d
        d.qpos[:] = q
        mj.mj_fwdPosition(self.m, d)
        self.renderer.update_scene(
            d, camera="o2s_" + side + "_rgb", scene_option=self.opt
        )
        self.renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        paint(self.renderer.scene, np.r_[np.zeros(22), q[58:]], True, dense=True)
        rgb = self.renderer.render()
        if not crop:
            return rgb
        h, w = rgb.shape[:2]
        return rgb[h // 2 - 180 : h // 2 + 180, w // 2 - 240 : w // 2 + 240].copy()


if __name__ == "__main__":
    eye = Eye(width=1920, height=1440)
    try:
        q = np.load(CACHE / "pen_trial.npz")["qpos"]
        for side in ["left", "right"]:
            rows = []
            for t in [0, 560, 600, 640, 1560, 2620, 3420, 5240]:
                im = eye.image(q[t], side, False)
                if t == 600:
                    Image.fromarray(im).resize((720, 540)).save(
                        CACHE / f"full_{side}.png"
                    )
                z = im[540:900, 720:1200]
                rows.append(z)
                print(t, side, feature(z) is not None, flush=True)
            image = np.vstack([np.hstack(rows[:4]), np.hstack(rows[4:])])
            Image.fromarray(image).resize((1100, 412)).save(
                CACHE / f"crop_{side}.jpg", quality=96
            )
    finally:
        eye.close()
