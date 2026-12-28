"""An uncut, real-time replay of the entire marker-driven 1,000-turn experiment."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import argparse
import json
from time import monotonic

import mujoco as mj
import numpy as np
from lab_movie import BG, LIGHT, MINT, MUTED, PANEL, RULE, encode, layout
from optics import paint
from PIL import Image
from spin import CACHE, DIR, PERIOD, SETTLE, make
from spin_camera import VIEW, feature

W, H = 1070, 900


def read():
    with np.load(DIR / "endurance.npz") as f:
        z = dict(f)
    info = json.loads((DIR / "endurance.json").read_text())
    assert info["passed"] and z["dt"] == 0.01
    return z, info


class Replay:
    def __init__(self):
        m = self.m = make()
        m.geom("barrel").rgba[:] = [0.30, 0.38, 0.55, 1.0]
        self.d = mj.MjData(m)
        m.vis.global_.offwidth = W
        m.vis.global_.offheight = H
        m.vis.quality.offsamples = 4
        m.vis.headlight.ambient[:] = 0.48, 0.53, 0.64
        m.vis.headlight.diffuse[:] = 0.73, 0.715, 0.71
        m.vis.headlight.specular[:] = 0.22, 0.22, 0.22
        self.rig = mj.Renderer(m, height=H, width=W)
        self.cam = mj.MjvCamera()
        self.cam.lookat[:] = 0.005, -0.013, 0.119
        self.cam.distance = 0.318
        self.cam.azimuth = 124.0
        self.cam.elevation = -24.0
        self.opt = mj.MjvOption()
        self.opt.geomgroup[3:] = 0
        self.opt.sitegroup[:] = 0
        self.back = Image.new("RGB", (W, H))
        dr, _ = layout(self.back)
        for j in range(H):
            dr.line((0, j, W, j), fill=(15 + j // 75, 28 + j // 62, 42 + j // 54))

    def close(self):
        self.rig.close()

    def image(self, q):
        self.d.qpos[:] = q
        mj.mj_fwdPosition(self.m, self.d)
        self.rig.update_scene(self.d, camera=self.cam, scene_option=self.opt)
        self.rig.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        paint(self.rig.scene, q, True, dense=True)
        im = Image.fromarray(self.rig.render())
        opaque = im.convert("L").point(lambda x: 255 if x > 0 else 0)
        return Image.composite(im, self.back, opaque)


def sensor(z, preview=False):
    from optics import Renderer

    lens = Renderer()
    times = z["exposure_ms"].ravel()
    obs = z["features"].reshape(-1, 2, 2)
    try:
        imgs = []
        for t, expected in zip(times, obs):
            rgb = lens.image(z["qpos"][t // 10], VIEW, dense=True)[0]
            found = feature(rgb)
            if found is None:
                assert np.isnan(expected).all()
            else:
                np.testing.assert_array_equal(expected, found)
            imgs.append(
                Image.fromarray(rgb).resize((440, 330), Image.Resampling.LANCZOS)
            )
            if preview and len(imgs) == 15:
                break
        return imgs
    finally:
        lens.close()


def frame(rig, z, info, imgs, ms):
    t = ms // 10
    n = info["goal"]
    im = Image.new("RGB", (1600, 900), BG)
    im.paste(rig.image(z["qpos"][t]), (0, 0))
    dr, put = layout(im)
    put(1115, 67, "单目连续转笔", 38, LIGHT, "bold")
    put(1554, 65, "原速", 22, MINT, "bold", "rm")
    put(1116, 122, "WAVE 01    /    MUJOCO    /    1×", 19, MUTED, "mono")
    dr.line((1115, 167, 1554, 167), fill=RULE, width=2)
    put(1116, 217, "累计绕转", 23, MUTED)
    put(1555, 217, f"{ms / 1000:06.2f} s", 24, MUTED, "mono", "rm")
    turns = z["winding"][t] - z["winding"][0]
    put(1115, 294, f"{turns:.2f}", 53, MINT, "mono")
    put(1555, 299, f"/ {n:,} 圈", 27, LIGHT, "regular", "rm")
    dr.rounded_rectangle((1116, 345, 1555, 351), 3, fill=RULE)
    if turns > 0:
        dr.rounded_rectangle(
            (1116, 345, 1116 + 439 * min(1.0, turns / n), 351), 3, fill=MINT
        )
    times = z["exposure_ms"].ravel()
    k = np.searchsorted(times, ms - 20, side="right") - 1
    put(1116, 422, "最近一次输入", 23, LIGHT, "bold")
    put(
        1555,
        422,
        f"{times[k] / 1000:.2f} s" if k >= 0 else "等待相机",
        21,
        MUTED,
        "regular",
        "rm",
    )
    if k >= 0:
        im.paste(imgs[k], (1115, 460))
        if ms - times[k] <= 55:
            dr.rectangle((1114, 459, 1555, 790), outline=MINT, width=3)
    else:
        dr.rectangle((1115, 460, 1554, 789), fill=PANEL)
    ticks = int(np.searchsorted(z["decisions_ms"][:-1], ms, side="right"))
    phase = "夹笔" if ms < SETTLE else "转动" if ms < SETTLE + n * PERIOD else "收笔"
    put(1116, 839, f"{phase}   /   已纠偏 {ticks} 次", 20, LIGHT)
    put(1555, 839, "25 Hz", 21, MUTED, "mono", "rm")
    return im


def main(opt):
    label = DIR / "endurance.mp4"
    tic = monotonic()
    z, info = read()
    imgs = sensor(z, opt.preview)
    print(len(imgs), "RGB observations reproduced exactly", flush=True)
    rig = Replay()
    try:
        if opt.preview:
            for t in [1120, 1280, 1400, 1520]:
                frame(rig, z, info, imgs, t).save(CACHE / f"replay{t}.png")
            return
        frame(rig, z, info, imgs, 1280).save(DIR / "endurance_preview.png")
        with encode(label, fps=25) as send:
            for ms in range(0, info["duration_ms"], 40):
                send(frame(rig, z, info, imgs, ms))
                if ms % 24000 == 0:
                    print(ms, round(monotonic() - tic, 1), flush=True)
    finally:
        rig.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", action="store_true")
    main(ap.parse_args())
