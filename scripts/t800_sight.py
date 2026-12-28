"""Replay the 100-turn controller with the exact delayed head images it consumed."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import argparse

import mujoco as mj
import numpy as np
from lab_movie import AMBER, BG, LIGHT, MINT, MUTED, PANEL, RULE, encode, layout
from PIL import Image
from spin import components
from t800_fit import project
from t800_model import OUT
from t800_movie import legend
from t800_trial import relative
from t800_view import camera, decorate, scene


class Observer:
    def __init__(self):
        m, self.q, self.dt, self.task = scene("stereo")
        self.m = m
        self.d = mj.MjData(m)
        m.vis.global_.offwidth = 992
        m.vis.global_.offheight = 720
        m.vis.quality.offsamples = 2
        m.vis.headlight.ambient[:] = 0.42
        m.vis.headlight.diffuse[:] = 0.67
        m.vis.headlight.specular[:] = 0.15
        m.vis.rgba.haze[:] = [0.04, 0.08, 0.12, 1.0]
        self.opt = mj.MjvOption()
        self.opt.geomgroup[2:] = 0
        self.opt.sitegroup[:] = 0
        self.r = mj.Renderer(m, width=992, height=720)
        self.cam = mj.MjvCamera()
        with np.load(OUT / "loop_stereo100.npz") as z:
            self.z = {
                k: z[k]
                for k in [
                    "rgb",
                    "exposure_ms",
                    "tick_ms",
                    "action",
                    "palm",
                    "accepted",
                    "geometry",
                    "rot",
                    "org",
                    "principal",
                    "focal",
                    "support",
                ]
            }
        self.time = self.z["exposure_ms"].ravel()
        phi = np.unwrap(components(relative(self.q, self.z["palm"]))[2]) / (2.0 * np.pi)
        self.turns = phi - phi[0]

    def close(self):
        self.r.close()

    def body(self, t, wide):
        self.d.qpos[:] = self.q[t]
        mj.mj_fwdPosition(self.m, self.d)
        camera(self.cam, self.m, self.task, "body", self.q)
        if wide:
            self.cam.distance = 1.49
            self.cam.lookat[:] = [0.09, -0.12, 1.45]
            self.cam.azimuth = 183
        else:
            self.cam.lookat[:] = self.z["palm"][t, :3] + [0.0, 0.012, 0.117]
            self.cam.distance = 0.344
            self.cam.azimuth = 279.0
            self.cam.elevation = -18.0
        self.r.update_scene(self.d, camera=self.cam, scene_option=self.opt)
        self.r.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        decorate(self.r.scene, self.m, self.task, self.q[t])
        return Image.fromarray(self.r.render())

    def frame(self, t, wide=None):
        z = self.z
        if wide is None:
            wide = t < 3500 or 21500 <= t < 26200 or 45000 <= t
        im = Image.new("RGB", (1600, 900), BG)
        dr, put = layout(im)
        dr.rounded_rectangle((40, 20, 46, 67), 3, fill=MINT)
        put(67, 44, "头部双目转笔", 34, LIGHT, "bold")
        put(378, 45, "T800 Pro   ×   Wave 01     /     偏重笔", 22, MUTED)
        put(1032, 45, f"{t / 1000:5.2f} s", 24, LIGHT, "mono", "rm")
        put(1080, 46, "相机输入", 23, LIGHT, "bold")
        im.paste(self.body(t, wide), (40, 90))
        legend(dr, put, 60, 108, "整机视角" if wide else "手部近景")
        last = np.searchsorted(self.time, t - 20, side="right") - 1
        dec = np.searchsorted(z["tick_ms"], t, side="right") - 1
        good = False
        if last >= 0:
            i, j = divmod(int(last), 3)
            good = z["accepted"][i, j]
            uv = None
            if good:
                g = z["geometry"][i, j]
                args = [z[k][i, j] for k in ("rot", "org", "principal", "focal")]
                uv = project(g[:3], g[3:], *args)[0]
            put(
                1560,
                45,
                f"曝光  {self.time[last]} ms",
                21,
                MINT if good else AMBER,
                "regular",
                "rm",
            )
            for side, top in enumerate([90, 454]):
                im.paste(Image.fromarray(z["rgb"][i, j, side]), (1080, top))
                legend(dr, put, 1090, top + 10, ("左眼", "右眼")[side])
                if uv is not None:
                    for pt, ok in zip(uv[side], z["support"][i, j, side]):
                        if ok:
                            x, y = pt + [1080, top]
                            dr.ellipse(
                                (x - 6, y - 6, x + 6, y + 6), outline=BG, width=4
                            )
                            dr.ellipse(
                                (x - 5, y - 5, x + 5, y + 5), outline=LIGHT, width=2
                            )
                label = (
                    f"采用 {z['support'][i, j, side].sum()} 环" if good else "本帧弃用"
                )
                legend(dr, put, 1420, top + 10, label, MINT if good else AMBER)
        else:
            dr.rounded_rectangle((1080, 90, 1560, 810), 12, fill=PANEL)
            put(1320, 444, "等待第一组观测", 24, MUTED, "bold", "mm")
        active = dec >= 0
        phase = (
            "预握与起转"
            if not active
            else (
                "收笔"
                if dec == len(z["tick_ms"]) - 1
                else {13: "按节拍运行", 14: "视觉纠偏", 15: "沿用上一周期"}[
                    int(z["action"][dec])
                ]
            )
        )
        put(40, 854, "相对手掌", 20, MUTED)
        put(161, 852, f"{max(0.0, self.turns[t]):6.2f} / 100", 26, MINT, "mono")
        put(389, 852, "圈", 20, MUTED)
        put(
            536,
            852,
            phase,
            22,
            AMBER if phase.startswith(("沿用", "按节")) else LIGHT,
            "bold",
        )
        put(1032, 852, "每圈采样 3 次   /   间隔 40 ms", 19, MUTED, "regular", "rm")
        put(1559, 852, "白圈标出用于拟合的色环", 20, MUTED, "regular", "rm")
        dr.line((40, 885, 1560, 885), fill=RULE, width=3)
        dr.line(
            (40, 885, 40 + round(t * 1520 / (len(self.q) - 1)), 885), fill=MINT, width=3
        )
        return im


def main(preview=False):
    eye = Observer()
    try:
        eye.frame(1520, True).save(OUT / "head_body.png")
        eye.frame(7800, False).save(OUT / "head_frame.png")
        if preview:
            return
        with encode(OUT / "head.mp4", fps=25) as send:
            for t in range(0, len(eye.q), 40):
                send(eye.frame(t))
                if not t % 4000:
                    print("replay", t, "ms", flush=True)
    finally:
        eye.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--preview", action="store_true")
    main(p.parse_args().preview)
