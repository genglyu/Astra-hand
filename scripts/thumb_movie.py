"""Render paired MuJoCo trajectories from thumb_trials, without changing physics."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import argparse
import subprocess
from functools import lru_cache
from pathlib import Path

import hand
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from thumb_trials import trial

W, H = 620, 488


class Camera:
    def __init__(self):
        m = self.m = hand.model()
        m.vis.global_.offwidth = W
        m.vis.global_.offheight = H
        m.vis.headlight.ambient[:] = 0.44
        m.vis.headlight.diffuse[:] = 0.62
        m.vis.headlight.specular[:] = 0.16
        m.geom("barrel").rgba[:] = [1, 0.33, 0.07, 1]
        for i in range(m.ngeom):
            if "thumb" in m.body(m.geom_bodyid[i]).name and m.geom_group[i] == 1:
                m.geom_matid[i] = -1
                m.geom_rgba[i] = [0.08, 0.69, 0.63, 1]
        self.d = mj.MjData(m)
        self.opt = mj.MjvOption()
        self.opt.geomgroup[3] = 0
        self.cam = mj.MjvCamera()
        self.cam.lookat[:] = (0.07, 0.016, 0.128)
        self.renderer = mj.Renderer(m, H, W)

    def frame(self, q, az, el, dist):
        self.d.qpos[:] = q
        mj.mj_forward(self.m, self.d)
        c = self.cam
        c.azimuth, c.elevation, c.distance = az, el, dist
        self.renderer.update_scene(self.d, camera=c, scene_option=self.opt)
        scene = self.renderer.scene
        for z, color in [(0.059, [1, 1, 0.95, 1]), (-0.059, [0.15, 0.21, 0.32, 1])]:
            mj.mjv_initGeom(
                scene.geoms[scene.ngeom],
                mj.mjtGeom.mjGEOM_CYLINDER,
                np.array([0.0061, 0.005, 0]),
                q[22:25] + hand.axis(q[25:]) * z,
                self.d.body("pen").xmat,
                np.array(color, dtype="f"),
            )
            scene.ngeom += 1
        return Image.fromarray(self.renderer.render())


FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc"
WHITE = "#F4F7FB"
TEAL = "#63E1CD"
ORANGE = "#FF9F65"
GREY = "#B0BAC6"
TOP = (90, -89.99, 0.218)
SIDE = (160, -18, 0.235)


@lru_cache
def font(size):
    return ImageFont.truetype(FONT, size, index=2)


def draw_frame(cam, normal, cut, t, mode):
    compare = mode == 2
    canvas = Image.new("RGB", (1280, 720), "#101821")
    d = ImageDraw.Draw(canvas)

    def label(x, y, text, size, color=WHITE, anchor="lm"):
        d.text((x, y), text, font=font(size), fill=color, anchor=anchor)

    title = [
        "拇指尖转笔   /   实时",
        "拨动、惯性旋转、接回   /   0.1×",
        "惯性对照   /   同一组关节指令   /   0.1×",
    ][mode]
    label(20, 39, title, 30)
    label(1260, 39, f"Wave 01    ·    MuJoCo      {t:04d} ms", 23, GREY, "rm")
    for x, tr, angle, subtitle, col in [
        (15, normal, TOP, "正常拨动" if compare else "俯视", TEAL),
        (
            645,
            cut if compare else normal,
            TOP if compare else SIDE,
            "260 ms 清除横向角速度" if compare else "侧视",
            ORANGE if compare else TEAL,
        ),
    ]:
        canvas.paste(cam.frame(tr["q"][t], *angle), (x, 79))
        label(x + 16, 110, subtitle, 22, col)
        label(x + W - 16, 110, f"{tr['rotation'][t]:.1f}°", 26, WHITE, "rm")
        d.rounded_rectangle((x, 578, x + W, 585), 3, fill="#303C47")
        fraction = np.clip(tr["rotation"][t] / 360, 0, 1)
        if fraction > 0.01:
            d.rounded_rectangle((x, 578, x + W * fraction, 585), 3, fill=col)
        if compare:
            label(
                x + 12,
                617,
                f"从 260 ms 起又转过   {tr['rotation'][t] - tr['rotation'][min(t, 260)]:.2f}°",
                23,
                col,
            )
    if not compare:
        msg = (
            "笔在拇指尖落稳"
            if t < 110
            else "食指和中指拨笔"
            if t < 160
            else "笔依靠惯性继续转动"
            if t < 467
            else "拦截与回摆"
            if t < 650
            else "合指夹持"
        )
        label(25, 619, msg, 25, WHITE)
        label(1255, 619, "青色为拇指，白环标出笔的一端", 21, GREY, "rm")
    note = (
        "只改动笔的两个角速度分量，保留平移和绕笔轴自转。"
        if compare
        else "固定腕   ·   正常重力   ·   静止空气   ·   角度按笔轴在水平面的投影累计"
    )
    if compare and t >= 400:
        note = "在 260–400 ms 内，正常轨迹多转了约 163°。两边都没有其他手指拨笔。"
    label(25, 677, note, 21, GREY)
    return canvas


def movie(out):
    normal, base = trial(("refined", "still", 0, 1, -1), True)
    stopped, cut = trial(("refined", "still", 0, 1, 260), True)
    assert normal["passed"] and not stopped["passed"]
    np.testing.assert_array_equal(base["ctrl"], cut["ctrl"])
    np.testing.assert_array_equal(base["q"][:261], cut["q"][:261])
    cam = Camera()
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-s",
        "1280x720",
        "-pix_fmt",
        "rgb24",
        "-r",
        "50",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
        try:
            for mode, times, pause in [
                (0, range(0, 1151, 20), 16),
                (1, range(70, 701, 2), 32),
                (2, range(200, 401, 2), 90),
            ]:
                for t in times:
                    frame = draw_frame(cam, base, cut, t, mode).tobytes()
                    process.stdin.write(frame)
                for _ in range(pause):
                    process.stdin.write(frame)
        finally:
            cam.renderer.close()
    if process.returncode:
        raise RuntimeError(process.returncode)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    movie(p.parse_args().out)
