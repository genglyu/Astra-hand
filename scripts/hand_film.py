"""Render genuine Wave 01 kinematics for the experimental records, separate from control RGB."""

import os
import subprocess
from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np
from optics import paint
from pen_lab import plant
from PIL import Image, ImageDraw, ImageFont

FPS = 50
BG = "#0b1119"
LINE = "#2d3c4a"
TEXT = "#f1f6f8"
MUTED = "#a6bbc6"
TEAL = "#63dfc5"
AMBER = "#ffc179"
RED = "#ff8c83"
BLUE = "#83beff"


@lru_cache(maxsize=128)
def font(size, weight="Regular", mono=False):
    if mono:
        f = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
        return ImageFont.truetype(f, size)
    base = Path("/usr/share/fonts/opentype/noto")
    f = base / ("NotoSansCJK-" + weight + ".ttc")
    if f.exists():
        return ImageFont.truetype(str(f), size, index=2)
    f = "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"
    return ImageFont.truetype(f, size)


def label(
    img, xy, text, size=24, color=TEXT, weight="Regular", anchor="lm", mono=False
):
    ImageDraw.Draw(img).text(
        xy, str(text), fill=color, font=font(size, weight, mono), anchor=anchor
    )


def unit(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


class Movie:
    def __init__(self, path, size=(1920, 1080), fps=FPS):
        self.path = path
        self.size = size
        self.tmp = path.with_suffix(".partial.mp4")
        self.handle = subprocess.Popen(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{size[0]}x{size[1]}",
                "-r",
                str(fps),
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-threads",
                "4",
                "-preset",
                "fast",
                "-crf",
                "17",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "-an",
                str(self.tmp),
            ],
            stdin=subprocess.PIPE,
        )

    def add(self, im, repeat=1):
        assert im.size == self.size
        frame = im.convert("RGB").tobytes()
        for _ in range(repeat):
            self.handle.stdin.write(frame)

    def close(self):
        self.handle.stdin.close()
        if self.handle.wait() != 0:
            raise RuntimeError("Video encoding failed")
        os.replace(self.tmp, self.path)


def element(scene, shape, size, center, attitude, color, spec=0.15, emission=0.04):
    obj = scene.geoms[scene.ngeom]
    scene.ngeom += 1
    mj.mjv_initGeom(
        obj,
        shape,
        np.asarray(size, float),
        np.asarray(center, float),
        np.asarray(attitude, float).ravel(),
        np.array([*color, 1.0], np.float32),
    )
    obj.specular = spec
    obj.shininess = 0.32
    obj.emission = emission


class Studio:
    def __init__(self, width, height, model=None, *, backdrop=0.55):
        self.backdrop = backdrop
        self.pen = model is None
        self.m = m = plant(full=True, audit=False) if self.pen else model
        self.d = mj.MjData(m)
        self.size = width, height
        m.vis.global_.offwidth = width
        m.vis.global_.offheight = height
        m.vis.quality.offsamples = 4
        m.vis.headlight.ambient[:] = [0.41, 0.44, 0.48]
        m.vis.headlight.diffuse[:] = [0.64, 0.64, 0.63]
        m.vis.headlight.specular[:] = 0.28
        m.vis.map.zfar = 45.0
        if self.pen:
            m.geom("barrel").rgba[:] = [0.25, 0.26, 0.28, 1.0]
        self.opt = mj.MjvOption()
        self.opt.geomgroup[3:] = 0
        self.opt.sitegroup[:] = 0
        self.render = mj.Renderer(m, height=height, width=width)
        self.cam = mj.MjvCamera()
        self.has_item = not self.pen and m.nq > 22
        if self.has_item:
            m.geom("floor").rgba[3] = 0.0
        self.view()

    def view(
        self,
        eye=(0.62, -0.78, 0.35),
        up=(0.0, 0.0, 1.0),
        aim=(0.012, -0.012, 0.11),
        span=0.233,
        distance=0.55,
    ):
        self.forward = -unit(eye)
        self.right = unit(np.cross(self.forward, up))
        self.up = np.cross(self.right, self.forward)
        self.aim = np.asarray(aim)
        self.cam.distance = distance
        self.cam.lookat[:] = self.aim
        self.pos = self.aim - distance * self.forward
        self.focal = self.size[1] * distance / span
        self.m.vis.global_.fovy = np.rad2deg(2 * np.arctan(0.5 * span / distance))
        self.cam.elevation = np.rad2deg(np.arcsin(self.forward[2]))
        self.cam.azimuth = np.rad2deg(np.arctan2(self.forward[1], self.forward[0]))
        return self

    def project(self, point):
        ray = np.asarray(point) - self.pos
        return (
            np.r_[self.size[0] / 2, self.size[1] / 2]
            + self.focal
            * (ray @ np.stack([self.right, -self.up]).T)
            / (ray @ self.forward)[..., None]
        )

    def frame(self, q, t=0):
        self.d.qpos[:] = q
        if self.has_item:
            self.d.mocap_pos[0, 1] = -0.091 - 0.16 * np.clip(
                (t - 850) / 450.0, 0.0, 1.0
            )
        mj.mj_fwdPosition(self.m, self.d)
        self.render.update_scene(self.d, camera=self.cam, scene_option=self.opt)
        scene = self.render.scene
        scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        for camera in scene.camera:
            camera.pos[:] = self.pos
            camera.forward[:] = self.forward
            camera.up[:] = self.up
        # Dark matte studio backdrop, decorative only.
        back = np.stack([self.right, self.up, -self.forward], 1)
        element(
            scene,
            mj.mjtGeom.mjGEOM_BOX,
            [max(2.0, 3 * self.backdrop), max(2.0, 3 * self.backdrop), 0.002],
            self.aim + self.backdrop * self.forward,
            back,
            [0.065, 0.099, 0.139],
            0.0,
            0.1,
        )
        if self.pen:
            paint(scene, q, True, True)
        if self.has_item:
            b = self.m.body("item").id
            p = self.d.xpos[b]
            R = self.d.xmat[b].reshape(3, 3)
            radius = self.m.geom("cylinder").size[0]
            for i in (-1, 1):
                element(
                    scene,
                    mj.mjtGeom.mjGEOM_CYLINDER,
                    [radius + 0.00005, 0.001, 0.0],
                    p + i * 0.078 * R[:, 2],
                    R,
                    [0.49, 0.90, 0.81],
                )
                element(
                    scene,
                    mj.mjtGeom.mjGEOM_CYLINDER,
                    [radius - 0.002, 0.0003, 0.0],
                    p + i * 0.085 * R[:, 2],
                    R,
                    [0.08, 0.38, 0.43],
                )
        return Image.fromarray(self.render.render())

    def close(self):
        self.render.close()


SIZE = (1920, 1080)
PANEL = "#111d29"


def page(title, kicker, note, index=1):
    im = Image.new("RGB", SIZE, BG)
    d = ImageDraw.Draw(im)
    d.rectangle([60, 44, 83, 50], fill=TEAL)
    label(
        im,
        (98, 46),
        f"ASTRA HAND    /    {index:02}    /    {kicker}",
        23,
        TEAL,
        mono=True,
    )
    label(im, (57, 103), title, 48, TEXT, "Bold")
    label(
        im, (1860, 46), "MOYING5090     /     MUJOCO", 23, MUTED, anchor="rm", mono=True
    )
    label(im, (1860, 103), note, 27, TEXT, "Medium", anchor="rm")
    return im


def panel(im, xy, w, h):
    x, y = xy
    ImageDraw.Draw(im).rounded_rectangle(
        [x, y, x + w, y + h], radius=18, fill=PANEL, outline=LINE, width=2
    )


def footer(im, text, last="物理 1 kHz     /     指令 500 Hz"):
    d = ImageDraw.Draw(im)
    d.line([60, 1004, 1860, 1004], fill=LINE, width=2)
    label(im, (60, 1038), text, 24, MUTED)
    label(im, (1860, 1038), last, 24, MUTED, anchor="rm")
