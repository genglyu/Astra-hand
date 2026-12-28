"""Compose the studio rendering and telemetry from the same 1 kHz recording."""

import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
W, H = 1600, 900
ORANGE = "#ff974f"
LIGHT = "#f6f9ff"
DIM = "#c5d3e0"


@lru_cache(None)
def font(size, face):
    if face == "mono":
        return ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", size
        )
    kind = "Bold" if face == "bold" else "Regular"
    return ImageFont.truetype(
        f"/usr/share/fonts/opentype/noto/NotoSansCJK-{kind}.ttc", size, index=2
    )


@lru_cache(None)
def state(task):
    with np.load(OUT / f"{task}.npz") as data:
        y = data["turns"] if task == "charge" else data["qpos"][:, 22] * 1000
        return y, data["turns"], data["contacts"]


def frame(task, k, stride):
    spin = task == "charge"
    i = k * 5
    y, turns, contacts = state(task)
    base = Image.open(ROOT / ".cache" / task / f"{k:04d}.png").convert("RGB")
    assert base.size == (W, H)
    layer = Image.new("RGBA", base.size)
    draw = ImageDraw.Draw(layer)

    def label(x, y, text, size=24, face="regular", color=LIGHT, anchor="lm"):
        draw.text((x, y), text, font=font(size, face), fill=color, anchor=anchor)

    draw.rectangle((98, 100, 108, 128), ORANGE)
    label(128, 114, "SHARPA   /   WAVE 01", 24, "mono")
    label(94, 210, "指间绕转" if spin else "抛笔接回", 68, "bold")
    label(
        100, 285, "食指与中指协同" if spin else "掌心向上，屈指接笔", 27, "regular", DIM
    )
    label(94, 417, f"{max(turns[i], 0):.2f}", 86, "mono")
    label(324, 432, "圈", 28, "regular", DIM)
    contact = contacts[max(0, i - 1)]
    touching = contact.sum() > 0
    col = "#90e1d2" if touching else ORANGE
    draw.ellipse((102, 501, 116, 515), fill=col)
    text = "、".join(
        f for f, n in zip(["拇指", "食指", "中指", "无名指", "小指"], contact) if n > 0
    )
    label(133, 506, text + "接触" if text else "无手指接触", 23, "regular", LIGHT)
    left, right, top, bot = 102, 540, 610, 727
    label(left, 574, "绕转圈数" if spin else "笔心高度  /  mm", 20, "regular", DIM)
    label(right, 574, f"{i / 1000:.3f} s", 20, "mono", DIM, "rm")
    hi = 2.1 if spin else 140
    for line in [top, (top + bot) / 2, bot]:
        draw.line((left, line, right, line), fill=(215, 228, 244, 94), width=1)

    def pt(index):
        return left + (right - left) * index / (len(y) - 1), bot - (bot - top) * y[
            index
        ] / hi

    draw.line([pt(j) for j in range(0, len(y), 5)], fill=(225, 233, 249, 106), width=2)
    if i > 0:
        draw.line([pt(j) for j in range(0, i + 1, 5)], fill=ORANGE, width=4)
    x, py = pt(i)
    draw.ellipse((x - 6, py - 6, x + 6, py + 6), fill=LIGHT)
    label(101, 805, "MuJoCo   /   1 kHz   /   22 DOF", 20, "mono", DIM)
    label(1500, 805, "g = 9.81 m/s²", 20, "mono", DIM, "rm")
    label(
        1500, 115, "1×  实时" if stride == 4 else "0.25×  慢放", 24, "bold", LIGHT, "rm"
    )
    return Image.alpha_composite(base.convert("RGBA"), layer).convert("RGB")


def movie(realtime=False):
    dest = OUT / ("wave01_realtime.mp4" if realtime else "wave01.mp4")
    temp = dest.with_suffix(".part.mp4")
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{W}x{H}",
        "-framerate",
        "50",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "16",
        "-threads",
        "6",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(temp),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as pipe:
        for task, end, slow_end in [("charge", 517, 384), ("flip", 288, 206)]:
            for step, stop in [(4, end)] if realtime else [(4, end), (1, slow_end)]:
                for k in range(0, stop + 1, step):
                    pipe.stdin.write(frame(task, k, step).tobytes())
    if pipe.returncode:
        raise RuntimeError("ffmpeg failed")
    temp.replace(dest)
    frame("charge", 78, 4).save(OUT / "preview.png")


if __name__ == "__main__":
    if sys.argv[1:]:
        frame("charge", int(sys.argv[1]), 4).save(ROOT / ".cache" / "preview.png")
    else:
        movie(realtime=True)
        movie()
