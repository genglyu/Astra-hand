"""Compose 50 fps video from 1 kHz recordings. Motion, contact and angle share a clock."""

import argparse
import os
import subprocess
from functools import lru_cache

import numpy as np
from hand import ROOT
from inhand import TASKS, prepare
from movie import DIM, LIGHT, H, W, font
from PIL import Image, ImageDraw
from weighted import OUTPUT

INFO = {
    "weighted": (
        "偏重笔",
        "指间绕转",
        "14 g   ·   内置 4 g 配重，质心偏移 14 mm",
        "#ffc066",
    ),
    "ball": ("球体", "掌内旋转", "84 g   ·   直径 68 mm", "#61e2d6"),
    "apple": ("苹果", "掌内旋转", "116 g   ·   五瓣轮廓，偏心刚体", "#ff907f"),
}


def render(task, extra_frames=()):
    ticks = prepare(task)
    ids = sorted(
        set(range(0, len(ticks), 2 if task == "weighted" else 4))
        | {len(ticks) - 1}
        | set(extra_frames)
    )
    cmd = [
        str(ROOT / ".cache/cycles/bin/python"),
        "scripts/studio.py",
        task,
        *map(str, ids),
    ]
    with (ROOT / ".cache" / (task + ".log")).open("w") as log:
        subprocess.run(
            cmd,
            cwd=ROOT,
            env={**os.environ, "SPP": os.getenv("SPP", "24"), "SCALE": "100"},
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )


@lru_cache(None)
def sequence(k):
    name = k.removesuffix("_simple")
    out = OUTPUT / "simple" if k != name else OUTPUT
    with np.load(out / f"{name}.npz") as d:
        a = d["turns"]
        settle = int(d["settle_steps"])
        a[:settle] = 0.0
        stop = int(d["stop_steps"]) if k != "weighted" else len(a) - 1001
        return a, settle, stop, d["contacts"]


@lru_cache(None)
def shade():
    row = 0.93 * (1 - np.clip((np.arange(W) - 160) / (680 - 160), 0, 1))
    row = row**2 * (3 - 2 * row)
    rgba = Image.new("RGBA", (W, H), (9, 19, 31))
    rgba.putalpha(Image.fromarray(np.tile(np.uint8(row * 236), (H, 1))))
    return rgba


def frame(task, k, speed=1.0):
    t = k * 5
    a, start, stop, contact = sequence(task)
    basic = task.removesuffix("_simple")
    simple = basic != task
    title, verb, sub, color = INFO[basic]
    if simple:
        verb = "三指拨动"
        sub = "中指、无名指和小指协作" if basic == "apple" else "拇指、中指和小指协作"
    with Image.open(ROOT / ".cache" / task / f"{k:04d}.png") as picture:
        if picture.size != (W, H):
            raise ValueError(f"Re-render {task} frame {k} at full size")
        base = Image.alpha_composite(picture.convert("RGBA"), shade())
    layer = Image.new("RGBA", base.size)
    dr = ImageDraw.Draw(layer)

    def label(x, y, txt, size=24, style="regular", ink=LIGHT, anchor="lm"):
        dr.text((x, y), txt, fill=ink, font=font(size, style), anchor=anchor)

    left, right = 76, 466
    accent = color
    dr.rectangle((left, 77, left + 8, 101), fill=accent)
    label(99, 88, "SHARPA  /  WAVE 01", 22, "mono")
    counter = (
        f"0{TASKS.index(basic) + 1} / 03"
        if not simple
        else f"0{('apple', 'ball').index(basic) + 1} / 02"
    )
    label(right, 88, counter, 19, "mono", accent, "rm")
    label(left - 2, 178, title, 66, "bold")
    label(left + len(title) * 66 + 20, 189, verb, 30, "bold", DIM)
    label(left, 247, sub, 22, "regular", DIM)
    if t < start:
        status = "预夹" if task == "weighted" else "抓稳"
    elif t >= stop:
        status = "停稳"
    elif task == "weighted":
        status = "绕转"
    else:
        status = f"拨动 {(t - start) // 420 + 1:02d} / {(stop - start) // 420:02d}"
    v = a[t]
    if abs(v) < 0.005:
        v = 0.0
    label(left - 6, 364, f"{v:.2f}", 84 if v >= 0 else 67, "mono")
    label(294, 384, "圈", 24, "regular", DIM)
    label(right, 385, status, 22, "bold", accent, "rm")
    top, bot = 456, 576

    def xy(i):
        return left + (right - left) * i / (len(a) - 1), bot - (bot - top) * a[i] / 2.0

    for j in range(3):
        y = bot - (bot - top) * j / 2
        dr.line((left, y, right, y), fill=(178, 200, 229, 62), width=2)
    for i in (start, stop):
        x, _ = xy(i)
        dr.line((x, top - 4, x, bot + 4), fill=(182, 204, 227, 65), width=1)
    points = [xy(i) for i in range(0, len(a), 5)]
    dr.line(points, fill=(209, 227, 244, 95), width=3, joint="curve")
    if k:
        dr.line(points[: k + 1], fill=accent, width=4, joint="curve")
    x, y = xy(t)
    dr.ellipse((x - 6, y - 6, x + 6, y + 6), fill=LIGHT)
    label(left, 615, "累计圈数", 20, "regular", DIM)
    label(right, 615, f"{t / 1000:5.3f} s", 20, "mono", LIGHT, "rm")
    if task == "weighted":
        dr.rounded_rectangle((left, 689, right, 709), 10, fill="#e97832")
        dr.rounded_rectangle((left, 689, left + 38, 709), 9, fill="#4689f6")
        center = (left + right) / 2
        offset = (right - left) / 142.0
        dr.rectangle(
            (center + 41 * offset, 689, center + 57 * offset, 709), fill=accent
        )
        dr.rectangle((center - 1, 688, center + 1, 710), fill=DIM)
        x = center + 14 * offset
        dr.rectangle((x - 5, 687, x + 5, 711), fill="#0f2130")
        dr.rectangle((x - 3, 687, x + 3, 711), fill=LIGHT)
        label(x, 738, "质心", 18, "regular", LIGHT, "mm")
        label(center + 49 * offset, 738, "配重", 18, "regular", accent, "mm")
    else:
        label(left, 683, "接触记录", 19, "regular", DIM)
        active = contact[max(0, t - 1)] > 0 if t else np.zeros(6, dtype=bool)
        for j, (digit, on) in enumerate(
            zip(["掌心", "拇指", "食指", "中指", "无名指", "小指"], active)
        ):
            x = left + 15 + 71 * j
            label(x, 734, digit, 18, "bold", accent if on else "#9fb0c2", "mm")
            dr.rounded_rectangle(
                (x - 15, 753, x + 15, 757), 2, fill=accent if on else "#435169"
            )
    label(left, 828, "固定手腕   /   无视觉与触觉反馈", 22, "bold", LIGHT)
    label(1525, 72, "1×  实时" if speed == 1 else "0.5×  慢放", 22, "bold", LIGHT, "rm")
    label(
        1525,
        830,
        "g = 9.81 m/s²" if task == "weighted" else "MuJoCo   /   1 kHz   /   9.81 m/s²",
        19,
        "mono",
        LIGHT,
        "rm",
    )
    return Image.alpha_composite(base, layer).convert("RGB")


def encode(task, slow=False):
    name = task.removesuffix("_simple")
    dest = (OUTPUT if task == name else OUTPUT / "simple") / (
        name + ("_slow" if slow else "") + ".mp4"
    )
    tmp = dest.with_suffix(".part.mp4")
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
        "-threads",
        "6",
        "-crf",
        "15",
        "-preset",
        "fast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(tmp),
    ]
    end = (len(sequence(task)[0]) - 1) // 5
    ids = list(range(0, end + 1, 2 if slow else 4))
    if ids[-1] != end:
        ids[-1] = end
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for i in ids:
            proc.stdin.write(frame(task, i, 0.5 if slow else 1).tobytes())
    if proc.returncode:
        raise RuntimeError(f"Could not encode {dest}")
    tmp.replace(dest)
    print(dest, len(ids), "frames", flush=True)


def compose(simple=False):
    out = OUTPUT / "simple" if simple else OUTPUT
    tasks = ("apple", "ball") if simple else TASKS
    for task, preview in zip(tasks, (280, 324) if simple else (120, 324, 280)):
        key = task + "_simple" if simple else task
        encode(key)
        frame(key, preview).save(out / f"{task}_preview.png")
    if not simple:
        encode("weighted", True)
    index = ROOT / ".cache" / ("simple.txt" if simple else "inhand.txt")
    index.write_text("".join(f"file '{out}/{key}.mp4'\n" for key in tasks))
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(index),
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(out / "in_hand.mp4"),
        ],
        check=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--compose", action="store_true", help="Reuse existing studio frames"
    )
    p.add_argument("--simple", action="store_true")
    opt = p.parse_args()
    if not opt.compose:
        for task in ("apple_simple", "ball_simple") if opt.simple else TASKS:
            render(task)
    compose(opt.simple)
