"""Show timed contact forces without feeding them to the open-loop controller."""

import argparse
import json
import subprocess
from functools import lru_cache

import numpy as np
from finger_compare import project, project_points
from hand import ROOT
from inhand_movie import render, shade
from movie import DIM, LIGHT, font
from PIL import Image, ImageDraw
from roles import FINGERS
from weighted import OUTPUT

KEY = "apple_five"
FOLDER = OUTPUT / "five"
DIGITS = ("拇指", "食指", "中指", "无名指", "小指")
INK = ("#ffc369", "#83eada", "#92c4ff", "#dda5ff", "#ff9984")
# The fifth 420 ms stroke, rendered at 200 fps for native quarter speed.
SLOW = range(456, 541)


@lru_cache(None)
def load():
    with np.load(FOLDER / "apple.npz") as d:
        a = d["turns"]
        start, stop = int(d["settle_steps"]), int(d["stop_steps"])
        assert start == 600 and stop == 4800
        a[:start] = 0
        f = d["normal_n"][:, 1:]
        assert d["fingers"][1:].tolist() == list(FINGERS)
    pos = project(KEY, "apple", FINGERS, crop=False)
    results = json.loads((OUTPUT / "roles.json").read_text())["apple"]["five"]
    np.testing.assert_allclose(a[-1], results["baseline"]["result"]["turns"])
    return a, f, pos, results


@lru_cache(None)
def contacts():
    with np.load(FOLDER / "apple_links.npz") as d:
        assert d["digits"][1:].tolist() == list(FINGERS)
        points = d["strongest_xyz_n"][:, 1:, :3]
    return project_points(points)


def tag(dr, x, y, txt, size=22, style="regular", tone=LIGHT, anchor="lm"):
    dr.text((x, y), txt, font=font(size, style), fill=tone, anchor=anchor)


def badge(dr, x, y, j, r=16, live=True):
    color = INK[j]
    dr.ellipse((x - r - 2, y - r - 2, x + r + 2, y + r + 2), fill="#0e1f2d")
    dr.ellipse(
        (x - r, y - r, x + r, y + r),
        fill=color if live else "#0e1f2d",
        outline=color,
        width=2,
    )
    tag(
        dr,
        x,
        y - 1,
        str(j + 1),
        int(r * 1.23),
        "mono",
        "#142639" if live else color,
        "mm",
    )


def frame(k, slow=False):
    t = 5 * k
    a, f, pos, _ = load()
    with Image.open(ROOT / ".cache" / KEY / f"{k:04d}.png") as src:
        if src.size != (1600, 900):
            raise ValueError("Expected full-size studio frames")
        im = Image.alpha_composite(src.convert("RGBA"), shade()).convert("RGB")
    dr = ImageDraw.Draw(im)
    color = INK[1]
    dr.rectangle((66, 61, 73, 87), fill=color)
    tag(dr, 92, 73, "SHARPA  /  WAVE 01", 22, "mono")
    tag(dr, 62, 155, "五指转苹果", 61, "bold")
    tag(dr, 66, 221, "掌心朝上    /    固定手腕    /    116 g", 22, "regular", DIM)
    value = a[t] if abs(a[t]) > 0.005 else 0
    tag(dr, 61, 309, f"{value:.2f}", 73, "mono")
    tag(dr, 251, 328, "圈", 23, "regular", DIM)
    stage = (
        "预握"
        if t < 600
        else ("停稳" if t >= 4800 else f"拨动   {(t - 600) // 420 + 1:02d} / 10")
    )
    tag(dr, 511, 324, stage, 24, "bold", color, "rm")
    dr.line((66, 378, 512, 378), fill="#405369", width=2)
    tag(dr, 66, 414, "手指接触力", 24, "bold")
    tag(dr, 510, 414, "最近 420 ms", 20, "regular", DIM, "rm")
    current = f[t - 1] if t else np.zeros(5)
    for j, name in enumerate(DIGITS):
        y = 476 + 62 * j
        on = current[j] > 0.1
        badge(dr, 82, y, j, 15, on)
        tag(dr, 112, y - 1, name, 22, "bold", INK[j] if on else LIGHT)
        x1, x2, bottom = 204, 399, y + 17
        dr.line((x1, bottom, x2, bottom), fill="#46576a")
        # Peak-preserving two-millisecond bins. The right boundary is the last completed physics step.
        window = (
            np.pad(f[max(0, t - 420) : t, j], (max(0, 420 - t), 0))
            .reshape(-1, 2)
            .max(1)
        )
        xy = [
            (x1 + (x2 - x1) * i / 209, bottom - min(force / 30, 1) * 39)
            for i, force in enumerate(window)
        ]
        if window.max() > 0.01:
            dr.line(xy, fill=INK[j], width=2, joint="curve")
        tag(dr, 509, y, f"{current[j]:4.1f} N", 21, "mono", INK[j] if on else DIM, "rm")
        x, y2 = pos[j, k]
        if on:
            hx, hy = contacts()[t - 1, j]
            dr.line((x, y2, hx, hy), fill="#152336", width=4)
            dr.line((x, y2, hx, hy), fill=INK[j], width=2)
            dr.ellipse(
                (hx - 8, hy - 8, hx + 8, hy + 8),
                fill="#112537",
                outline=INK[j],
                width=2,
            )
            dr.ellipse((hx - 4, hy - 4, hx + 4, hy + 4), fill=INK[j])
        badge(dr, x, y2, j, 12, on)
    tag(dr, 65, 762, "实心编号表示该指法向力超过 0.1 N", 19, "regular", DIM)
    tag(dr, 65, 794, "连线指向受力最大的接触点，含遮挡处", 19, "regular", DIM)
    tag(dr, 65, 837, "固定动作    /    无视觉与触觉反馈", 23, "bold")
    tag(
        dr,
        1528,
        74,
        "0.25×   第五次拨动回放" if slow else "1×   实时",
        23,
        "bold",
        LIGHT,
        "rm",
    )
    tag(
        dr,
        1528,
        837,
        f"{t / 1000:5.3f} s   /   1 kHz   /   9.81 m/s²",
        20,
        "mono",
        LIGHT,
        "rm",
    )
    return im


def summary():
    a, _, _, r = load()
    with Image.open(ROOT / ".cache" / KEY / f"{(len(a) - 1) // 5:04d}.png") as raw:
        pic = raw.convert("RGB")
    fade = Image.new("RGBA", pic.size, (6, 16, 28, 216))
    pic = Image.alpha_composite(pic.convert("RGBA"), fade).convert("RGB")
    dr = ImageDraw.Draw(pic)
    tag(dr, 111, 100, "预握后停住一根手指，会怎样？", 49, "bold")
    tag(dr, 1485, 100, f"完整动作    {a[-1]:.3f} 圈", 30, "bold", INK[1], "rm")
    tag(
        dr,
        114,
        180,
        "逐次只固定一根手指的伺服目标，其余四指沿用相同指令。",
        26,
        "regular",
        DIM,
    )
    tag(dr, 116, 275, "手指", 23, "bold", DIM)
    tag(dr, 622, 275, "完整动作中接触时长", 23, "bold", DIM, "rm")
    tag(dr, 924, 275, "出力的拨动次数", 23, "bold", DIM, "rm")
    tag(dr, 1483, 275, "停用该指后", 23, "bold", DIM, "rm")
    for i, key in enumerate(FINGERS):
        y = 351 + i * 81
        dr.line((115, y - 40, 1485, y - 40), fill="#405365")
        badge(dr, 135, y, i, 17)
        tag(dr, 176, y, DIGITS[i], 27, "bold", INK[i])
        data = r["baseline"]["turn"]
        ms = data["contacts"][key]["ms_gt_10mN"]
        cnt = sum(n > 10 for n in data["cycles_gt_100mN_ms"][key])
        tag(dr, 622, y, f"{ms:,} ms", 27, "mono", LIGHT, "rm")
        tag(dr, 924, y, f"{cnt:2} / 10", 27, "mono", LIGHT, "rm")
        trial = r["hold_" + key]["result"]
        label = f"{trial['turns']:.3f} 圈" if trial["retained"] else "未稳定留手"
        x = 1010
        dr.rounded_rectangle((x, y - 7, x + 270, y + 7), 7, fill="#3b4f61")
        if trial["retained"] and trial["turns"] > 0:
            dr.rounded_rectangle(
                (x, y - 7, x + 270 * min(1.0, trial["turns"] / a[-1]), y + 7),
                7,
                fill=INK[i],
            )
        tag(dr, 1485, y, label, 27, "bold", LIGHT, "rm")
    tag(
        dr,
        115,
        784,
        "旋转阶段 4.2 s    /    接触时长按法向力大于 0.01 N 统计",
        22,
        "regular",
        DIM,
    )
    tag(
        dr,
        115,
        829,
        "每次拨动中，法向力超过 0.1 N 的时间累计达到 11 ms，计作一次出力。",
        22,
        "regular",
        DIM,
    )
    return pic


def compose():
    a, _, _, _ = load()
    target = FOLDER / "apple.mp4"
    part = target.with_suffix(".part.mp4")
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
        "1600x900",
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
        str(part),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for k in range(0, len(a) // 5 + 1, 4):
            pic = frame(k)
            if k == 200:
                pic.save(FOLDER / "apple_preview.png")
            proc.stdin.write(pic.tobytes())
        for k in SLOW:
            proc.stdin.write(frame(k, True).tobytes())
        result = summary()
        result.save(FOLDER / "roles.png")
        endcard = result.tobytes()
        for _ in range(200):
            proc.stdin.write(endcard)
    if proc.returncode:
        raise RuntimeError("Encoding failed")
    part.replace(target)
    print(target, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--compose", action="store_true", help="Use existing rendered frames"
    )
    if not p.parse_args().compose:
        render(KEY, SLOW)
    compose()
