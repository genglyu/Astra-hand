"""Full-speed continuous take, followed by an annotated high-rate replay of the same physics."""

import argparse
import json

import numpy as np
from hand import axis
from lab_movie import AMBER, LIGHT, MINT, MUTED, encode, layout
from PIL import Image, ImageDraw
from tricks import LOCAL, OUT, ROOT, TASKS
from walk_train import PATH, PRE, SPAN

LABELS = {
    "walk": "指背滚币",
    "toss": "抛币与接回",
    "prop": "道具旋转抛接",
    "cards": "整叠翻牌",
    "cards_back": "翻牌动作分解",
}
DIGITS = ("拇指", "食指", "中指", "无名指", "小指")
INK = (8, 18, 31, 228)


def clean(key, t):
    path = ROOT / ".cache" / key / f"{t // 5:04d}.png"
    with Image.open(path) as src:
        return src.convert("RGB")


def panel(canvas, x0, y0, x1, y1, color=INK, r=22):
    d = ImageDraw.Draw(canvas, "RGBA")
    d.rounded_rectangle([x0, y0, x1, y1], radius=r, fill=color)


def frame(k, d, r, t, rate=1):
    src = clean("cards_back" if k == "cards" and rate < 1 else k, t)
    title = LABELS[k]
    slow = rate < 1
    panel(src, 40, 36, 405, 142)
    dr, put = layout(src)
    tone = MINT if not slow else AMBER
    dr.rounded_rectangle((64, 60, 70, 118), radius=3, fill=tone)
    put(91, 71, title, 31, LIGHT, "bold")
    put(91, 111, "WAVE 01   /   MUJOCO", 18, MUTED, "mono")
    put(375, 76, f"{rate:g}×", 22, tone, "mono", "rm")
    put(375, 112, "慢放" if slow else "原速", 18, tone, "regular", "rm")
    if not slow:
        return src
    if k == "walk":
        panel(src, 1188, 38, 1560, 158)
        panel(src, 350, 768, 1250, 870)
        dr, put = layout(src)
        a = axis(d["qpos"][t, 25:]) @ LOCAL.T
        name = "太阳面" if a[2] > 0.41 else ("星形面" if a[2] < -0.41 else "翻面中")
        col = "#ffc288" if a[2] > 0.41 else "#93cfff" if a[2] < -0.41 else LIGHT
        phase = "正向" if t <= PRE + SPAN * 3 else "反向"
        force = d["normal_n"][max(t - 19, 0) : max(t, 1), 0, 2:].mean(0)
        put(1214, 75, "朝上", 19, MUTED)
        put(1530, 75, name, 26, col, "bold", "rm")
        put(1214, 121, "当前承托", 19, MUTED)
        put(
            1530,
            121,
            DIGITS[int(force.argmax()) + 1] if force.max() > 0.005 else "离开指面",
            26,
            MINT,
            "bold",
            "rm",
        )
        put(380, 798, "转移方向", 17, MUTED)
        put(380, 835, phase, 25, LIGHT, "bold")
        dr.line((512, 820, 1192, 820), fill="#62768e", width=2)
        progress = np.clip((t - PRE) / SPAN, 0, 6)
        dr.line((512, 820, 512 + 680 * progress / 6, 820), fill=MINT, width=4)
        for j, kf in enumerate(PATH):
            x = 512 + 680 * j / 6
            here = abs(j - progress) < 0.46
            dr.ellipse(
                (x - 8, 812, x + 8, 828), fill=MINT if j <= progress else "#657991"
            )
            put(
                x,
                790,
                DIGITS[kf + 1],
                19 if not here else 22,
                LIGHT if here else MUTED,
                "bold" if here else "regular",
                "mm",
            )
        put(1194, 850, f"{t / 1000:0.3f} s", 17, MUTED, "mono", "rm")
    elif k in ("toss", "prop"):
        panel(src, 40, 164, 348, 371)
        dr, put = layout(src)
        a = r["air_start_ms"]
        b = r["air_end_ms"]
        state = (
            "准备" if t < a - 30 else "拨起" if t < a else "腾空" if t < b else "接回"
        )
        put(65, 201, state, 24, MINT, "bold")
        put(324, 201, f"{max(0, min(t, b) - a)} ms", 22, LIGHT, "mono", "rm")
        h = d["com_m"][:, 0, 0] - d["com_m"][148, 0, 0]
        x = np.arange(100, 781)
        pts = np.column_stack([65 + (x - 100) * 259 / 680, 310 - h[x] * 580.0])
        dr.line(list(map(tuple, pts)), fill="#556c80", width=2)
        j = max(0, min(len(x) - 1, t - 100))
        if j:
            dr.line(list(map(tuple, pts[: j + 1])), fill=MINT, width=3)
        u, v = pts[j]
        dr.ellipse((u - 6, v - 6, u + 6, v + 6), fill=LIGHT)
        put(65, 343, "相对起手高度", 17, MUTED)
        put(324, 343, f"{h[t] * 1000:5.1f} mm", 20, LIGHT, "mono", "rm")
    elif k == "cards":
        panel(src, 40, 165, 340, 315)
        dr, put = layout(src)
        a = axis(d["qpos"][t, 25:29])
        angle = float(np.degrees(np.arctan2(-a[2], a[0])))
        if angle < -45:
            angle += 360.0
        face = "红桃 A" if a[0] > 0.68 else "黑桃 7" if a[0] < -0.68 else "翻面中"
        put(66, 204, "向上牌面", 18, MUTED)
        put(314, 204, face, 26, "#ff958f" if a[0] > 0.68 else LIGHT, "bold", "rm")
        put(66, 245, "翻转角", 18, MUTED)
        put(314, 245, f"{angle:>5.1f}°", 23, MINT, "mono", "rm")
        put(66, 285, "侧视回放", 18, MUTED)
        put(314, 285, f"{t / 1000:.3f} s", 20, LIGHT, "mono", "rm")
    return src


def build(k):
    src = k.removesuffix("_back")
    r = json.loads((OUT / (src + ".json")).read_text())
    if not r["passed"]:
        raise RuntimeError("Only validated takes can be presented")
    with np.load(OUT / (src + ".npz")) as f:
        d = dict(f)
    n = len(d["ctrl"])
    speed = 0.5 if k == "walk" else 0.25
    slow = range(120, 3800, 10) if k == "walk" else range(100, 780, 5)
    if k == "cards":
        slow = range(500, 1250, 5)
    with encode(OUT / (k + ".mp4")) as send:
        send(frame(k, d, r, 0), 12)
        for t in range(0, n, 20):
            send(frame(k, d, r, t))
        send(frame(k, d, r, n // 20 * 20), 22)
        for t in slow:
            send(frame(k, d, r, t, speed))
        send(frame(k, d, r, slow[-1], speed), 20)
    cover = 1900 if k == "walk" else 340 if k == "toss" else 370 if k == "prop" else 180
    clean(k, cover).save(OUT / (k + "_preview.png"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tasks", choices=TASKS, nargs="+")
    for k in ap.parse_args().tasks:
        build(k)
