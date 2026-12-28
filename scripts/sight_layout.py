"""Dimensioned marker layout and four simultaneous RGB exposures from one held-out episode."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import json

import numpy as np
from lab_movie import AMBER, BG, LIGHT, MINT, MUTED, PANEL, RULE, layout
from optics import RIG, Renderer
from PIL import Image
from sight_eval import DEST

HUES = ("#ff5656", "#68ec70", "#ff57e3", "#47dfe9")


def diagram():
    t = 550
    with np.load(DEST / "sample.npz") as src:
        pose = src["qpos"][t]
        band = src["marks"][t // 10, :, :2, 2] > 0
    stats = json.loads((DEST / "test.json").read_text())
    rig = Renderer()
    try:
        frames = [rig.image(pose, i)[0] for i in range(4)]
    finally:
        rig.close()
    canvas = Image.new("RGB", (1600, 978), BG)
    d, put = layout(canvas)
    d.rectangle((42, 36, 49, 76), fill=MINT)
    put(68, 54, "转笔   /   色标设计与四个观察位置", 36, LIGHT, "bold")
    put(
        1554,
        56,
        "Wave 01     ·     14 g 偏重笔     ·     MuJoCo 仿真",
        22,
        MUTED,
        "regular",
        "rm",
    )
    d.rounded_rectangle((42, 114, 1558, 454), radius=14, fill=PANEL)
    put(73, 148, "笔身展开示意", 23, LIGHT, "bold")
    x = 593
    scale = 6.9
    y = 287
    pos = lambda v: round(x + v * scale)
    # Projected outline, with all four rows unwrapped to show the circumferential code.
    d.rounded_rectangle(
        (pos(-71), y - 54, pos(71), y + 54),
        radius=52,
        fill="#23384a",
        outline="#5b758c",
        width=2,
    )
    for s, tone in [(-1, "#3675ff"), (1, "#f6d23c")]:
        c = pos(60 * s)
        d.rectangle((c - 20, y - 53, c + 20, y + 53), fill=tone)
        for j, hue in enumerate(HUES):
            z = pos(s * 44)
            d.rounded_rectangle(
                (z - 62, y - 43 + j * 25, z + 62, y - 33 + j * 25), radius=2, fill=hue
            )
        d.line((c, 224, c, 186), fill=MUTED, width=2)
        d.line((c - 6, 199, c + 6, 187), fill=MUTED, width=2)
    d.line((pos(-60), 193, pos(60), 193), fill=MUTED, width=2)
    d.rectangle((x - 126, 175, x + 126, 210), fill=PANEL)
    put(x, 191, "色环中心距 120 mm", 21, LIGHT, "bold", "mm")
    put(x, y, "中央握持区", 23, MUTED, "bold", "mm")
    for s, label in ((-1, "蓝端"), (1, "黄端")):
        put(
            pos(s * 60), 371, label, 21, "#7eb6ff" if s < 0 else "#ffdf55", "bold", "mm"
        )
    put(x, 370, "纵纹分两段，每段长 18 mm", 21, LIGHT, "regular", "mm")
    put(
        x,
        416,
        "笔长 142 mm    ·    直径 12 mm    ·    端部色环宽 6 mm    ·    纵纹中心距笔心 44 mm",
        19,
        MUTED,
        "regular",
        "mm",
    )
    d.line((1124, 141, 1124, 427), fill=RULE, width=2)
    put(1157, 148, "横截面", 23, LIGHT, "bold")
    cx, cy = 1346, 269
    d.ellipse(
        (cx - 79, cy - 79, cx + 79, cy + 79), fill="#24394b", outline="#738da0", width=2
    )
    for j, hue in enumerate(HUES):
        d.arc(
            (cx - 78, cy - 78, cx + 78, cy + 78),
            start=-j * 90 - 9,
            end=-j * 90 + 9,
            fill=hue,
            width=10,
        )
    put(cx, cy, "90°", 27, LIGHT, "mono", "mm")
    put(cx, 382, "四种颜色按方位区分", 21, LIGHT, "bold", "mm")
    put(cx, 416, "相邻纵纹间隔 90°", 19, MUTED, "regular", "mm")
    put(43, 506, "同一时刻的四路图像", 28, LIGHT, "bold")
    put(
        1554,
        507,
        f"样本 000    ·    {t} ms    ·    下方比例为 64 条测试轨迹中两端都可见的帧占比",
        19,
        MUTED,
        "regular",
        "rm",
    )
    for i, (frame, cam, title) in enumerate(
        zip(frames, RIG, ("近腕 A", "近腕 B", "头部", "外部侧面"))
    ):
        left = 43 + i * 384
        canvas.paste(
            Image.fromarray(frame).resize((362, 272), Image.Resampling.LANCZOS),
            (left, 548),
        )
        put(left + 1, 856, title, 23, LIGHT, "bold")
        both = band[i].all()
        visibility = (
            "两端可见"
            if both
            else "仅见黄端"
            if band[i, 1]
            else "仅见蓝端"
            if band[i, 0]
            else "均不可见"
        )
        put(left + 357, 855, visibility, 19, MINT if both else AMBER, "regular", "rm")
        pct = 100 * stats["visibility"][cam.name]["both"]
        d.rounded_rectangle((left, 892, left + 268, 900), radius=4, fill=RULE)
        d.rounded_rectangle(
            (left, 892, left + 268 * pct / 100, 900), radius=4, fill=MINT
        )
        put(left + 359, 894, f"{pct:.1f}%", 19, LIGHT, "mono", "rm")
    put(
        43,
        953,
        "固定手腕，机位为假设安装位置。可见性来自 RGB 像素，未额外注入检测漏报。",
        18,
        MUTED,
    )
    canvas.save(DEST / "layout.png")


if __name__ == "__main__":
    diagram()
