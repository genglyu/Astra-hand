"""A clean uncut take and a time-aligned breakdown of the same simulated hand."""

import json

import numpy as np
from lab_movie import AMBER, BG, LIGHT, MINT, MUTED, PANEL, RULE, encode, layout
from PIL import Image
from poker import OUT
from stage_movie import clean, panel

RED = "#ff9c99"
SKY = "#a0d6ff"
PARTS = ("掌", "拇", "食", "中", "无名", "小")
LENSES = ("poker", "poker_rear", "poker_side")
SLOW = range(140, 865, 5)


def comparison(r):
    im = Image.new("RGB", (1600, 1024), BG)
    _dr, put = layout(im)
    t = r["duration_ms"] // 20 * 20
    angle = r["ending_normal_separation_deg"]
    for j, (key, tick, title) in enumerate(
        [
            ("poker", 180, "观众视角   /   动作前"),
            ("poker", t, "观众视角   /   动作后"),
            ("poker_rear", t, "背面   /   拇指与中指夹住旧牌"),
            ("poker_side", t, f"侧面   /   两张牌的夹角为 {angle:.1f}°"),
        ]
    ):
        x = 16 + (j % 2) * 792
        y = 6 + (j // 2) * 507
        put(x + 8, y + 30, title, 23, LIGHT, "bold")
        put(x + 762, y + 30, f"{tick:4d} ms", 20, MINT, "mono", "rm")
        im.paste(
            clean(key, tick).resize((776, 437), Image.Resampling.LANCZOS), (x, y + 58)
        )
    im.save(OUT / "comparison.png")


def audience(t):
    im = clean("poker", t)
    panel(im, 38, 36, 457, 160)
    dr, put = layout(im)
    dr.rounded_rectangle((62, 58, 68, 134), radius=3, fill=MINT)
    put(92, 76, "Snap Change", 34, LIGHT, "bold")
    put(92, 121, "WAVE 01    /    88.9 × 63.5 mm", 18, MUTED, "mono")
    put(420, 77, "1×", 23, MINT, "mono", "rm")
    return im


def panel_view(t, r, d, slow):
    im = Image.new("RGB", (1600, 900), BG)
    dr, put = layout(im)
    dr.rounded_rectangle((38, 32, 45, 75), 3, fill=MINT)
    put(68, 50, "Snap Change", 36, LIGHT, "bold")
    put(330, 52, "三机位同步回放", 24, MUTED)
    put(
        1554,
        52,
        f"{t:04d} ms    /    " + ("0.25×" if slow else "1×"),
        23,
        AMBER if slow else MINT,
        "mono",
        "rm",
    )
    dr.line((38, 96, 1562, 96), fill=RULE, width=2)
    for j, (name, xy, size) in enumerate(
        [
            ("正面", (38, 124), (905, 509)),
            ("背面", (986, 124), (576, 324)),
            ("侧面", (986, 467), (576, 324)),
        ]
    ):
        x, y = xy
        img = clean(LENSES[j], t).resize(size, Image.Resampling.LANCZOS)
        im.paste(img, xy)
        dr.rounded_rectangle((x + 11, y + 11, x + 83, y + 48), 9, fill=BG)
        put(x + 47, y + 28, name, 18, LIGHT, "bold", "mm")
    step = round(0.001 / float(d["step_s"]))
    i = t * step
    force = d["normal_n"][i - 5 * step : i, :, :6].max(0)
    dr.rounded_rectangle((38, 653, 943, 791), 15, fill=PANEL)
    dr.line((468, 676, 468, 769), fill=RULE, width=2)
    for j, name, tint in [(0, "红桃 A", RED), (1, "黑桃 7", SKY)]:
        x = 65 + 202 * j
        put(x, 694, name, 22, tint, "bold")
        digits = "、".join(name for name, on in zip(PARTS, force[j] > 0.005) if on)
        put(x, 749, (digits + "指") if digits else "未接触", 21, LIGHT, "regular")
    put(503, 695, "牌面夹角", 19, MUTED)
    put(503, 747, f"{d['separation_deg'][i]:5.1f}°", 28, LIGHT, "mono")
    put(704, 695, "旧牌相对深度", 19, MUTED)
    put(704, 747, f"{d['behind_mm'][i]:+5.1f} mm", 27, MINT, "mono")
    put(40, 843, "接触取最近 5 毫秒，阈值 5 mN", 19, MUTED)
    if t < 280:
        status = "起手   /   两张牌叠放"
    elif t < r["index_first_black_ms"]:
        status = "中指带动红桃 A"
    elif t < r["fully_behind_from_ms"]:
        status = "食指接住黑桃 7，旧牌绕过下沿"
    else:
        status = "正面完整遮挡，旧牌留在手中"
    put(
        1556,
        842,
        status,
        23,
        MINT if t >= r["fully_behind_from_ms"] else LIGHT,
        "bold",
        "rm",
    )
    return im


def build():
    with np.load(OUT / "poker.npz") as f:
        d = {k: f[k] for k in ["normal_n", "separation_deg", "behind_mm", "step_s"]}
    r = json.loads((OUT / "poker.json").read_text())
    if not r["passed"]:
        raise ValueError("Failed transfer")
    speed = range(0, r["duration_ms"], 20)
    with encode(OUT / "audience.mp4") as send:
        for t in speed:
            send(clean("poker", t))
    with encode(OUT / "poker.mp4") as send:
        send(audience(0), 15)
        for t in speed:
            send(audience(t))
        send(audience(speed[-1]), 8)
        for t in SLOW:
            send(panel_view(t, r, d, True))
        for t in range(880, r["duration_ms"], 20):
            send(panel_view(t, r, d, False))
        send(panel_view(r["duration_ms"], r, d, False), 40)
    comparison(r)
    for j, key in enumerate(LENSES):
        clean(key, speed[-1]).save(OUT / (("after", "rear", "side")[j] + ".png"))
    clean("poker", 180).save(OUT / "before.png")
    panel_view(760, r, d, True).save(OUT / "preview.png")


if __name__ == "__main__":
    build()
