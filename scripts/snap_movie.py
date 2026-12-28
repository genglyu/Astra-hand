"""One continuous audience shot, then a synchronized slow replay and contact trace."""

import json

import numpy as np
from lab_movie import AMBER, BG, LIGHT, MINT, MUTED, PANEL, RULE, encode, layout
from PIL import Image
from snap import OUT
from stage_movie import clean, panel

RED = "#ff9994"
SKY = "#a8d2ff"
DIGITS = ("掌心", "拇指", "食指", "中指", "无名指", "小指")
SLOW = range(120, 830, 5)


def take(t):
    im = clean("snap", t)
    panel(im, 1138, 41, 1552, 157)
    dr, put = layout(im)
    dr.rounded_rectangle((1165, 64, 1171, 134), 3, fill=MINT)
    put(1190, 78, "Snap Change", 34, LIGHT, "bold")
    put(1191, 123, "WAVE 01   /   MUJOCO", 18, MUTED, "mono")
    put(1521, 78, "1×", 24, MINT, "mono", "rm")
    put(1521, 120, "原速", 18, MINT, "regular", "rm")
    return im


def analysis(d, r, t):
    a, b = r["index_last_red_ms"], r["index_first_black_ms"]
    speed = round(0.001 / float(d["step_s"]))
    im = Image.new("RGB", (1600, 900), BG)
    dr, put = layout(im)
    dr.rounded_rectangle((42, 40, 49, 87), 3, fill=MINT)
    put(70, 60, "Snap Change", 36, LIGHT, "bold")
    put(330, 63, "双视角慢放", 25, MUTED)
    put(1558, 62, f"{t:03d} ms    /    0.25×", 22, AMBER, "mono", "rm")
    dr.line((42, 112, 1558, 112), fill=RULE, width=2)
    for j, (key, label, color, rank) in enumerate(
        [("snap", "观众视角", RED, "红桃 A"), ("snap_rear", "手后视角", SKY, "黑桃 7")]
    ):
        left = 42 + j * 774
        put(left, 153, label, 24, LIGHT, "bold")
        put(
            left + 740,
            153,
            "固定机位" if not j else "同一时刻",
            19,
            MUTED,
            "regular",
            "rm",
        )
        im.paste(
            clean(key, t).resize((742, 418), Image.Resampling.LANCZOS), (left, 189)
        )
        dr.rounded_rectangle((left, 627, left + 742, 704), 14, fill=PANEL)
        put(left + 25, 664, rank, 25, color, "bold")
        put(left + 145, 664, "接触", 20, MUTED)
        step = t * speed
        force = d["normal_n"][step - 5 * speed : step, j, :6].max(0)
        fingers = (
            " · ".join(name for name, active in zip(DIGITS, force > 0.005) if active)
            or "无手指接触"
        )
        put(left + 716, 664, fingers, 23, LIGHT, "bold", "rm")
    rail = 788
    p0 = 42
    p1 = 1558

    def x(t):
        return round(p0 + (p1 - p0) * (t - SLOW[0]) / (SLOW[-1] - SLOW[0]))

    put(42, 746, "食指接触", 20, MUTED)
    put(180, 746, f"离开红桃 A 到夹住黑桃 7   {b - a:.1f} ms", 20, LIGHT, "bold")
    put(1290, 746, "旧牌相对深度", 20, MUTED, "regular", "rm")
    put(1558, 746, f"{d['behind_mm'][t * speed]:+6.1f} mm", 23, MINT, "mono", "rm")
    trace = d["normal_n"][:, 0:2, 2] > 0.005
    dr.line((p0, rail, p1, rail), fill=RULE, width=6)
    for j, col in enumerate([RED, SKY]):
        marks = np.where(
            np.diff(
                np.r_[0, trace[SLOW[0] * speed : SLOW[-1] * speed, j], 0].astype(int)
            )
        )[0]
        for m, n in marks.reshape(-1, 2):
            dr.line(
                (x(SLOW[0] + m / speed), rail, x(SLOW[0] + n / speed), rail),
                fill=col,
                width=6,
            )
    for z, col, anchor, offset in [(a, RED, "rm", -5), (b, SKY, "lm", 5)]:
        dr.line((x(z), rail + 8, x(z), rail + 23), fill=col, width=2)
        put(x(z) + offset, 839, f"{z:.1f} ms", 19, col, "mono", anchor)
    dr.ellipse(
        (x(t) - 9, rail - 9, x(t) + 9, rail + 9), fill=LIGHT, outline=BG, width=2
    )
    put(1558, 840, "接触标签取最近 5 ms，阈值 5 mN", 18, MUTED, "regular", "rm")
    return im


def build():
    with np.load(OUT / "snap.npz") as src:
        d = dict(src)
    r = json.loads((OUT / "snap.json").read_text())
    if not r["passed"]:
        raise ValueError("Invalid transfer")
    speed = range(0, r["duration_ms"], 20)
    with encode(OUT / "audience.mp4") as send:
        for t in speed:
            send(clean("snap", t))
    with encode(OUT / "snap.mp4") as send:
        send(take(0), 22)
        for t in speed:
            send(take(t))
        send(take(speed[-1]), 13)
        for t in SLOW:
            send(analysis(d, r, t))
        send(analysis(d, r, SLOW[-1]), 30)
    analysis(d, r, 380).save(OUT / "preview.png")
    clean("snap", 180).save(OUT / "before.png")
    clean("snap", 1700).save(OUT / "after.png")


if __name__ == "__main__":
    build()
