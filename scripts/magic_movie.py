"""Continuous 50 Hz renderings and synchronized front and back views from MuJoCo."""

import argparse
import json

from lab_movie import BG, LIGHT, MINT, MUTED, RULE, encode, layout
from magic_model import OUT
from PIL import Image
from stage_movie import clean


def frame(key, view, t):
    return clean(f"t800_{key}_{view}", t)


def raw(key, view="close"):
    info = json.loads((OUT / (key + ".json")).read_text())
    stamps = range(0, round(info["time_s"] * 1000), 20)
    with encode(OUT / (key + ".mp4")) as send:
        for t in stamps:
            send(frame(key, view, t))


def side_by_side(t):
    canvas = Image.new("RGB", (1600, 900), BG)
    draw, put = layout(canvas)
    for i, (view, box) in enumerate(
        [("close", (322, 0, 1238, 900)), ("rear", (308, 0, 1224, 900))]
    ):
        im = frame("rise", view, t)
        canvas.paste(
            im.crop(box).resize((736, 723), Image.Resampling.LANCZOS),
            (42 + 780 * i, 130),
        )
    put(44, 65, "开孔牌盒升牌", 40, LIGHT, "bold")
    put(
        1558,
        67,
        f"T800   /   WAVE 01      {t * 0.001:04.2f} s",
        24,
        MUTED,
        "mono",
        "rm",
    )
    put(382, 70, "两侧同步", 25, MINT)
    draw.line((42, 112, 1558, 112), RULE, width=2)
    put(42, 877, "正面   /   四指托住牌盒", 21, MUTED)
    put(822, 877, "背面   /   拇指沿开孔推牌", 21, MUTED)
    put(1558, 877, "0.20 mm", 22, LIGHT, "mono", "rm")
    return canvas


def rise():
    raw("rise")
    info = json.loads((OUT / "rise.json").read_text())
    side_by_side(2170).save(OUT / "rise.png")
    with encode(OUT / "rise_both.mp4") as send:
        for t in range(0, round(info["time_s"] * 1000), 20):
            send(side_by_side(t))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", nargs="+")
    for k in p.parse_args().task:
        if k == "rise":
            rise()
        else:
            raw(k)
