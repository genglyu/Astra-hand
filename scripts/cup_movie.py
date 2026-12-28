"""Public view of the cup trick and a separate synchronized camera explanation."""

import argparse
import json

import numpy as np
from lab_movie import BG, LIGHT, MINT, MUTED, layout
from magic_model import OUT
from magic_movie import frame, raw
from PIL import Image


def front(t):
    return frame("cups", "front", t)


def atlas():
    canvas = Image.new("RGB", (1600, 1075), BG)
    _draw, put = layout(canvas)
    put(40, 51, "杯与球", 38, LIGHT, "bold")
    put(218, 54, "夹杯、换位、提起", 23, MINT)
    put(1559, 54, "T800   /   WAVE 01", 22, MUTED, "mono", "rm")
    for i, (t, label) in enumerate(
        (
            (1520, "夹起空杯"),
            (2600, "将小球罩在两杯之间"),
            (3240, "张开手指，下移至下杯口"),
            (4200, "提起双杯，露出桌上的球"),
        )
    ):
        x, y = 40 + i % 2 * 771, 104 + i // 2 * 482
        canvas.paste(front(t).resize((748, 421), Image.Resampling.LANCZOS), (x, y))
        put(x + 2, y + 449, label, 23, LIGHT)
        put(x + 746, y + 449, f"{t * 0.001:.2f} s", 21, MUTED, "mono", "rm")
    canvas.save(OUT / "cups.png")


def sensors():
    tags = [
        ("lift", "夹住空杯"),
        ("approach", "两杯的轮廓相连"),
        ("cover", "球被两杯遮住"),
        ("regrip", "夹住下杯，内部未知"),
        ("reveal", "重新看到球"),
    ]
    meta = json.loads((OUT / "cups.json").read_text())
    canvas = Image.new("RGB", (1600, 923), BG)
    _draw, put = layout(canvas)
    put(40, 49, "腕部什么时候能看见球", 36, LIGHT, "bold")
    put(1558, 53, "头部定位    /    腕部复查", 23, MINT, "regular", "rm")
    with np.load(OUT / "cups.npz") as z:
        for i, (tag, label) in enumerate([("before", "头部定位两只杯子和球")] + tags):
            x, y = 40 + i % 3 * 511, 106 + i // 3 * 391
            h = meta["readings"][tag]
            if tag == "before":
                im = Image.fromarray(z[tag]).crop((536, 570, 1038, 882))
                t = 0
            else:
                im = Image.fromarray(z["wrist_" + tag])
                t = h["ms"]
            canvas.paste(im.resize((493, 308), Image.Resampling.LANCZOS), (x, y))
            put(x + 2, y + 338, label, 22, LIGHT)
            put(x + 492, y + 338, f"{t * 0.001:04.2f} s", 19, MUTED, "mono", "rm")
    put(40, 883, "遮挡期间不更新球的位置。重新看到红球，只能确认桌上有球。", 22, MUTED)
    canvas.save(OUT / "cups_camera.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stills", action="store_true")
    args = ap.parse_args()
    atlas()
    sensors()
    frame("cups", "wide", 4200).save(OUT / "cups_wide.png")
    if not args.stills:
        raw("cups", "front")
