"""Show how the wrist reads a card edge when the head looks away."""

import argparse
import json

import numpy as np
from lab_movie import BG, LIGHT, MINT, MUTED, RULE, encode, layout
from magic_model import OUT
from magic_movie import frame
from magic_rise_model import build
from PIL import Image
from wrist_rise import NAME
from wrist_sensor import Reader


def marked(rgb, record):
    crop = Image.fromarray(rgb)
    if record["accepted"]:
        side, _ = layout(crop)
        a, b = record["endpoints_px"]
        side.line((*a, *b), MINT, 3)
        for x, y in a, b:
            side.ellipse((x - 4, y - 4, x + 4, y + 4), MINT)
    return crop


def montage():
    info = json.loads((OUT / (NAME + ".json")).read_text())
    with np.load(OUT / (NAME + ".npz")) as z:
        canvas = Image.new("RGB", (1600, 963), BG)
        _draw, put = layout(canvas)
        put(40, 55, "开孔牌盒升牌", 38, LIGHT, "bold")
        put(335, 60, "腕部相机读牌底", 23, MINT)
        put(1560, 60, "T800   /   WAVE 01    +    RGB", 21, MUTED, "mono", "rm")
        for i, t in enumerate((2170, 3180)):
            readings = {h["ms"]: h for h in info["wrist"]}
            y = 115 + i * 422
            for j, key in enumerate(("wide", "close")):
                im = (
                    frame(NAME, key, t)
                    .crop((208, 0, 1392, 900))
                    .resize((484, 368), Image.Resampling.LANCZOS)
                )
                canvas.paste(im, (40 + 502 * j, y))
            image = marked(z[f"wrist_{t}"], readings[t])
            canvas.paste(
                image.crop((58, 32, 572, 400)).resize(
                    (514, 368), Image.Resampling.LANCZOS
                ),
                (1044, y),
            )
            put(40, y + 392, f"头部视野外  ·  {t / 1000:.2f} s", 22, MUTED)
            put(542, y + 392, f"露出量 {z['exposed_mm'][8 * t]:.2f} mm", 22, LIGHT)
            put(1044, y + 392, f"腕部估计 {readings[t]['height_mm']:.2f} mm", 22, MINT)
        canvas.save(OUT / "wristrise.png")


def dual(t, z, rgb, info):
    canvas = Image.new("RGB", (1600, 900), BG)
    draw, put = layout(canvas)
    put(40, 54, "读取牌底，调整回程", 38, LIGHT, "bold")
    put(1560, 56, f"{t / 1000:04.2f} s", 24, MUTED, "mono", "rm")
    im = frame(NAME, "close", t)
    canvas.paste(
        im.crop((261, 66, 1339, 831)).resize((858, 609), Image.Resampling.LANCZOS),
        (40, 109),
    )
    canvas.paste(Image.fromarray(rgb), (920, 109))
    put(922, 546, "腕部相机原图", 22, MUTED)
    put(1560, 546, "640 × 400", 20, MUTED, "mono", "rm")
    draw.line((920, 581, 1560, 581), RULE, 2)
    v = info["decision"]
    if t < 620:
        phase = "四指托住牌盒，拇指接触背孔"
    elif t < 2170:
        phase = "拇指推牌，牌底逐渐进入窗口"
    elif t < 2250:
        phase = "等待第二次读数"
    elif t < 2460:
        phase = f"两帧估计露出 {v['observed_mm']:.2f} mm"
    elif t < 3290:
        phase = f"夹持预载指令增加 {v['additional_preload_n']:.2f} N"
    else:
        phase = f"回程指令增加 {v['additional_travel_mm']:.2f} mm"
    put(922, 646, phase, 28, MINT, "bold")
    put(922, 704, "只用腕部图像调整手指指令", 21, MUTED)
    draw.line((40, 772, 1560, 772), RULE, 2)
    put(40, 831, "仿真复核", 22, MUTED)
    h = z[8 * t]
    put(196, 831, f"牌顶位于盒口{'上' if h > 0 else '下'}方 {abs(h):.2f} mm", 25, LIGHT)
    put(1559, 831, "牌长 88.9 mm     /     厚度 0.20 mm", 22, MUTED, "regular", "rm")
    return canvas


def movie():
    montage()
    info = json.loads((OUT / (NAME + ".json")).read_text())
    sensor = Reader(build(True, wrist=True, fric=0.4))
    try:
        with (
            np.load(OUT / (NAME + ".npz")) as z,
            encode(OUT / "wristrise.mp4", fps=25) as send,
        ):
            q, h = z["qpos"], z["exposed_mm"]
            for t in range(0, 4270, 40):
                rgb = sensor.read(q[t * 8])
                if f"wrist_{t}" in z:
                    np.testing.assert_array_equal(rgb, z[f"wrist_{t}"])
                send(dual(t, h, rgb, info), 12 if t in (0, 4240) else 1)
    finally:
        sensor.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stills", action="store_true")
    args = ap.parse_args()
    if args.stills:
        montage()
    else:
        movie()
