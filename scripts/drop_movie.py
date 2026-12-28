"""Two views of a false transfer, with timing from physical contact logs."""

import argparse
import json

import numpy as np
from lab_movie import AMBER, BG, LIGHT, MINT, MUTED, PANEL, RULE, encode, layout
from magic_model import OUT
from magic_movie import frame, raw
from PIL import Image

AREA = (37, 42, 1563, 856)
HERO = "front"


def still(ms):
    return frame("drop", HERO, ms)


def montage():
    canvas = Image.new("RGB", (1600, 1010), BG)
    _draw, put = layout(canvas)
    put(40, 53, "法式落币", 40, LIGHT, "bold")
    put(252, 57, "双手假接", 25, MINT)
    put(1556, 57, "T800    /    WAVE 01      8 kHz", 23, MUTED, "mono", "rm")
    for i, (t, subtitle) in enumerate(
        [
            (0, "右手两指夹住币缘"),
            (1200, "左手遮挡，右手准备松指"),
            (3240, "左手翻开空掌"),
            (4380, "右手张开亮币"),
        ]
    ):
        x = 40 + i % 2 * 770
        y = 106 + i // 2 * 448
        pix = still(t)
        patch = pix.crop((0, 70, 1600, 870)).resize(
            (750, 375), Image.Resampling.LANCZOS
        )
        canvas.paste(patch, (x, y))
        put(x + 2, y + 403, subtitle, 24, LIGHT)
        put(x + 748, y + 403, f"{t * 0.001:04.2f} s", 22, MUTED, "mono", "rm")
    canvas.save(OUT / "drop.png")


def camera():
    info = json.loads((OUT / "drop.json").read_text())
    with np.load(OUT / "drop.npz") as z:
        canvas = Image.new("RGB", (1600, 975), BG)
        draw, put = layout(canvas)
        put(40, 52, "落币时，头部相机能看到什么", 38, LIGHT, "bold")
        put(1556, 56, "左眼 RGB   /   画面局部", 23, MINT, "regular", "rm")
        for i, (key, title, u, v) in enumerate(
            [
                ("pinch", "夹住硬币", 800, 600),
                ("crossing", "左手经过", 800, 600),
                ("ready", "松指前复查", 800, 600),
                ("transfer", "自由下落", 800, 640),
                ("landing", "硬币落掌", 800, 690),
                ("reveal", "张掌后确认", 800, 665),
            ]
        ):
            x = 40 + 512 * (i % 3)
            y = 112 + 385 * (i // 3)
            rgb = Image.fromarray(z[key])
            img = rgb.crop((u - 246, v - 143, u + 246, v + 143))
            canvas.paste(img, (x, y))
            read = info["rgb"][key]
            put(x + 2, y + 314, title, 23, LIGHT)
            put(x + 489, y + 314, f"{read['ms'] / 1000:.3f} s", 20, MUTED, "mono", "rm")
            ok = read["accepted"]
            label = (
                f"通过   /   位置误差 {read['audit_error_mm']:.2f} mm"
                if ok
                else "遮挡   /   不更新位置"
            )
            put(x + 2, y + 347, label, 20, MINT if ok else AMBER)
        draw.line((40, 884, 1558, 884), RULE, 2)
        put(40, 925, "只用图像和关节角确认币心。误差由仿真真值离线核对。", 23, MUTED)
        put(1558, 925, "Ø 28 mm    ·    7.5 g", 23, LIGHT, "mono", "rm")
        canvas.save(OUT / "drop_camera.png")


def experiment():
    info = json.loads((OUT / "drop.json").read_text())
    with np.load(OUT / "drop.npz") as z:
        xyz = z["qpos"][:, 58:61]
        dt = float(z["dt"])
        loads = z["loads"][:, 0].sum(1)
    a = info["last_contact_ms"]
    b = info["palm_contact_ms"]

    def draw_frame(t):
        canvas = Image.new("RGB", (1600, 900), BG)
        draw, put = layout(canvas)
        put(40, 52, "松指与落掌", 38, LIGHT, "bold")
        put(314, 55, "慢放  ×  0.25", 24, MINT)
        put(1560, 53, f"{t / 1000:.3f} s", 24, MUTED, "mono", "rm")
        j = round(t * 0.001 / dt)
        phase = (
            "两指夹持"
            if t < 1240
            else ("松指" if t <= a else ("腾空" if t < b else "落入掌中"))
        )
        canvas.paste(still(t).resize((1064, 599), Image.Resampling.LANCZOS), (40, 109))
        draw.rectangle((1128, 109, 1560, 707), fill=PANEL)
        put(1160, 161, phase, 32, MINT, "bold")
        put(1160, 223, "相对起手的高度下降", 21, MUTED)
        put(1160, 278, f"{(xyz[0, 2] - xyz[j, 2]) * 1.0e3:.1f} mm", 40, LIGHT, "mono")
        put(1160, 362, "右手对硬币的法向力之和", 21, MUTED)
        put(1160, 418, f"{loads[j]:.2f} N", 40, AMBER, "mono")
        draw.line((1160, 478, 1528, 478), RULE, 2)
        put(1160, 535, "左手与硬币的接触次数", 21, MUTED)
        put(1160, 591, "0", 40, LIGHT, "mono")
        put(1160, 659, "由两只手的碰撞体逐步记录", 20, MUTED)

        def arc(ms):
            return int(40 + (ms - 950.0) / (1680.0 - 950.0) * 1520.0)

        draw.rectangle((40, 765, 1560, 777), fill=RULE)
        draw.rectangle((arc(a), 765, arc(b), 777), fill=MINT)
        draw.line((arc(t), 746, arc(t), 797), LIGHT, 4)
        put(40, 828, "左手遮挡", 23, LIGHT)
        put(arc(a) - 13, 828, "右手松指", 23, LIGHT, "regular", "rm")
        put(arc(b) + 16, 828, "接住", 23, LIGHT)
        put(1560, 828, f"腾空 {info['free_ms']:.1f} ms", 23, MINT, "regular", "rm")
        return canvas

    with encode(OUT / "drop_slow.mp4", fps=25) as send:
        for t in range(950, 1681, 10):
            send(draw_frame(t), 12 if t in (950, 1680) else 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stills", action="store_true")
    ap.add_argument("--slow", action="store_true")
    args = ap.parse_args()
    if args.stills:
        montage()
        camera()
    elif args.slow:
        experiment()
    else:
        montage()
        camera()
        raw("drop", HERO)
        experiment()
