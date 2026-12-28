"""Continuous pick-up, toss, 45 degree reach and placement plus a matched side/head view."""

import argparse
import json

from chop_model import OUT
from chop_pickup_movie import frame
from lab_movie import BG, LIGHT, MINT, MUTED, RULE, encode, layout
from PIL import Image

KEY = "forward"
T = 17470


def poster(info):
    from chop_pose import report

    pose = report(T, KEY, render=not (OUT / f"{KEY}_left_{T}.png").exists())
    flank = frame("flank", T, KEY)
    side = frame("insidearm", T, KEY)
    flank.save(OUT / "forward_flank.png")
    side.save(OUT / "forward.png")
    head = Image.open(OUT / f"{KEY}_left_{T}.png")
    sheet = Image.new("RGB", (1600, 900), BG)
    draw, put = layout(sheet)
    put(48, 61, "筷尖向前，手腕留在后方", 41, LIGHT, "bold")
    put(
        1550,
        61,
        f"T800   /   WAVE 01     ·     {T / 1000:.2f} s",
        23,
        MUTED,
        "mono",
        "rm",
    )
    draw.line((50, 110, 1550, 110), RULE, 2)

    def paste(im, box, dest, size):
        sheet.paste(im.crop(box).resize(size, Image.Resampling.LANCZOS), dest)

    paste(flank, (478, 0, 1180, 900), (50, 144), (496, 636))
    paste(side, (380, 126, 1352, 842), (572, 144), (476, 351))
    paste(head, (300, 265, 1252, 967), (1074, 144), (476, 351))
    put(572, 542, "侧面", 27, LIGHT, "bold")
    put(1074, 542, "左眼原图局部", 27, LIGHT, "bold")
    a = info["reach"]["1300"]
    one, two = a["shaft_depression_deg"]
    for i, (x, key, val) in enumerate(
        [
            (572, "筷身俯角", f"{one:.1f}° / {two:.1f}°"),
            (1074, "光轴滚转", f"{pose['left_horizon_tilt_deg']:.1f}°"),
            (572, "掌心至筷尖前向距离", f"{min(a['tip_beyond_palm_x_mm']):.0f} mm"),
            (1074, "虎口仰角", f"{pose['palm_radial_up_deg']:.1f}°"),
            (572, "方块最大抬升", f"{info['transfer']['rise_mm']:.1f} mm"),
            (1074, "双目确认抬升", f"{info['confirmation']['rise_mm']:.1f} mm"),
        ]
    ):
        y = 606 + (i // 2) * 70
        put(x, y, key, 23, MUTED)
        put(x + 476, y, val, 26, MINT if i < 2 else LIGHT, "mono", "rm")
    draw.line((50, 808, 1550, 808), RULE, 2)
    put(
        50,
        849,
        "三个视角取自同一仿真时刻。抬升量来自后续动作，双目确认通过后才开始横移。",
        24,
        MUTED,
    )
    sheet.save(OUT / "forward_pose.png")


def movie(*, render=False, force=False, spp=30, poster_only=False):
    info = json.loads((OUT / (KEY + ".json")).read_text())
    stamps = range(0, round(info["duration_ms"]), 40)
    if render:
        from chop_render import prepare
        from stage_render import render as draw

        for k, t in [("insidearm", [T]), ("flank", [T]), ("reach", stamps)]:
            if k == "reach" and poster_only:
                continue
            name, _ = prepare(k, KEY)
            draw(name, t, spp=spp, force=force)
    poster(info)
    if not poster_only:
        with encode(OUT / "forward.mp4", fps=25) as send:
            for t in stamps:
                send(frame("reach", t, KEY))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--render", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--spp", type=int, default=30)
    p.add_argument("--poster-only", action="store_true")
    movie(**vars(p.parse_args()))
