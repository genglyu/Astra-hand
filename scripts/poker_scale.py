"""Orthographic model measurement. The hand and the two sample cards share one scale."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import json

import numpy as np
from lab_movie import AMBER, BG, LIGHT, MINT, MUTED, RULE, layout
from movie import font
from PIL import Image, ImageDraw
from poker import OUT, H, W
from snap import explicit, mj, model, points, verts


def measure(m, d):
    def cloud(body):
        return np.vstack(
            [
                points(d, j, verts(m, j))
                for j in range(m.ngeom)
                if m.geom_group[j] == 1 and m.geom_bodyid[j] == m.body(body).id
            ]
        )

    palm = cloud("right_hand_C_MC")
    high = cloud("right_middle_DP")[:, 2].max()
    lo, hi = palm[:, 1].min(), palm[:, 1].max()
    return {
        "palm_y_min_mm": float(lo),
        "palm_y_max_mm": float(hi),
        "palm_y_width_mm": float(hi - lo),
        "index_DP_y_width_mm": float(np.ptp(cloud("right_index_DP")[:, 1])),
        "tip_above_wrist_mm": float(high),
        "ratio": W / float(hi - lo),
        "area_ratio": 40 * 54 / (W * H),
    }


def render(m, d):
    side = 2300
    m.vis.global_.offwidth = m.vis.global_.offheight = side
    m.vis.global_.orthographic = 1
    m.vis.global_.fovy = 0.23
    m.vis.headlight.ambient[:] = 0.52
    cam = mj.MjvCamera()
    cam.lookat[:] = 0, 0.042, 0.102
    cam.distance = 0.65
    cam.azimuth = 180
    cam.elevation = 0
    opt = mj.MjvOption()
    opt.geomgroup[:] = [0, 1, 0, 0, 0, 0]
    with mj.Renderer(m, height=side, width=side) as rig:
        rig.update_scene(d, camera=cam, scene_option=opt)
        im = Image.fromarray(rig.render())
    mask = im.convert("L").point(lambda v: 255 if v > 0 else 0)
    _x, y, _u, v = mask.getbbox()
    assert abs((v - y) / 10 - 204.5) < 0.6
    im.putalpha(mask)
    return im


def card(w, h):
    a, b = round(w * 10), round(h * 10)
    base = Image.new("RGBA", (a, b))
    dr = ImageDraw.Draw(base)
    dr.rounded_rectangle((0, 0, a - 1, b - 1), radius=round(a * 0.054), fill="#faf5e6")
    x = np.arange(256) / 256.0 * 2 * np.pi
    xx = 16 * np.sin(x) ** 3
    yy = 13 * np.cos(x) - 5 * np.cos(2 * x) - 2 * np.cos(3 * x) - np.cos(4 * x) + 2
    ink = "#c3323e"

    def heart(cx, cy, r):
        dr.polygon(list(zip(cx + r * xx / 16, cy - r * yy / 16)), fill=ink)

    heart(a * 0.50, b * 0.5, a * 0.26)
    dr.text(
        (a * 0.112, b * 0.087),
        "A",
        font=font(int(a * 0.144), "bold"),
        fill=ink,
        anchor="mm",
    )
    heart(a * 0.112, b * 0.194, a * 0.061)
    rank = base.crop((0, 0, int(a * 0.2), int(b * 0.26))).rotate(180)
    base.alpha_composite(rank, (a - rank.width, b - rank.height))
    return base


def make():
    OUT.mkdir(exist_ok=True, parents=True)
    m = model()
    d = explicit(m, m.qpos0)
    geom = measure(m, d)
    (OUT / "scale.json").write_text(json.dumps(geom, indent=2) + "\n")
    im = Image.new("RGB", (1700, 990), BG)
    dr, put = layout(im)
    put(65, 64, "Wave 01  与扑克牌", 40, LIGHT, "bold")
    put(1630, 66, "同一比例    /    正交投影    /    毫米", 23, MUTED, "regular", "rm")
    dr.line((65, 116, 1635, 116), fill=RULE, width=2)
    px = 3.42

    def paste(obj, u, v):
        pic = obj.resize(
            (round(obj.width * 0.1 * px), round(obj.height * 0.1 * px)),
            Image.Resampling.LANCZOS,
        )
        im.paste(pic, (round(u - pic.width * 0.5), round(v - pic.height * 0.5)), pic)

    x0 = 487
    y0 = 509
    z0 = y0 + 102 * px
    paste(render(m, d), x0, y0)

    def span(x, x1, y, label, color=MINT):
        for a in [x, x1]:
            dr.line((a, y - 10, a, y + 10), fill=color, width=2)
        dr.line((x, y, x1, y), fill=color, width=2)
        put((x + x1) / 2, y + 34, label, 22, color, "bold", "mm")

    y1 = z0 - px * geom["tip_above_wrist_mm"]
    dr.line((130, y1, 130, z0), fill=MINT, width=2)
    for y in (y1, z0):
        dr.line((118, y, 203, y), fill=MINT, width=2)
    dr.rounded_rectangle((64, 465, 195, 543), 11, fill=BG)
    put(130, 482, f"{geom['tip_above_wrist_mm']:.1f}", 27, MINT, "mono", "mm")
    put(130, 523, "到中指尖", 19, MUTED, "regular", "mm")
    span(
        x0 + px * (geom["palm_y_min_mm"] - 42),
        x0 + px * (geom["palm_y_max_mm"] - 42),
        888,
        f"掌体宽  {geom['palm_y_width_mm']:.1f}",
    )
    dr.line((872, 155, 872, 930), fill=RULE, width=2)
    put(963, 201, "横向握牌", 28, LIGHT, "bold")
    put(963, 252, "长边相当于掌体宽度的 104.4%", 24, MINT, "regular")
    h = 533
    for u, w, g, pic, name, col in [
        (1136, W, H, card(H, W).rotate(-90, expand=True), "标准牌", MINT),
        (1490, 40, 54, card(40, 54), "旧版道具", AMBER),
    ]:
        paste(pic, u, h - 0.5 * g * px)
        put(u, 598, name, 26, LIGHT, "bold", "mm")
        put(u, 643, f"{w:.1f} × {g:.1f}", 23, col, "mono", "mm")
    dr.line((953, h + 1, 1592, h + 1), fill=RULE, width=2)
    dr.line((960, 735, 1602, 735), fill=RULE, width=2)
    put(963, 793, "旧版的牌面面积约为标准牌的 38%。", 24, LIGHT)
    put(963, 846, "掌体宽度取掌部网格的横向跨度，", 21, MUTED)
    put(963, 881, "不含外展的拇指。手指处于模型零位。", 21, MUTED)
    im.save(OUT / "scale.png")
    print(geom)


if __name__ == "__main__":
    make()
