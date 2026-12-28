"""A4 vector artwork, true-size collar pair for a 142 mm long cylinder. System python3 + Cairo."""

import argparse
import math
from pathlib import Path

import cairo

ROOT = Path(__file__).resolve().parents[1]
POINTS = 72 / 25.4
INK = "19283a"
GREY = "465d6a"
TEAL = "006c66"
DARK = "2c2e31"
TINT = ("f02224", "19d734", "ef17e6", "17dfe8")
BANDS = ("1547f1", "ffe407")


def render(path, diameter=12.0, dense=False):
    bands = ("1125fa", "fa14f3", "fc1717", "14f225", "13ecec", "fbf710")
    rails = ("fc7d0a", "7c08fb", "7bfc0a", "0a7cfb")
    collars = (41, 128) if dense else (41, 139)
    length = 41 if dense else 30
    L = math.pi * diameter
    path.parent.mkdir(exist_ok=True, parents=True)
    pdf = cairo.PDFSurface(str(path), 210 * POINTS, 297 * POINTS)
    ctx = cairo.Context(pdf)
    ctx.scale(POINTS, POINTS)
    ctx.set_line_width(0.18)

    def tone(rgb):
        ctx.set_source_rgb(*[int(rgb[i : i + 2], 16) / 255 for i in (0, 2, 4)])

    def rect(x, y, w, h, color):
        tone(color)
        ctx.rectangle(x, y, w, h)
        ctx.fill()

    def seg(x, y, X, Y, ink=GREY, weight=0.18):
        tone(ink)
        ctx.set_line_width(weight)
        ctx.move_to(x, y)
        ctx.line_to(X, Y)
        ctx.stroke()

    def text(x, y, title, sz=3.4, ink=INK, bold=False, align="l"):
        ctx.select_font_face(
            "Noto Sans CJK SC",
            cairo.FONT_SLANT_NORMAL,
            cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL,
        )
        ctx.set_font_size(sz)
        _xoff, yoff, width, height, adv, _ = ctx.text_extents(title)
        left = x - {"l": 0, "r": 1, "c": 0.5}[align] * adv
        assert left >= 3 and left + width < 207, (title, left, width)
        ctx.move_to(left, y - yoff - height / 2)
        tone(ink)
        ctx.show_text(title)

    def ticks(x, y, w, h):
        for a, b in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
            p = x + (w if a > 0 else 0)
            q = y + (h if b > 0 else 0)
            seg(p + a * 0.8, q, p + a * 3.1, q, INK, 0.15)
            seg(p, q + b * 0.8, p, q + b * 3.1, INK, 0.15)

    def sticker(x, y, end):
        if dense:
            rect(x, y, length, L, DARK)
            for j, z in enumerate(([1, 18, 34], [1, 17, 34])[end]):
                rect(x + z, y, 6, L, bands[3 * end + j])
            for k, tint in enumerate(rails):
                for delta in ([8.5, 25.0], [8.0, 24.5])[end]:
                    rect(x + delta, y + L * (k + 0.5) / 4 - 0.92, 8.0, 1.84, tint)
            ticks(x, y, length, L)
            return
        rect(x, y, 30, L, DARK)
        rect(x + (1 if end == 0 else 23), y, 6, L, BANDS[end])
        for i, rgb in enumerate(TINT):
            rect(
                x + (11 if end == 0 else 1), y + L * (i + 0.5) / 4 - 0.92, 18, 1.84, rgb
            )
        ticks(x, y, 30, L)

    text(16, 15, "ASTRA HAND     /     WAVE 01", 3.4, TEAL, True)
    text(194, 15, "A4     ·     100%     ·     mm", 3.4, GREY, True, "r")
    text(16, 26, "六环转笔色标" if dense else "转笔视觉色标", 7, INK, True)
    text(
        194, 27, f"笔身直径 {diameter:g} mm    /    周长 {L:.2f} mm", 4, INK, True, "r"
    )
    seg(16, 35, 194, 35, "9baab3")
    text(16, 43, "贴装位置", 4.1, INK, True)
    text(194, 43, "参考轴长 142 mm    ·    蓝端朝左，黄端朝右", 3.3, GREY, False, "r")
    # The ruler and the two collar rectangles have the same X origin as the pen.
    y0 = 59
    rect(34, y0 - diameter / 2, 142, diameter, "dfe5e8")
    for end, x in enumerate(collars):
        if dense:
            rect(x, y0 - diameter / 2, length, diameter, DARK)
            for j, z in enumerate(([1, 18, 34], [1, 17, 34])[end]):
                rect(x + z, y0 - diameter / 2, 6, diameter, bands[3 * end + j])
            for delta in ([8.5, 25.0], [8.0, 24.5])[end]:
                rect(x + delta, y0 - 0.92, 8.0, 1.84, rails[0])
            continue
        rect(x, y0 - diameter / 2, 30, diameter, DARK)
        rect(x + (1 if end == 0 else 23), y0 - diameter / 2, 6, diameter, BANDS[end])
        rect(x + (11 if end == 0 else 1), y0 - 0.92, 18, 1.84, TINT[0])
    seg(105, 49, 105, 69, TEAL, 0.32)
    text(105, 74, "几何中点", 3.2, TEAL, True, "c")
    for x, v in ((45, "−60 mm"), (165, "+60 mm")):
        seg(x, 69, x, 71)
        text(x, 74, v, 3.3, GREY, True, "c")
    if dense:
        for x, label in [(62, "−43"), (78, "−27"), (132, "+27"), (148, "+43")]:
            seg(x, 69, x, 71)
            text(x, 74, label, 3.2, GREY, False, "c")
    text(
        105,
        82,
        "两张贴纸的内侧边缘距几何中点各 23 mm。黄端为加重端。"
        if dense
        else "两边内侧裁边距笔身几何中点各 34 mm，握持区留空。",
        3.45,
        GREY,
        False,
        "c",
    )
    seg(16, 89, 194, 89, "9baab3")
    text(16, 97, "裁切区", 4.1, INK, True)
    text(
        194,
        97,
        f"每张贴纸 {length} × {L:.2f} mm    ·    两套相同图案",
        3.35,
        GREY,
        False,
        "r",
    )
    for j, y in enumerate((106, 163)):
        for side, x in enumerate(collars):
            sticker(x, y, side)
        text(105, y + L / 2 - 5, ("第一套", "备用")[j], 4, TEAL, True, "c")
        text(
            105,
            y + L / 2 + 3,
            "蓝黄两环朝外" if dense else "两个色环朝外",
            3.35,
            GREY,
            False,
            "c",
        )
        text(105, y + L / 2 + 9, "同色纵纹对齐", 3.35, GREY, False, "c")
        text(24, y + L / 2, "蓝端", 3.7, INK, True, "c")
        text(186, y + L / 2, "黄端", 3.7, INK, True, "c")
    seg(16, 217, 194, 217, "9baab3")
    text(16, 226, "先核对比例，再裁切", 4.2, INK, True)
    text(
        16,
        237,
        "1    在 A4 哑光薄贴纸上彩印，按实际大小输出，关闭适应页面。下方刻度应为 50 mm。",
        3.42,
        GREY,
    )
    text(
        16,
        245,
        "2    测笔杆外径，沿四角裁切线剪下成对贴纸。按上图方向贴合，两端接缝落在同一侧。",
        3.42,
        GREY,
    )
    text(
        16,
        253,
        "3    贴好后复测质量、重心和握持间隙，在工作光照下检查颜色分离、反光和运动拖影。",
        3.42,
        GREY,
    )
    seg(16, 273, 66, 273, INK, 0.25)
    for x in range(51):
        length = 4.2 if x % 10 == 0 else 2.8 if x % 5 == 0 else 1.4
        seg(16 + x, 273, 16 + x, 273 - length, INK, 0.18)
        if x % 10 == 0:
            text(16 + x, 278, str(x), 2.8, INK, False, "c")
    text(
        194,
        273,
        "色环宽 6 mm   ·   纵纹 8 × 1.84 mm   ·   相邻纵纹 90°"
        if dense
        else "端环宽 6 mm    ·    纵纹 18 × 1.84 mm    ·    相邻纵纹 90°",
        3.15,
        GREY,
        False,
        "r",
    )
    pdf.show_page()
    pdf.finish()
    print(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--diameter", type=float, default=12.0)
    p.add_argument("--out", type=Path)
    p.add_argument("--dense", action="store_true")
    args = p.parse_args()
    if not 7 <= args.diameter <= 15:
        p.error("This A4 layout fits cylindrical pens 7–15 mm in diameter")
    path = (
        args.out
        or ROOT
        / "outputs"
        / "v3"
        / ("spin" if args.dense else "sight")
        / f"pen_{args.diameter:g}mm.pdf"
    )
    render(path, args.diameter, args.dense)
