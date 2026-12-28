"""Same-scale side elevations of the five archived 00 runs before support withdrawal."""

from argparse import ArgumentParser
from pathlib import Path

from glove_bench_film import SCENES, TITLE, View
from glove_hold191 import LIFT, OUT
from glove_ledger import REPORT
from glove_shapes import OUTLINES
from hand_film import BG, LINE, MUTED, TEAL, TEXT, label, panel
from PIL import Image, ImageDraw

# Positions are typographic placements only. The width of every viewport
# at its focal plane is 1.20 pixels/mm. All support contacts stay visible.
CELLS = {
    "long191": (60, 170, 1190, 532, 0.122),
    "short92": (1270, 170, 590, 256, 0.043),
    "short193": (1270, 446, 590, 256, 0.028),
    "rear05": (60, 722, 890, 503, 0.009),
    "compact171": (970, 722, 890, 503, 0.083),
}


def compose(folder):
    image = Image.new("RGB", (1920, 1330), BG)
    draw = ImageDraw.Draw(image)
    label(
        image,
        (60, 47),
        "ASTRA HAND   /   STATIC LOADS    ·    MUJOCO",
        23,
        TEAL,
        mono=True,
    )
    label(image, (58, 106), "固定腕持握试验   /   五种实心配重件", 44, TEXT, "Bold")
    label(
        image, (1860, 48), "WAVE 01    /    UNIT 00", 22, MUTED, mono=True, anchor="rm"
    )
    label(
        image,
        (1860, 106),
        "原手通电    ·    支架开始下降前    ·    2.060 s",
        26,
        MUTED,
        anchor="rm",
    )
    for name, mass, *_ in SCENES:
        x, y, w, h, z = CELLS[name]
        small = w < 600
        rw, rh = (363, h - 18) if small else (w - 20, h - 90)
        view = View(folder, name, mass, "stock", rw, rh)
        try:
            view.studio.view(
                eye=(-1, 0, 0),
                up=(0, 1, 0),
                aim=(0.047, 0.015 if small else 0.013, 0.078 + z),
                span=rh / 1200,
                distance=6.0,
            )
            view.studio.d.mocap_pos[0, 1] = -0.072
            picture = view.studio.frame(view.q[LIFT])
        finally:
            view.close()
        panel(image, (x, y), w, h)
        image.paste(picture, (x + w - rw - 10, y + h - rh - 9))
        if small:
            label(image, (x + 24, y + 57), TITLE[name], 29, TEXT, "Bold")
            label(
                image, (x + 24, y + 125), f"{mass * 0.001:.2f} kg", 32, TEAL, mono=True
            )
            label(
                image,
                (x + 24, y + 187),
                f"{OUTLINES[name].length} mm",
                25,
                MUTED,
                mono=True,
            )
        else:
            label(image, (x + 26, y + 42), TITLE[name], 30, TEXT, "Bold")
            label(
                image,
                (x + w - 25, y + 42),
                f"{mass * 0.001:.2f} kg    /    {OUTLINES[name].length} mm",
                27,
                TEAL,
                anchor="rm",
                mono=True,
            )
    label(
        image,
        (60, 1276),
        "相同侧视比例    ·    统一测试握柄    ·    外形、配重与惯量为近似值    ·    灰蓝色支架随后下降",
        24,
        MUTED,
    )
    draw.line((1550, 1277, 1670, 1277), fill=TEAL, width=4)
    for u in (1550, 1670):
        draw.line((u, 1267, u, 1287), fill=TEAL, width=3)
    label(image, (1690, 1277), "100 mm", 23, TEXT, mono=True)
    draw.line((60, 1246, 1860, 1246), fill=LINE, width=1)
    return image


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=OUT / "reference")
    p.add_argument("--out", type=Path, default=REPORT.parent / "silhouettes.png")
    args = p.parse_args()
    compose(args.folder).save(args.out)
