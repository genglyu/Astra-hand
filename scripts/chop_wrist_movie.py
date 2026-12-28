"""Compare real head crops. The reference uses a different work azimuth."""

import json
from functools import lru_cache

import numpy as np
from chop_model import OUT
from chop_wrist_test import BASE, NAME, OLD
from lab_movie import AMBER, BG, LIGHT, MINT, MUTED, RULE, layout
from PIL import Image


@lru_cache
def comparison():
    info = json.loads((OUT / (BASE + ".json")).read_text())
    sheet = Image.new("RGB", (1600, 900), BG)
    draw, put = layout(sheet)
    put(50, 58, "合筷时，头部还能看到多少方块？", 41, LIGHT, "bold")
    put(1550, 58, "O2S   /   RGB     ·     1.25 s", 23, MUTED, "mono", "rm")
    draw.line((50, 108, 1550, 108), RULE, 2)
    with np.load(OUT / (BASE + ".npz")) as z:
        for j, (kind, title) in enumerate(
            [(OLD, "原握姿"), ("fixed", "虎口保持朝上"), (NAME, "接近时继续上翻")]
        ):
            x = 50 + 508 * j
            item = info[kind]["1250"]
            color = MINT if kind == NAME else AMBER if kind == OLD else LIGHT
            put(x, 163, title, 30, color, "bold")
            put(x + 482, 163, f"{item['angle_deg']:.1f}°", 28, color, "mono", "rm")
            for k, side in enumerate(["left", "right"]):
                pic = Image.fromarray(z[f"{kind}_1250_{side}"])
                if not k:
                    box = (132, 243, 472, 532)
                    sheet.paste(
                        pic.crop(box).resize((484, 411), Image.Resampling.LANCZOS),
                        (x, 214),
                    )
                put(x, 676 + 52 * k, ("左眼", "右眼")[k], 23, MUTED)
                put(
                    x + 483,
                    676 + 52 * k,
                    f"{item['visible_px'][k]:,} px",
                    28,
                    LIGHT,
                    "mono",
                    "rm",
                )
    draw.line((50, 780, 1550, 780), RULE, 2)
    put(
        50,
        832,
        "画面取自左眼。后两组的起始握姿、方块朝向和手臂方位相同，合筷时双眼可见像素合计增加 5.5%。",
        25,
        MUTED,
    )
    return sheet


def binocular(info):
    """The measured lift is a test of the estimate, never a control input."""
    pic = Image.new("RGB", (796, 597), BG)
    _dr, put = layout(pic)
    v = info["confirmation"]
    put(28, 48, "抬升确认", 32, LIGHT, "bold")
    put(768, 48, "O2S     04 / 04", 21, MUTED, "mono", "rm")
    with np.load(OUT / (NAME + ".npz")) as z:
        for j, side in enumerate(("left", "right")):
            src = Image.fromarray(z["lift_" + side])
            x = 8 + j * 398
            box = (164 - 60 * j, 214, 416 - 60 * j, 430)
            pic.paste(
                src.crop(box).resize((382, 328), Image.Resampling.LANCZOS), (x, 102)
            )
            put(
                x + 192,
                469,
                ["左眼", "右眼"][j] + f"    {v['visible_px'][j]:,} px",
                23,
                MUTED,
                "regular",
                "mm",
            )
    put(
        398,
        544,
        f"双目估计  +{v['rise_mm']:.1f} mm      允许横移",
        29,
        MINT,
        "bold",
        "mm",
    )
    return pic


if __name__ == "__main__":
    comparison().save(OUT / "wrist.png")
    binocular(json.loads((OUT / (NAME + ".json")).read_text())).save(OUT / "lift.png")
