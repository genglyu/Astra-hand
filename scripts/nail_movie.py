"""Fingertip pickup clips, plus a synchronized audit with wrist RGB."""

import argparse
import json

import numpy as np
from lab_movie import AMBER, BG, LIGHT, MINT, MUTED, RULE, encode, layout
from magic_model import OUT
from magic_movie import frame, raw
from PIL import Image
from wrist_sensor import Reader

NAIL = "nailpick"
EDGE = "edgepick"


def stills():
    for name, view, t in [
        (NAIL, "tip", 740),
        (NAIL, "wide", 740),
        (EDGE, "tip", 2410),
        (EDGE, "wide", 2410),
    ]:
        frame(name, view, t).save(OUT / f"{name}_{view}.png")
    sheet = Image.new("RGB", (1600, 1004), BG)
    _line, put = layout(sheet)
    put(40, 53, "取一枚平放的硬币", 39, LIGHT, "bold")
    put(1558, 53, "T800    /    WAVE 01    +    RGB", 21, MINT, "mono", "rm")
    for i, (name, view, ts, heading, labels) in enumerate(
        (
            (
                NAIL,
                "action",
                (0, 740, 1260),
                "带指甲    沿直径对夹",
                ("腕部相机定位", "两侧扣住币缘", "确认离桌，再横移"),
            ),
            (
                EDGE,
                "front",
                (900, 1540, 3160),
                "无指甲    先拖到桌沿",
                ("拇指向外拖动", "松开拇指，重新观察", "食指托底，夹起硬币"),
            ),
        )
    ):
        y = 139 + 423 * i
        put(40, y, heading, 28, MINT, "bold")
        for j, (t, label) in enumerate(zip(ts, labels, strict=True)):
            x = 40 + j * 511
            sheet.paste(
                frame(name, view, t).resize((495, 278), Image.Resampling.LANCZOS),
                (x, y + 38),
            )
            put(x + 1, y + 350, label, 22, LIGHT)
            put(x + 494, y + 350, f"{t / 1000:.2f} s", 20, MUTED, "mono", "rm")
    put(
        40,
        966,
        "两种动作的手部接触点不同。全程由腕部单目观察，硬币位于头部双目画面外。",
        22,
        MUTED,
    )
    sheet.save(OUT / "pickups.png")
    data = json.loads((OUT / (EDGE + ".json")).read_text())
    xy = data["decision"]["pinch_xy_mm"]
    sheet = Image.new("RGB", (1600, 885), BG)
    _line, put = layout(sheet)
    put(40, 50, "先移开拇指，再判断悬出多少", 37, LIGHT, "bold")
    put(1557, 53, "腕部 RGB 原图与局部放大", 22, MINT, "regular", "rm")
    with np.load(OUT / (EDGE + ".npz")) as z:
        for i, (t, action, note) in enumerate(
            [
                (480, "下压之前", "辨认完整轮廓"),
                (910, "拖动过程中", "拇指挡住币缘，弃用"),
                (1550, "抬开拇指", "两次定位结果一致"),
            ]
        ):
            x = 40 + 511 * i
            photo = Image.fromarray(z["wrist_" + str(t)])
            sheet.paste(photo.resize((495, 309), Image.Resampling.LANCZOS), (x, 108))
            # The lower row enlarges the same pixels, without inpainting.
            sheet.paste(
                photo.crop((126, 120, 322, 228)).resize(
                    (495, 273), Image.Resampling.NEAREST
                ),
                (x, 424),
            )
            put(x, 736, action, 23, LIGHT, "bold")
            put(x + 494, 736, f"{t * 0.001:.2f} s", 21, MUTED, "mono", "rm")
            put(x, 782, note, 23, AMBER if i == 1 else MINT)
    put(
        40,
        846,
        f"估计币心距桌沿 {xy[0]:.2f} mm，约有 {14 - xy[0]:.2f} mm 伸出桌外。手臂在第二次测量后等待 140 ms 再调整。",
        23,
        LIGHT,
    )
    sheet.save(OUT / "pickup_camera.png")


def explain(name, t):
    if name == NAIL:
        if t < 460:
            return "腕部定位", "依据币缘轮廓调整两指落点"
        if t < 780:
            return "两侧夹紧", "指甲接触硬币的竖直侧边"
        if t < 1250:
            return "向上提起", "硬币跟随指尖上升"
        if t < 1850:
            return "确认离桌", "排除硬币仍在原处，允许横移"
        if t < 2280:
            return "放低手腕", "卸去夹力前接近桌面"
        return "松开并撤手", "最后一帧复查放置位置"
    if t < 510:
        return "从桌侧靠近", "拇指在上，其余手指从桌下经过"
    if t < 1250:
        return "拇指拖动", "币缘受遮挡，暂不更新位置"
    if t < 1510:
        return "松开并抬高拇指", "让腕部相机看清币缘"
    if t < 1690:
        return "连续两次观察", "根据币心到桌沿的距离调整落指点"
    if t < 2170:
        return "手指换位", "食指从桌下移到硬币下方"
    if t < 2520:
        return "上下夹紧", "拇指压在币面，食指托住底面"
    if t < 3930:
        return "提起后横移", "两指指腹持续接触"
    if t < 4400:
        return "沿桌边放回", "接近支撑面"
    return "松手", "手指退出，硬币留在桌上"


def movie():
    from nail_coin_model import model as nail
    from rim_coin_model import model as bare

    with encode(OUT / "pickup_views.mp4") as send:
        for name, view, model in [(NAIL, "action", nail), (EDGE, "front", bare)]:
            with np.load(OUT / (name + ".npz")) as z:
                q = z["qpos"]
                n = round(0.001 / float(z["dt"]))
                duration = (len(q) - 1) // n
                reader = Reader(model(True))
                try:
                    for t in range(0, duration, 20):
                        im = Image.new("RGB", (1600, 900), BG)
                        draw, put = layout(im)
                        put(
                            40,
                            64,
                            "带指甲  /  夹住币缘"
                            if name == NAIL
                            else "无指甲  /  利用桌沿",
                            39,
                            LIGHT,
                            "bold",
                        )
                        put(1558, 65, f"{t / 1000:.2f} s", 25, MUTED, "mono", "rm")
                        first = frame(name, view, t)
                        im.paste(
                            first.resize((896, 504), Image.Resampling.LANCZOS),
                            (40, 138),
                        )
                        image = reader.read(q[t * n])
                        if f"wrist_{t}" in z:
                            np.testing.assert_array_equal(z[f"wrist_{t}"], image)
                        im.paste(
                            Image.fromarray(image).resize(
                                (592, 370), Image.Resampling.LANCZOS
                            ),
                            (966, 138),
                        )
                        put(968, 553, "腕部 RGB", 24, MINT)
                        put(1557, 553, "640 × 400", 20, MUTED, "mono", "rm")
                        put(968, 606, "头部双目看不到这枚硬币", 22, MUTED)
                        caption, subtitle = explain(name, t)
                        put(41, 714, caption, 32, MINT, "bold")
                        put(41, 775, subtitle, 25, LIGHT)
                        put(
                            1558,
                            779,
                            "MUJOCO    /    T800   +   WAVE 01",
                            20,
                            MUTED,
                            "mono",
                            "rm",
                        )
                        draw.rectangle((42, 837, 1558, 843), RULE)
                        draw.rectangle(
                            (42, 837, 42 + round((t + 20) / duration * 1516), 843), MINT
                        )
                        send(im)
                finally:
                    reader.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stills", action="store_true")
    parser.add_argument("--panels", action="store_true")
    args = parser.parse_args()
    stills()
    if not args.stills:
        if not args.panels:
            raw(NAIL, "action")
            raw(EDGE, "front")
        movie()
