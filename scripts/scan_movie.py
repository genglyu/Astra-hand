"""Show the actual three monocular exposures and subsequent pick-and-place."""

import json

import numpy as np
from lab_movie import BG, LIGHT, MINT, MUTED, RULE, encode, layout
from magic_model import OUT
from magic_movie import frame, raw
from nail_scan import NAME
from nail_vision import LOOK
from PIL import Image


def overview():
    info = json.loads((OUT / (NAME + ".json")).read_text())
    scan = info["observations"]["scan"]
    xy = np.array(info["shift_mm"])
    dz = info["surface_mm"] + info["height_error_mm"]
    board = Image.new("RGB", (1600, 969), BG)
    draw, put = layout(board)
    put(40, 55, "单目测高", 38, LIGHT, "bold")
    put(237, 57, f"同一台腕部相机，横移 {scan['baseline_mm']:.1f} mm", 24, MINT)
    put(1559, 55, "T800     /     WAVE 01", 23, MUTED, "mono", "rm")
    with np.load(OUT / (NAME + ".npz")) as src:
        for i, t in enumerate(LOOK):
            x = 40 + 511 * i
            put(x, 126, ("左端", "途中", "右端")[i], 23, LIGHT)
            put(x + 494, 126, f"{t} ms", 21, MUTED, "mono", "rm")
            # The 370 ms external camera is sampled separately at 5 ms resolution.
            img = frame(NAME, "survey", t)
            board.paste(img.resize((495, 278), Image.Resampling.LANCZOS), (x, 155))
            rgb = Image.fromarray(src[f"wrist_{t}"])
            board.paste(rgb.resize((495, 309), Image.Resampling.LANCZOS), (x, 442))
    put(40, 800, "上排为外部视角，下排为控制器收到的三张腕部图像。", 24, MUTED)
    draw.line((40, 844, 1559, 844), RULE, 2)
    for x, label, value in (
        (40, "桌高变化", f"{info['surface_mm']:+.2f} mm"),
        (437, "估计变化", f"{dz:+.3f} mm"),
        (821, "初始水平偏移", f"{np.linalg.norm(xy):.1f} mm"),
        (1240, "放置误差", f"{info['placement_error_mm']:.2f} mm"),
    ):
        put(x, 902, label, 23, LIGHT)
        put(x + 154, 902, value, 24, MINT, "mono")
    board.save(OUT / "scan.png")


def trial():
    meta = json.loads((OUT / (NAME + ".json")).read_text())
    recorded = meta["observations"]
    stamps = [*LOOK] + [v["ms"] for k, v in recorded.items() if k.startswith("wrist_")]
    scan = recorded["scan"]
    height = meta["height_error_mm"] + meta["surface_mm"]
    with np.load(OUT / (NAME + ".npz")) as z, encode(OUT / "scan_views.mp4") as send:
        views = {t: Image.fromarray(z[f"wrist_{t}"]) for t in stamps}
        for t in range(0, 3820, 20):
            canvas = Image.new("RGB", (1600, 900), BG)
            draw, put = layout(canvas)
            put(40, 58, "主动观察，再捏起硬币", 39, LIGHT, "bold")
            put(1557, 58, f"{t * 0.001:.2f} s", 25, MUTED, "mono", "rm")
            canvas.paste(
                frame(NAME, "survey", t).resize((864, 486), Image.Resampling.LANCZOS),
                (40, 117),
            )
            available = [s for s in stamps if s <= t]
            if available:
                ms = max(available)
                canvas.paste(views[ms], (919, 117))
                put(919, 565, "最近一次腕部曝光", 22, MUTED)
                put(1558, 565, f"{ms} ms", 21, MINT, "mono", "rm")
            if t < 700:
                stage = "横移腕部"
                note = "同一枚硬币保持静止，依次采集三个视角"
            elif t < 1180:
                stage = "修正下探高度"
                note = f"估计桌面比预设高 {height:.3f} 毫米"
            elif t < 1500:
                stage = "指甲夹住币缘"
                note = "硬币还在桌上，暂时不能确认提起"
            elif t < 1970:
                stage = "抬起手腕"
                note = "比较硬币留在原位与跟随手指的两种投影"
            elif t < 2570:
                stage = "横移"
                note = "连续两次通过离桌检查"
            elif t < 3000:
                stage = "接近桌面"
                note = "沿用刚才估计的支撑高度"
            else:
                stage = "松开并撤手"
                note = "撤手后用完整轮廓复核落点"
            put(40, 681, stage, 32, LIGHT, "bold")
            put(40, 737, note, 23, MUTED)
            put(919, 657, "测高用的三次曝光", 23, LIGHT)
            for i, v in enumerate(LOOK):
                x = 919 + i * 219
                draw.rectangle((x, 695, x + 199, 702), MINT if v <= t else RULE)
                put(x, 738, f"{v} ms", 21, MINT if v <= t else MUTED, "mono")
            draw.line((40, 803, 1558, 803), RULE, 2)
            put(40, 850, "头部双目视野外    /    仅使用腕部 RGB 与关节编码器", 22, MINT)
            put(1558, 850, f"{scan['baseline_mm']:.1f} mm", 22, LIGHT, "mono", "rm")
            send(canvas)
        last = canvas.copy()
        last.paste(views[3820], (919, 117))
        pen, put = layout(last)
        pen.rectangle((919, 517, 1559, 602), fill=BG)
        put(919, 565, "末帧复核", 22, MUTED)
        put(1558, 565, "3820 ms", 21, MINT, "mono", "rm")
        pen.rectangle((1240, 0, 1599, 111), fill=BG)
        put(1558, 58, "3.82 s", 25, MUTED, "mono", "rm")
        last.paste(
            frame(NAME, "survey", 3820).resize((864, 486), Image.Resampling.LANCZOS),
            (40, 117),
        )
        send(last, 32)


if __name__ == "__main__":
    overview()
    raw(NAME, "survey")
    trial()
