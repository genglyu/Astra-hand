"""Measured views during the head diversion and the wrist RGB observations."""

import argparse
import json

import numpy as np
from lab_movie import AMBER, BG, LIGHT, MINT, MUTED, PANEL, RULE, encode, layout
from magic_model import OUT
from magic_movie import frame
from PIL import Image


def dataset(name="wristdrop"):
    return json.loads((OUT / (name + ".json")).read_text())


def atlas():
    info = dataset()
    errors = {x["ms"]: x["audit_mm"] for x in info["wrist"] if x["accepted"]}
    canvas = Image.new("RGB", (1600, 1110), BG)
    _draw, put = layout(canvas)
    put(38, 52, "头转向一侧，手腕继续看币", 37, LIGHT, "bold")
    put(1560, 56, "T800   /   WAVE 01    +    RGB", 22, MINT, "mono", "rm")
    put(39, 111, "机器人上身", 23, MUTED)
    put(913, 111, "腕部相机原图", 23, MUTED)
    put(1560, 111, "640 × 400", 21, MUTED, "mono", "rm")
    with np.load(OUT / "wristdrop.npz") as z:
        for i, (t, stage) in enumerate(
            [(1360, "左手遮挡，硬币正落向右掌"), (3120, "左掌亮空，硬币留在右掌")]
        ):
            y = 143 + i * 478
            main = frame("wristdrop", "body", t)
            canvas.paste(
                main.crop((0, 56, 1600, 844)).resize(
                    (854, 420), Image.Resampling.LANCZOS
                ),
                (38, y),
            )
            canvas.paste(
                Image.fromarray(z[f"wrist_{t}"]).resize(
                    (650, 406), Image.Resampling.LANCZOS
                ),
                (910, y + 7),
            )
            put(40, y + 448, stage, 23, LIGHT)
            put(890, y + 448, f"{t / 1000:.2f} s", 22, MUTED, "mono", "rm")
            put(913, y + 448, "腕部单目定位", 22, MINT)
            put(
                1558,
                y + 448,
                f"币心误差 {errors[t]:.2f} mm",
                22,
                LIGHT,
                "regular",
                "rm",
            )
    canvas.save(OUT / "wrist.png")


def photos():
    from magic_coin import model
    from magic_render import CACHE
    from wrist_sensor import Reader

    folder = CACHE / "wrist"
    folder.mkdir(exist_ok=True, parents=True)
    with np.load(OUT / "wristdrop.npz") as src:
        q = src["qpos"]
        sensor = Reader(model(True, wrist=True))
        try:
            for t in range(0, 4500, 40):
                p = folder / f"{t}.png"
                image = sensor.read(q[t * 8])
                if f"wrist_{t}" in src:
                    np.testing.assert_array_equal(image, src[f"wrist_{t}"])
                Image.fromarray(image).save(p, compress_level=2)
        finally:
            sensor.close()


def wrist_frame(t):
    from magic_render import CACHE

    with Image.open(CACHE / "wrist" / f"{t}.png") as f:
        return f.convert("RGB")


def side(t):
    canvas = Image.new("RGB", (1600, 900), BG)
    draw, put = layout(canvas)
    put(40, 55, "转头落币", 40, LIGHT, "bold")
    put(250, 57, "双眼离开操作区", 24, MINT)
    put(1560, 56, f"{t * 0.001:.2f} s", 25, MUTED, "mono", "rm")
    img = frame("wristdrop", "body", t)
    crop = img.crop((269, 0, 1396, 890)).resize((854, 674), Image.Resampling.LANCZOS)
    canvas.paste(crop, (40, 107))
    canvas.paste(wrist_frame(t), (920, 107))
    put(920, 550, "腕部单目", 23, MUTED)
    put(1560, 550, "640 × 400   RGB", 21, MUTED, "mono", "rm")
    draw.line((920, 590, 1560, 590), RULE, 2)
    if t < 1020:
        stage, desc = "右手捏住币缘", "拇指与食指对夹"
    elif t < 1240:
        stage, desc = "左手靠近", "腕部确认硬币还在两指之间"
    elif t < 1421:
        stage, desc = "松开指尖", "硬币落向右掌"
    elif t < 1700:
        stage, desc = "右手合拢", "等待硬币在掌中停稳"
    elif t < 2670:
        stage, desc = "左手假接", "硬币仍在右手"
    elif t < 3120:
        stage, desc = "左掌亮空", "右手保持合拢"
    elif t < 3420:
        stage, desc = "连续两帧确认在掌", "允许右手张开"
    else:
        stage, desc = "右手亮币", "动作结束"
    put(920, 655, stage, 35, LIGHT, "bold")
    put(920, 725, desc, 24, MUTED)
    put(42, 840, "T800    /    WAVE 01", 21, MUTED, "mono")
    draw.rectangle((920, 808, 1560, 816), RULE)

    def axis(ms):
        return round(920 + 640.0 * ms / 4500)

    draw.rectangle((axis(1080), 808, axis(3380), 816), MINT)
    draw.line((axis(t), 798, axis(t), 828), LIGHT, 4)
    put(920, 856, "绿色时段内，硬币在头部双目视野外", 22, MINT)
    return canvas


def trace_frame(t, src, info, measurements):
    canvas = Image.new("RGB", (1600, 900), BG)
    draw, put = layout(canvas)
    put(40, 55, "从指尖到掌心", 39, LIGHT, "bold")
    put(374, 59, "腕部相机慢放", 24, MINT)
    put(1558, 55, f"{t / 1000:.3f} s", 25, MUTED, "mono", "rm")
    canvas.paste(
        Image.fromarray(src[f"wrist_{t}"]).resize((982, 614), Image.Resampling.LANCZOS),
        (40, 119),
    )
    draw.rectangle((1048, 119, 1560, 732), PANEL)
    state = (
        "指尖夹持"
        if t < info["last_contact_ms"]
        else ("腾空" if t < info["palm_contact_ms"] else "落掌与回弹")
    )
    put(1080, 176, state, 32, LIGHT, "bold")
    put(1080, 261, "币心到掌面参考平面的距离", 21, MUTED)
    h = measurements[t]
    put(1080, 324, f"{h['center_mm'][0] - 20.0:.1f} mm", 38, MINT, "mono")
    draw.line((1080, 390, 1528, 390), RULE, 2)
    put(1080, 449, "单目定位误差", 22, MUTED)
    put(1080, 511, f"{h['audit_mm']:.2f} mm", 36, LIGHT, "mono")
    put(1080, 621, "先用 RGB 估计", 22, MUTED)
    put(1080, 665, "再用仿真记录核算误差", 22, MUTED)

    def axis(ms):
        return round(40 + 1520.0 * (ms - 1260.0) / 340.0)

    draw.rectangle((40, 778, 1560, 789), RULE)
    x0, x1 = (axis(info[k]) for k in ("last_contact_ms", "palm_contact_ms"))
    draw.rectangle((x0, 778, x1, 789), MINT)
    draw.line((axis(t), 759, axis(t), 807), LIGHT, 4)
    put(x0, 840, "松指", 22, LIGHT, "regular", "mm")
    put((x0 + x1) // 2, 840, f"{info['free_ms']:.1f} ms", 23, MINT, "mono", "mm")
    put(x1, 840, "首次碰掌", 22, LIGHT, "regular", "mm")
    put(1560, 840, "每帧间隔 10 ms", 21, MUTED, "regular", "rm")
    return canvas


def blackout():
    canvas = Image.new("RGB", (1600, 900), BG)
    draw, put = layout(canvas)
    put(42, 58, "腕部失去画面时，先不亮币", 38, LIGHT, "bold")
    put(1558, 60, "RGB   /   WAVE 01", 22, MUTED, "mono", "rm")
    x0, x1 = 324, 1530

    def x(t):
        return x0 + round((x1 - x0) * (t - 3000) / 825.0)

    for i, (key, desc) in enumerate(
        (("wristdrop", "正常画面"), ("delayed", "屏蔽九次读数"))
    ):
        y = 231 + i * 224
        info = dataset(key)
        put(42, y, desc, 28, LIGHT, "bold")
        events = [r for r in info["wrist"] if 3000 <= r["ms"] <= 3720]
        start = info["decisions"]["open_ms"]
        verified = info["decisions"]["verified_ms"]
        draw.line((x0, y, x1, y), RULE, 2)
        for h in events:
            xx = x(h["ms"])
            draw.ellipse(
                (xx - 9, y - 9, xx + 9, y + 9), fill=AMBER if h["masked"] else MINT
            )
        draw.line((x(start), y - 36, x(start), y + 43), LIGHT, 3)
        put(
            x(start),
            y - 66,
            f"{start * 0.001:.2f} s   张掌",
            24,
            LIGHT,
            "regular",
            "mm",
        )
        put(
            x(verified),
            y + 58,
            f"{verified * 0.001:.2f} s   两帧通过",
            22,
            MINT,
            "regular",
            "mm",
        )
    draw.line((40, 579, 1560, 579), RULE, 2)
    put(42, 646, "失去画面", 23, AMBER)
    put(241, 646, "握姿保持，等两次连续观测确认币心稳定", 24, LIGHT)
    put(42, 723, "画面恢复", 23, MINT)
    put(241, 723, "晚 280 毫秒亮币", 24, LIGHT)
    put(42, 798, "持续失联", 23, MUTED)
    put(241, 798, "本轮取消亮币，右手继续保持", 24, LIGHT)
    return canvas


def movie():
    atlas()
    frame("wristdrop", "plate", 4380).save(OUT / "wrist_mount.png")
    blackout().save(OUT / "wrist_delay.png")
    with encode(OUT / "wristdrop.mp4", fps=25) as send:
        for t in range(0, 4500, 40):
            send(frame("wristdrop", "body", t))
    info = dataset()
    measurements = {h["ms"]: h for h in info["wrist"]}
    with (
        np.load(OUT / "wristdrop.npz") as src,
        encode(OUT / "wrist.mp4", fps=25) as send,
    ):
        for t in range(0, 4500, 40):
            send(side(t), 9 if t == 4480 else 1)
        for t in range(1260, 1601, 10):
            send(trace_frame(t, src, info, measurements), 9 if t in (1260, 1600) else 3)
        send(blackout(), 78)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stills", action="store_true")
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()
    if args.stills:
        atlas()
    else:
        if args.refresh:
            photos()
        movie()
