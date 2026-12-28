"""Two ways to check a coin hidden under the fingers. Sensor inputs and audit views."""

import argparse

import numpy as np
from lab_movie import AMBER, BG, LIGHT, MINT, MUTED, PANEL, RULE, encode, layout
from magic_model import OUT
from magic_movie import frame, raw
from magic_render import assembly
from PIL import Image
from wrist_coin import locate, phase
from wrist_peek import PHOTOS
from wrist_sensor import Reader

PEEK = "peekdrop"
PALM = "palmdrop"


def scaled(img, wh):
    return img.resize(wh, Image.Resampling.LANCZOS)


def title(name, t=None, subtitle=None):
    img = Image.new("RGB", (1600, 900), BG)
    draw, put = layout(img)
    put(40, 56, name, 38, LIGHT, "bold")
    if t is not None:
        put(1557, 58, f"{t / 1000:.2f} s", 23, MUTED, "mono", "rm")
    if subtitle:
        put(1557, 56, subtitle, 24, MUTED, "regular", "rm")
    return img, draw, put


def peek_summary():
    img, d, put = title("让开视线，确认硬币", subtitle="腕部相机    /    640 × 400")
    with np.load(OUT / (PEEK + ".npz")) as src:
        delta = np.degrees(
            src["qpos"][3340 * 8, [43, 47]] - src["qpos"][3000 * 8, [43, 47]]
        )
        for i, t in enumerate((3000, 3340)):
            x = 40 + 770 * i
            rgb = src[f"wrist_{t}"]
            item = locate(rgb)
            assert phase(item) == ("palm" if i else "unknown")
            img.paste(scaled(Image.fromarray(rgb), (748, 468)), (x, 112))
            put(
                x,
                624,
                ("币缘被挡，位置未知", "轮廓恢复，两帧通过")[i],
                29,
                (AMBER, MINT)[i],
                "bold",
            )
            put(x + 748, 624, f"{t} ms", 22, MUTED, "mono", "rm")
    d.line((40, 693, 1558, 693), RULE, 2)
    put(40, 756, "手指指令", 23, MUTED)
    put(260, 756, "中指和无名指的掌指关节各放松 8°，其余指关节保持", 25, LIGHT)
    put(40, 828, "关节回读", 23, MUTED)
    put(
        260,
        828,
        f"第二次确认时分别回转 {abs(delta[0]):.2f}° 和 {abs(delta[1]):.2f}°",
        25,
        LIGHT,
    )
    put(1558, 828, "仿真记录", 21, MUTED, "regular", "rm")
    img.save(OUT / "peek.png")
    return img


def traces(img, t, ts, count, *, left=208, right=1560, top=623, width=57):
    d, put = layout(img)
    # Discrete optical interruptions. Use a step plot, never interpolate.
    ranges = ((1360, 1650), (2940, 3380))
    span = (right - left - 74) // 2
    for a, label in enumerate(("高位", "低位 · 指侧", "低位 · 腕侧")):
        k = (2, 1, 0)[a]
        y = top + a * width
        put(left - 30, y + width // 2 - 1, label, 21, MUTED, "regular", "rm")
        for w, (lo, hi) in enumerate(ranges):
            x = left + w * (span + 74)
            d.rectangle((x, y, x + span, y + width - 7), PANEL)

            def at(v, x=x, lo=lo, hi=hi):
                return x + round(span * (v - lo) / (hi - lo))

            for i, ms in enumerate(ts):
                if lo <= ms < min(t, hi):
                    v = count[i, k]
                    height = round(3 + v * (width - 17) / 5)
                    d.rectangle(
                        (
                            at(ms),
                            y + width - 10 - height,
                            at(min(ts[i + 1], hi, t)),
                            y + width - 10,
                        ),
                        (MINT if k != 2 else AMBER) if v else RULE,
                    )
            if lo <= t <= hi:
                d.line((at(t), y, at(t), y + width - 7), LIGHT, 3)
            if a == 2:
                put(x, y + width + 20, f"{lo} ms", 18, MUTED, "mono")
                put(x + span, y + width + 20, f"{hi} ms", 18, MUTED, "mono", "rm")


def optics_summary():
    img, d, put = title(
        "三路对射，读出落币过程", subtitle="光路几何仿真    /    无触觉输入"
    )
    mount = frame(PALM, "plate", 4340)
    mount.save(OUT / "palm_mount.png")
    img.paste(scaled(mount.crop((122, 16, 1190, 739)), (662, 448)), (40, 109))
    # Palm side view with the true optical heights above the 20 mm reference.
    d.rectangle((725, 109, 1559, 557), PANEL)
    put(762, 152, "侧视示意", 24, LIGHT, "bold")
    put(1527, 152, "法向放大", 20, MUTED, "regular", "rm")
    put(760, 236, "高位", 21, AMBER)
    put(760, 353, "近掌两路", 21, MINT)
    d.rounded_rectangle((959, 318, 1387, 386), radius=14, fill="#bd8b46")
    d.rounded_rectangle((865, 395, 1508, 433), radius=8, fill="#56718c")
    put(1194, 412, "掌面", 21, LIGHT, "regular", "mm")
    for x, y in [(1246, 235), (1246, 351), (1085, 353)]:
        color = AMBER if y == 235 else MINT
        d.ellipse((x - 10, y - 10, x + 10, y + 10), fill=color, outline=BG, width=3)
    d.line((869, 235, 1222, 235), AMBER, 2)
    d.line((871, 353, 1063, 353), MINT, 2)
    put(1520, 235, "透光", 22, LIGHT, "regular", "rm")
    put(1520, 353, "遮光", 22, LIGHT, "regular", "rm")
    put(760, 502, "先检测经过，再核对持续遮光 440 毫秒", 23, LIGHT)
    put(40, 599, "遮光量", 20, MUTED)
    put(209, 599, "落掌与回弹", 21, LIGHT)
    put(922, 599, "张掌前确认", 21, LIGHT)
    with np.load(OUT / "palmdrop.npz") as z:
        traces(img, 3380, z["beam_ms"], z["beam_counts"], top=635, width=60)
    img.save(OUT / "palm.png")
    return img


def scene(key, t, rgb, z):
    palm = key == PALM
    img, d, put = title(
        "02    掌面光束确认落币" if palm else "01    手指微调，恢复视线", t
    )
    outer = frame(key, "close", t)
    img.paste(scaled(outer, (864, 486)), (40, 106))
    img.paste(Image.fromarray(rgb), (920, 106))
    if (palm and t > 1160) or (not palm and t > 3340):
        desc = "腕部回放    /    未用于控制"
    else:
        if t in PHOTOS:
            desc = "腕部取样    /    控制输入"
            d.rectangle((919, 105, 1560, 506), outline=MINT, width=3)
        else:
            desc = "腕部回放    /    两次取样之间" if t > 1020 else "腕部回放"
    put(920, 551, desc, 22, MUTED)
    if palm:
        traces(img, t, z["beam_ms"], z["beam_counts"], top=630, width=54)
        put(40, 858, "色条越高，遮光越多", 21, MUTED)
        if t < 1160:
            note = "腕部相机先确认指尖有币"
        elif t < 1420:
            note = "此后只读三路遮光量"
        elif t < 1500:
            note = "硬币经过高位光束"
        elif t < 1660:
            note = "硬币在掌面回弹，等待稳定"
        elif t < 2940:
            note = "低位两路遮光，高位透光"
        elif t < 3380:
            note = "核对 440 毫秒的连续读数"
        elif t < 3420:
            note = "通过，等待指令生效"
        else:
            note = "右手张开，硬币留在掌心"
        put(1558, 858, note, 23, MINT, "bold", "rm")
    else:
        d.line((40, 632, 1558, 632), RULE, 2)
        if t < 1160:
            step, note = "指尖夹持", "确认拇指和食指之间的币缘"
        elif t < 1310:
            step, note = "左手掩护", "头部已看向别处"
        elif t < 1580:
            step, note = "松指落币", "硬币自由下落，右掌承接"
        elif t < 2940:
            step, note = "收拢手指", "中指和无名指逐渐挡住硬币"
        elif t < 3040:
            step, note = "轮廓不完整", "暂停亮币，等待新的观察角度"
        elif t < 3280:
            step, note = "让开视线", "只调节两个掌指关节，目标各回转 8°"
        elif t < 3340:
            step, note = "再次定位", "已读到币缘，等待下一帧复核"
        elif t < 3420:
            step, note = "两帧通过", "允许右手张开"
        else:
            step, note = "展示掌心", "硬币一直留在右手"
        put(40, 700, step, 32, LIGHT, "bold")
        put(40, 761, note, 23, MUTED)
        put(40, 849, "接近决策时慢放", 21, MUTED)
        put(920, 691, "腕部图像", 23, LIGHT)
        for j, ms in enumerate((2940, 3000, 3280, 3340)):
            x = 920 + 163 * j
            color = (AMBER if j < 2 else MINT) if ms <= t else MUTED
            d.rectangle((x, 730, x + 149, 736), fill=color if ms <= t else RULE)
            put(x, 772, f"{ms} ms", 20, color, "mono")
            put(x, 816, ("未知" if j < 2 else "掌内") if ms <= t else "等待", 21, color)
    return img


def run(stills=False):
    peek = peek_summary()
    optics = optics_summary()
    if stills:
        return
    with encode(OUT / "blind_views.mp4") as send:
        for key in (PEEK, PALM):
            raw(key)
            cam = Reader(assembly(key)[0])
            try:
                with np.load(OUT / (key + ".npz")) as z:
                    q = z["qpos"]
                    stride = round(0.001 / float(z["dt"]))
                    trace = (
                        {"beam_ms": z["beam_ms"], "beam_counts": z["beam_counts"]}
                        if key == PALM
                        else {}
                    )
                    for t in range(0, 4500, 20):
                        rgb = cam.read(q[t * stride])
                        if f"wrist_{t}" in z:
                            np.testing.assert_array_equal(z[f"wrist_{t}"], rgb)
                        slow = 1360 <= t <= 1660 if key == PALM else 2900 <= t <= 3480
                        canvas = scene(key, t, rgb, trace)
                        send(canvas, 8 if slow and key == PALM else 6 if slow else 1)
            finally:
                cam.close()
            send(optics if key == PALM else peek, 100 if key == PALM else 80)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stills", action="store_true")
    run(**vars(p.parse_args()))
