"""Matched rollouts with measured stick forces near loss of contact."""

import json
from functools import lru_cache

import numpy as np
from chop_model import OUT
from chop_turn import MODES, PHOTO, stamps
from lab_movie import AMBER, BG, LIGHT, MINT, MUTED, PANEL, RULE, encode, layout
from PIL import Image
from stage_movie import clean

TICKS = np.arange(1200, 1681, 10)


@lru_cache
def trace(k):
    r = json.loads((OUT / (k + ".json")).read_text())
    with np.load(OUT / (k + ".npz")) as z:
        f = z["vertical_n"].sum(1) * 1000
        h = z["clearance_mm"]
        uv = z["uv"]
        outline = z["outline"]
    smooth = np.array(
        [f[max(i - 10, 0) : min(i + 10, len(f))].mean() for i in range(0, len(f), 20)]
    )
    return r, h, smooth, uv, outline


def intro():
    r, _, _, uv, outline = trace("align")
    im = Image.new("RGB", (1600, 900), BG)
    dr, put = layout(im)
    put(48, 65, "方块转了 8°，筷子怎样跟上？", 39, LIGHT, "bold")
    put(1550, 65, "T800 Pro     /     Wave 01", 23, MUTED, "regular", "rm")
    dr.line((50, 121, 1550, 121), fill=RULE, width=2)
    photo = Image.open(PHOTO).convert("RGB")
    field = (485, 420, 1225, 1100)
    im.paste(photo.crop(field), (50, 153))
    cx, cy = np.rint(uv).astype(int)
    box = (cx - 49, cy - 49, cx + 49, cy + 49)
    dr.rectangle(
        (
            cx - 49 - field[0] + 50,
            cy - 49 - field[1] + 153,
            cx + 49 - field[0] + 50,
            cy + 49 - field[1] + 153,
        ),
        outline=MINT,
        width=3,
    )
    dr.rounded_rectangle((74, 176, 353, 224), 8, fill=BG)
    put(94, 199, "头部左眼    /    0 ms 裁剪", 20, LIGHT, "bold")
    x, y = 847, 153
    im.paste(photo.crop(box).resize((392, 392), Image.Resampling.NEAREST), (x, y))
    path = [tuple(p) for p in (outline - np.array(box[:2])) * 4 + [x, y]]
    dr.line(path + [path[0]], fill=MINT, width=3, joint="curve")
    xx, yy = (uv - box[:2]) * 4 + [x, y]
    dr.ellipse((xx - 5, yy - 5, xx + 5, yy + 5), fill=LIGHT)
    put(1285, 221, "轮廓拟合", 23, MUTED)
    put(1285, 275, f"{r['yaw_estimate_deg']:.2f}°", 36, MINT, "bold")
    put(1285, 389, "中心估计误差", 23, MUTED)
    put(1285, 443, f"{r['position_estimate_error_mm']:.3f} mm", 30, LIGHT, "bold")
    put(847, 625, "相同的图像、起点和手指指令", 28, LIGHT, "bold")
    for i, (k, c) in enumerate(
        [("左侧只调整机械臂的位置", AMBER), ("右侧同时调整位置和朝向", MINT)]
    ):
        yy = 713 + i * 65
        dr.ellipse((848, yy - 6, 860, yy + 6), fill=c)
        put(883, yy, k, 25, c)
    return im


def plot(dr, put, x, y, f, t, tone, weight):
    left = x + 324
    right = x + 720

    def pos(time, value):
        return (
            round(left + (right - left) * (time - TICKS[0]) / (TICKS[-1] - TICKS[0])),
            round(y + 142 - value * 1.36),
        )

    dr.line((left, y + 142, right, y + 142), fill=RULE, width=2)
    pts = [pos(stamp, v) for stamp, v in zip(TICKS, f[TICKS // 10], strict=True)]
    dr.line(pts, fill="#526676", width=3)
    for u in range(left, right, 12):
        y0 = pos(0, weight)[1]
        dr.line((u, y0, u + 6, y0), fill=LIGHT, width=1)
    now = np.searchsorted(TICKS, t, side="right")
    if now > 1:
        dr.line(pts[:now], fill=tone, width=3)
    if TICKS[0] <= t <= TICKS[-1]:
        u, v = pts[now - 1]
        dr.line((u, y + 21, u, y + 144), fill=LIGHT, width=1)
        dr.ellipse((u - 5, v - 5, u + 5, v + 5), fill=tone, outline=BG)
    put(left, y + 167, "1.20 s", 16, MUTED, "mono")
    put(right, y + 167, "1.68 s", 16, MUTED, "mono", "rm")


def side_by_side(t, hold=False):
    im = Image.new("RGB", (1600, 900), BG)
    dr, put = layout(im)
    put(40, 49, "筷尖怎样托住方块", 33, LIGHT, "bold")
    put(437, 49, "两根筷子的竖直合力    /    向上为正    /    10 ms 均值", 21, MUTED)
    rate = "暂停" if hold else "0.125×" if 1200 <= t < 1680 else "1.0×"
    put(1558, 49, f"{t:04d} ms    /    {rate}", 24, MINT, "regular", "rm")
    dr.line((40, 90, 1560, 90), fill=RULE, width=2)
    dr.line((40, 90, 40 + round(1520 * t / 4420), 90), fill=MINT, width=3)
    for i, k in enumerate(MODES):
        x = 40 + 772 * i
        r, h, f, _, _ = trace(k)
        c = (AMBER, MINT)[i]
        weight = abs(r["gravity"][2]) * r["cube_mass_g"]
        shot = clean("t800_" + k + "_pinch", t)
        im.paste(
            shot.crop((214, 0, 1550, 900)).resize((748, 504), Image.Resampling.LANCZOS),
            (x, 108),
        )
        text = "只调位置" if i == 0 else f"同时转向 {r['yaw_command_deg']:.2f}°"
        dr.rounded_rectangle(
            (x + 18, 127, x + (148 if i == 0 else 252), 177), 8, fill=BG
        )
        put(x + 37, 152, text, 22, c, "bold")
        y = 622
        dr.rounded_rectangle((x, y, x + 748, y + 190), 12, fill=PANEL)
        put(x + 23, y + 28, "筷子竖直合力", 18, MUTED)
        put(x + 23, y + 69, f"{f[t // 10]:+.1f} mN", 27, c, "bold")
        put(x + 23, y + 109, "最低点离桌", 18, MUTED)
        put(x + 23, y + 149, f"{max(h[2 * t], 0.0):.2f} mm", 26, LIGHT, "bold")
        dr.line((x + 289, y + 17, x + 289, y + 173), fill=RULE, width=2)
        plot(dr, put, x, y, f, t, c, weight)
    if t < 1300:
        note = "只改变右臂朝向及相应的掌部位置"
    elif t < 1420:
        note = "手臂开始抬起，桌面仍可能承担一部分重量"
    elif t < 1540:
        note = "左侧接触力波动，右侧竖直合力已超过重力"
    elif t < 3320:
        note = "左侧已滑脱，右侧持续夹持"
    elif t < 3680:
        note = "右侧方块落到桌面"
    else:
        note = f"右侧移送完成，落点误差 {r['goal_error_mm']:.2f} mm"
    put(40, 854, note, 22, LIGHT, "bold")
    put(
        1558,
        854,
        f"虚线为方块重力 {weight:.1f} mN    /    受力仅用于仿真分析",
        19,
        MUTED,
        "regular",
        "rm",
    )
    return im


def movie():
    with encode(OUT / "turn.mp4", fps=25) as send:
        send(intro(), 56)
        for t in stamps():
            t = int(t)
            send(side_by_side(t), 2 if 1200 <= t < 1680 else 1)
            if t in (1440, 1680, 4400):
                send(side_by_side(t, True), 27)
    side_by_side(1680, True).save(OUT / "turn.png")


if __name__ == "__main__":
    movie()
