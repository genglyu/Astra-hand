"""Show how changing three hand commands changes a low-friction transfer."""

import json
from functools import lru_cache

import mujoco as mj
import numpy as np
from chop_model import OUT, model
from chop_slip import MODES, MU, stamps
from chop_views import projection
from lab_movie import AMBER, BG, LIGHT, MINT, MUTED, PANEL, RULE, encode, layout
from PIL import Image
from stage_movie import clean
from t800_trial import HAND


@lru_cache
def read(name):
    with np.load(OUT / (name + ".npz")) as z:
        return (
            json.loads((OUT / (name + ".json")).read_text()),
            z["contact_force"][:, :2],
            z["max_shear_ratio"],
            z["clearance_mm"],
        )


def intro():
    with np.load(OUT / "steady.npz") as z:
        m = model(True, False, table=z["table"], target=z["center"])
        d = mj.MjData(m)
        d.qpos[:] = z["qpos"][2720]
        mj.mj_fwdPosition(m, d)
        points = projection("close", d.xanchor[HAND[[0, 3, 11]]])
    im = clean("t800_steady_close", 1360)
    dr, put = layout(im)
    put(53, 65, "夹起后，为什么还会滑落？", 40, LIGHT, "bold")
    put(
        55,
        130,
        f"方块 5.8 g     /     滑动摩擦系数 {MU:.2f}     /     1.360 s",
        22,
        MUTED,
    )
    put(55, 237, "移送阶段的三处调整", 26, MINT, "bold")
    notes = ("拇指根部屈伸", "拇指掌指关节侧摆", "中指近端指间关节屈伸")
    for k, (caption, amount) in enumerate(
        zip(notes, read("steady")[0]["trim_rad"], strict=True)
    ):
        y = 302 + 62 * k
        put(55, y, caption, 22, LIGHT)
        put(492, y, f"{amount:+.3f} rad", 23, MINT, "mono", "rm")
        dr.line((56, y + 30, 494, y + 30), fill=RULE, width=1)
    for k, ((x, y), (tx, ty)) in enumerate(
        zip(points, [(1160, 290), (1175, 605), (674, 306)], strict=True)
    ):
        sign = 1 if k < 2 else -1
        dr.line([(x, y), (tx - 51 * sign, ty), (tx, ty)], fill=BG, width=5)
        dr.line([(x, y), (tx - 51 * sign, ty), (tx, ty)], fill=MINT, width=2)
        dr.ellipse((x - 7, y - 7, x + 7, y + 7), fill=MINT, outline=BG, width=2)
        width = 235 if k == 1 else 174 if k == 0 else 164
        cx = tx + sign * width / 2
        dr.rounded_rectangle(
            (cx - width / 2, ty - 23, cx + width / 2, ty + 23), 8, fill=BG
        )
        put(
            cx,
            ty,
            ("拇指根部", "拇指掌指关节", "中指近端指间")[k],
            20,
            MINT,
            "bold",
            "mm",
        )
    dr.rectangle((0, 797, 1600, 900), fill=BG)
    put(
        54,
        846,
        "相同左眼图像、手臂目标和初始握姿    /    关节点为三维投影，部分被遮挡",
        23,
        LIGHT,
    )
    put(1547, 846, "MuJoCo    /    T800 Pro + Wave 01", 20, MUTED, "regular", "rm")
    return im


def meters(dr, put, x, f, ratio, c):
    y = 580
    dr.rounded_rectangle((x, y, x + 748, y + 207), 12, fill=PANEL)
    put(x + 34, y + 37, "筷子", 19, MUTED)
    put(x + 224, y + 37, "法向力", 19, MUTED, "regular", "rm")
    put(x + 302, y + 37, "接触点的切向力占 μN 的比例", 19, MUTED)
    dr.line((x + 28, y + 66, x + 717, y + 66), fill=RULE, width=1)
    for j, caption in enumerate(("下筷", "上筷")):
        cy = y + 103 + 63 * j
        put(x + 34, cy, caption, 22, LIGHT)
        put(x + 225, cy, f"{f[j] * 1000:.0f} mN", 23, LIGHT, "mono", "rm")
        bar = x + 302
        length = 296
        dr.rounded_rectangle((bar, cy - 6, bar + length, cy + 6), 5, fill=RULE)
        shown = ratio[j]
        if np.isfinite(shown):
            if shown > 0.005:
                dr.rounded_rectangle(
                    (bar, cy - 6, bar + round(length * min(1, shown)), cy + 6),
                    5,
                    fill=c,
                )
            label = f"{shown * 100:.1f}%"
        else:
            label = "—"
        put(x + 715, cy, label, 23, c, "mono" if label != "—" else "regular", "rm")


def compare(t, hold=False):
    im = Image.new("RGB", (1600, 900), BG)
    dr, put = layout(im)
    put(40, 51, "同样抬高，能否送到终点？", 32, LIGHT, "bold")
    put(584, 52, f"摩擦系数 {MU:.2f}    /    30 ms 统计窗口", 21, MUTED)
    rate = "暂停" if hold else "0.125×" if 1840 <= t < 2240 else "1.0×"
    put(1560, 52, f"{t:04d} ms    /    {rate}", 23, MINT, "regular", "rm")
    dr.line((40, 94, 1560, 94), fill=RULE, width=2)
    dr.line((40, 94, 40 + round(1520 * t / 4420), 94), fill=MINT, width=3)
    for i, name in enumerate(MODES):
        x = 40 + 772 * i
        _, force, util, h = read(name)
        color = (AMBER, MINT)[i]
        frame = clean("t800_" + name + "_transfer", t)
        im.paste(frame.resize((748, 421), Image.Resampling.LANCZOS), (x, 130))
        dr.rounded_rectangle((x + 18, 145, x + 219, 191), 8, fill=BG)
        put(x + 119, 168, ("去掉三处调整", "保留三处调整")[i], 21, color, "bold", "mm")
        dr.rounded_rectangle((x + 496, 145, x + 730, 191), 8, fill=BG)
        put(
            x + 613,
            168,
            f"净离桌  {max(0, h[2 * t]):.1f} mm",
            20,
            LIGHT,
            "regular",
            "mm",
        )
        window = slice(max(0, 2 * t - 30), 2 * t + 30)
        f = force[window].mean(0)
        # One max per shaft per step. Blank if fewer than half the samples
        # have an active contact in the window.
        ratio = np.median(util[window], axis=0)
        ratio[(force[window] > 0.001).mean(0) < 0.5] = np.nan
        meters(dr, put, x, f, ratio, color)
    left = read("slip")[0]
    right = read("steady")[0]
    if t < 1380:
        msg = "两边先用相同的握姿和手指指令夹起方块"
    elif t < 1840:
        msg = "右边开始微调拇指和中指，手臂目标轨迹保持一致"
    elif t < left["first_grip_interruption_ms"]:
        msg = "左边两侧都接近滑动摩擦上限，右边下筷的比值较低"
    elif t < 2050:
        msg = "左边在 1,964 ms 首次失去双侧夹持，随后还有短暂接触"
    elif t < left["contact_with_table_after_lift_ms"]:
        msg = "左边的方块正在下落，右边仍由两根筷子夹持"
    elif t < right["contact_with_table_after_lift_ms"]:
        msg = "左边已掉回桌上，右边继续移送"
    elif t < right["last_grip_ms"]:
        msg = "右边已经触桌，手指随后张开"
    else:
        msg = f"右边完成放置，落点误差 {right['goal_error_mm']:.2f} mm"
    put(42, 832, msg, 23, LIGHT, "bold")
    put(
        42,
        873,
        "法向力取均值。比例取各步有效接触点的最大值，再取窗口中位数。接触不足时显示横线。",
        18,
        MUTED,
    )
    put(1558, 870, "受力仅用于仿真分析", 19, MUTED, "regular", "rm")
    return im


def movie():
    with encode(OUT / "preload.mp4", fps=25) as send:
        send(intro(), 92)
        for t in stamps():
            t = int(t)
            send(compare(t), 2 if 1840 <= t < 2240 else 1)
            if t in (1930, 2110, 4400):
                send(compare(t, True), 44 if t == 1930 else 29)
    compare(1930, True).save(OUT / "preload.png")


if __name__ == "__main__":
    movie()
