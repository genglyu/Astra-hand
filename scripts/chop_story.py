"""A one-minute explanation from measured human shaft motion to blind transport.

The human panels use measured coordinates only. The simulation panels reuse
the published render frames, never interpolated hand or object poses.
"""

import json

import numpy as np
from chop_human import HOLD, compute, hold_fraction
from chop_model import OUT
from chop_movie import grip, primary
from chop_release_movie import NORMAL, frame
from chop_slip import MU, stamps
from chop_slip_movie import compare, intro
from lab_movie import AMBER, BG, LIGHT, MINT, MUTED, PANEL, RULE, encode, layout
from PIL import Image
from stage_movie import clean


def page(title, caption):
    im = Image.new("RGB", (1600, 900), BG)
    dr, put = layout(im)
    dr.rounded_rectangle((44, 41, 51, 85), 3, fill=MINT)
    put(77, 61, title, 38, LIGHT, "bold")
    put(1550, 64, caption, 22, MUTED, "regular", "rm")
    dr.line((44, 122, 1556, 122), fill=RULE, width=2)
    dr.line((44, 780, 1556, 780), fill=RULE, width=2)
    return im, dr, put


def human():
    lines = np.loadtxt(OUT / "human_lines.csv", delimiter=",", skiprows=1)
    a, b = compute(lines)[1:3]
    im, dr, put = page(
        "真人合筷时，哪根筷子动得多？", "真人演示    /    两帧相隔 0.20 秒"
    )
    for offset, stamp, label in ((44, a, "张开"), (532, b, "合拢")):
        dr.rounded_rectangle((offset, 165, offset + 462, 711), 14, fill=PANEL)
        put(offset + 27, 218, label, 26, LIGHT, "bold")
        put(offset + 435, 219, f"{stamp[0]:.2f} s", 23, MUTED, "mono", "rm")
        part = lines[(lines[:, 0] == stamp[0]) & (lines[:, 1] == 172), 2:]
        # Both scenes have the same square pixels, camera, and crop.
        x0, y0, scale = offset + 31, 330, 3.2
        for i in range(0, 121, 20):
            x = x0 + scale * i
            dr.line((x, y0 - 25, x, y0 + scale * 80), fill=RULE)
        for j in range(0, 81, 20):
            y = y0 + scale * j
            dr.line((x0, y, x0 + scale * 120, y), fill=RULE)
        for j, col in enumerate((AMBER, MINT)):
            rows, pixels = part[:, 0], part[:, j + 1]
            fit = np.polyfit(rows, pixels, 1)
            points = [
                (x0 + scale * np.polyval(fit, r), y0 + scale * (r - 210))
                for r in (rows.min(), rows.max())
            ]
            dr.line(points, fill=col, width=10)
            for r, p in zip(rows[::3], pixels[::3], strict=True):
                x = x0 + p * scale
                y = y0 + (r - 210) * scale
                dr.ellipse((x - 2, y - 2, x + 2, y + 2), fill=BG)
            put(
                offset + 29 + 211 * j,
                655,
                f"{('上筷', '下筷')[j]}  {abs(stamp[j + 2]):.2f}°",
                22,
                col,
                "bold",
            )
    put(1061, 226, "投影角变化量", 25, MUTED)
    for j, col in enumerate((AMBER, MINT)):
        y = 341 + j * 143
        put(1062, y, ("上筷", "下筷")[j], 30, col, "bold")
        put(1530, y, f"{abs(a[j + 2] - b[j + 2]):.2f}°", 63, col, "mono", "rm")
    put(1061, 608, "先稳住下筷", 31, LIGHT, "bold")
    put(1061, 667, "让上筷负责大部分开合", 31, LIGHT, "bold")
    put(
        46,
        835,
        "图中是筷身中心的取样与拟合。屏幕投影只能说明相对运动，不能测出手指受力。",
        22,
        LIGHT,
    )
    put(1552, 836, "Bilibili    /    BV1rg41137AS", 19, MUTED, "mono", "rm")
    return im


def leverage():
    old, new = (
        json.loads((OUT / f"{name}_forces.json").read_text())
        for name in ("balanced", "tail")
    )
    assert old["reference_ms"] == new["reference_ms"] == 2150
    im, dr, put = page(
        "把握位移到离筷尾约三分之一处", "俯视示范与仿真    /    拇指在上筷的位置"
    )
    # The still illustrates the grip. Contact measurements use the 2.150 s solver sample.
    shot = clean("t800_tail_close", 2160).crop((298, 0, 1402, 888))
    im.paste(shot.resize((752, 605), Image.Resampling.LANCZOS), (801, 146))
    put(61, 197, "筷尾", 20, MUTED)
    put(733, 197, "筷尖", 20, MUTED, "regular", "rm")
    items = [
        ("真人画面投影", hold_fraction(HOLD), AMBER),
        ("调整前", old["thumb_fraction_from_tail"], MUTED),
        ("调整后", new["thumb_fraction_from_tail"], MINT),
    ]
    for i, (caption, ratio, color) in enumerate(items):
        y = 268 + 136 * i
        put(61, y, caption, 24, color, "bold")
        put(
            732,
            y,
            f"约 {ratio:.0%}" if i == 0 else f"{ratio:.2%}",
            26,
            color,
            "bold",
            "rm",
        )
        dr.rounded_rectangle((67, y + 41, 726, y + 51), 5, fill=RULE)
        x = 67 + round(ratio * 659)
        dr.rounded_rectangle((67, y + 41, x, y + 51), 5, fill=color)
        dr.ellipse((x - 12, y + 34, x + 12, y + 58), fill=color)
    put(61, 673, "两根筷子各向前送 24 mm", 29, LIGHT, "bold")
    put(61, 728, "力臂变长，重新求解手指预紧和合筷动作。", 22, MUTED)
    put(
        46,
        834,
        "同样的 0.10 N 横向力，力臂增加 24 mm，力矩就增加 2.4 N·mm。",
        22,
        LIGHT,
    )
    put(1552, 817, "真人    BV1Te4y1p7tN  /  146 s", 18, MUTED, "regular", "rm")
    put(
        1552,
        854,
        "仿真    2.150 s 承力中心  /  右图 2.160 s",
        18,
        MUTED,
        "regular",
        "rm",
    )
    return im


def arrow(dr, start, end, color):
    start, end = np.array(start), np.array(end)
    along = (end - start) / np.linalg.norm(end - start)
    across = np.array([-along[1], along[0]])
    base = end - 23 * along
    dr.line([tuple(start), tuple(base)], fill=color, width=7)
    dr.polygon(
        [tuple(end), tuple(base - 12 * across), tuple(base + 12 * across)], fill=color
    )


def balance():
    record = json.loads((OUT / "tail_forces.json").read_text())
    weight = record["weight_n"] * 1000
    im, dr, put = page(
        "5.8 克的方块，每侧至少要夹多紧？", "匀速竖直移送    /    两侧对称的理想估算"
    )
    dr.rounded_rectangle((44, 160, 770, 735), 15, fill=PANEL)
    # Free body of the cube. Each arrow originates on the appropriate body.
    dr.rounded_rectangle(
        (247, 280, 567, 600), 8, fill="#533123", outline="#ee8954", width=4
    )
    for x, side in ((247, 1), (567, -1)):
        arrow(dr, (x, 440), (x + side * 123, 440), AMBER)
        arrow(dr, (x, 440), (x, 302), MINT)
        dr.ellipse((x - 6, 434, x + 6, 446), fill=LIGHT)
        put(x - side * 78, 356, "摩擦力", 22, MINT, "bold", "mm")
        put(x + side * 67, 482, "N", 31, AMBER, "mono", "mm")
    dr.ellipse((401, 434, 413, 446), fill=LIGHT)
    arrow(dr, (407, 441), (407, 647), LIGHT)
    put(407, 685, f"重力  {weight:.1f} mN", 24, LIGHT, "bold", "mm")
    put(407, 220, "方块受力方向", 24, MUTED, "regular", "mm")
    put(863, 218, "每侧摩擦力的上限是 μN", 30, LIGHT, "bold")
    put(862, 319, "2 μ N  ≥  mg", 50, LIGHT, "mono")
    dr.line((863, 395, 1530, 395), fill=RULE, width=2)
    put(862, 447, "摩擦系数 μ", 21, MUTED)
    put(1530, 447, "每侧法向力下限", 21, MUTED, "regular", "rm")
    for i, mu in enumerate((record["mu"], MU)):
        y = 523 + i * 79
        put(864, y, f"{mu:.2f}", 33, LIGHT, "mono")
        put(
            1530,
            y,
            f"{weight / (2 * mu):.1f} mN",
            37,
            AMBER if i else LIGHT,
            "mono",
            "rm",
        )
    put(861, 700, "上抬加速时还需要额外的夹力。", 25, MINT, "bold")
    put(
        45,
        834,
        "真实接触会偏斜，两侧承重也会不同。接下来用低摩擦仿真检查滑落。",
        23,
        LIGHT,
    )
    put(1550, 835, "N 表示单侧法向力    /    箭头只示方向", 19, MUTED, "regular", "rm")
    return im


def transfer():
    stats = json.loads((OUT / "tail_test.json").read_text())["stats"]
    counts = [stats[k + "_slippery"] for k in ("untrimmed", "tail")]
    im = compare(4400, True)
    dr, put = layout(im)
    dr.rectangle((0, 559, 1600, 900), fill=BG)
    for j, row in enumerate(counts):
        x = 40 + 772 * j
        dr.rounded_rectangle((x, 575, x + 748, 761), 12, fill=PANEL)
        put(
            x + 38,
            622,
            f"质心升高超过 65 mm    {row['lift65']} / {row['total']}",
            22,
            MUTED,
        )
        put(x + 38, 705, "完成夹取和放置", 29, LIGHT, "bold")
        put(
            x + 707,
            699,
            f"{row['pose_passed']} / {row['total']}",
            49,
            (AMBER, MINT)[j],
            "mono",
            "rm",
        )
    put(
        43,
        825,
        "单次夹取试验    /    同一批位置与偏角，改变三个关节的目标",
        25,
        LIGHT,
        "bold",
    )
    put(
        43,
        868,
        "上方为一组示例。下方统计全部配对试验。接下来连续夹放同一方块四次。",
        20,
        MUTED,
    )
    return im


def summary():
    doc = json.loads((OUT / "cues.json").read_text())
    im, dr, put = page(
        "连续四趟，什么时候需要再夹紧？", "独立测试    /    随机位置、偏角和摩擦系数"
    )
    put(
        47,
        192,
        "前三趟保持相同。第四趟用同一初态和左眼照片，只改变手指的闭合幅度。",
        26,
        LIGHT,
        "bold",
    )
    put(47, 275, "第四趟的动作", 22, MUTED)
    put(1088, 275, "连续完成四趟", 22, MUTED, "regular", "rm")
    put(1515, 275, "额外收紧的组数", 22, MUTED, "regular", "rm")
    modes = (
        ("original", "保持校准动作", MUTED),
        ("both", "每组都额外收紧", LIGHT),
        ("yaw", "按相机测得的偏角决定", MINT),
        ("ring_1", "按无名指关节角决定", AMBER),
    )
    for i, (action, label, color) in enumerate(modes):
        y = 346 + 95 * i
        value = doc["stats"][action]
        put(49, y, label, 25, color, "bold")
        dr.rounded_rectangle((447, y - 10, 916, y + 10), 7, fill=RULE)
        dr.rounded_rectangle(
            (447, y - 10, 447 + round(469 * value["complete"] / doc["n"]), y + 10),
            7,
            fill=color,
        )
        put(1090, y, f"{value['complete']} / {doc['n']}", 30, color, "mono", "rm")
        put(1454, y, str(value["changed"]), 29, color, "mono", "rm")
    put(
        46,
        716,
        "两种信号的完成数只差一组。所有方案每趟都用左眼定位，没有触觉输入。",
        24,
        LIGHT,
        "bold",
    )
    put(46, 834, "μ 在 0.35 至 0.80 间随机取值，每组四趟保持不变。", 21, MUTED)
    put(
        1554,
        834,
        "MuJoCo    /    起始已持筷    /    刚性方块    /    尚未实机验证",
        20,
        MUTED,
        "regular",
        "rm",
    )
    return im


def movie():
    with encode(OUT / "story.mp4", fps=25) as send:
        for t in range(0, 2200, 40):
            send(primary(t))
        send(human(), 125)
        for t in range(640, 2760, 40):
            send(grip(t), 2 if t != 2160 else 55)
        send(leverage(), 125)
        send(balance(), 127)
        send(intro(), 80)
        for t in stamps():
            if t < 1360:
                continue
            t = int(t)
            send(compare(t), 2 if 1840 <= t < 2240 else 1)
            if t == 1930:
                send(compare(t, True), 30)
        send(transfer(), 78)
        for t in NORMAL:
            send(frame(t))
        send(summary(), 155)
    leverage().save(OUT / "story.png")


if __name__ == "__main__":
    movie()
