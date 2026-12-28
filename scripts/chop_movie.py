"""Compose the measured T800 chopstick pick. Every shot shares the saved trial."""

import json
from functools import lru_cache

import numpy as np
from chop_diagram import index_contacts
from chop_model import OUT
from chop_views import projection
from lab_movie import AMBER, BG, LIGHT, MINT, MUTED, PANEL, RULE, encode, layout
from PIL import Image
from stage_movie import clean
from t800_movie import cut, legend, metric


@lru_cache
def session():
    r = json.loads((OUT / "pick.json").read_text())
    assert r["passed"]
    with np.load(OUT / "pick.npz") as z:
        data = {
            k: z[k]
            for k in (
                "height_mm",
                "clearance_mm",
                "gap_mm",
                "contact_force",
                "tips",
                "outline",
                "observation",
            )
        }
    with np.load(OUT / "forces.npz") as f:
        data.update({k: f[k] for k in ("points", "wrench", "normal")})
        support, points = index_contacts(f["contact_rows"], len(data["normal"]))
    data["index_n"] = support
    data["index_point"] = points
    return r, data


def phase(t):
    if t < 180:
        return "左眼定位"
    if t < 860:
        return "下探"
    if t < 1300:
        return "合筷"
    if t < 1820:
        return "抬起"
    if t < 2730:
        return "移送"
    if t < 3367:
        return "下放"
    if t < 3460:
        return "接触桌面"
    if t < 3760:
        return "松筷"
    return "撤手"


def header(t, k):
    im = Image.new("RGB", (1600, 900), BG)
    dr, put = layout(im)
    dr.rounded_rectangle((40, 29, 46, 73), 3, fill=MINT)
    put(69, 49, "筷子夹取", 36, LIGHT, "bold")
    put(
        294,
        52,
        [
            "下筷支撑，上筷开合    /    两根筷子均可自由运动",
            "筷尖特写    /    两侧接触力",
            "单目定位    /    先观察，再下探",
            "握筷近景    /    手掌与各指的接触法向力",
        ][k],
        22,
        MUTED,
    )
    speed = "HOLD" if k == 3 and t == 2160 else "0.5×" if k in (1, 3) else "1.0×"
    put(
        1560,
        50,
        f"{t:04d} ms    /    " + speed,
        23,
        AMBER if k in (1, 3) else MINT,
        "mono",
        "rm",
    )
    dr.line((40, 100, 1560, 100), fill=RULE, width=2)
    dr.line((40, 100, 40 + round(1520 * t / 4420.0), 100), fill=MINT, width=3)
    return im, dr, put


def primary(t):
    _r, z = session()
    im, dr, put = header(t, 0)
    im.paste(cut("standard", "wide", t, (822, 681), -5), (40, 127))
    im.paste(cut("standard", "close", t, (674, 438)), (886, 127))
    legend(dr, put, 58, 146, "整机视角")
    legend(dr, put, 903, 146, "同步近景")
    dr.rounded_rectangle((886, 586, 1560, 808), 15, fill=PANEL)
    metric(
        put, 914, 626, "方块上升高度", f"{max(0.0, z['height_mm'][2 * t]):.1f} mm", MINT
    )
    gap = z["gap_mm"][2 * t]
    metric(put, 1238, 626, "筷尖中心距", f"{gap:.1f} mm")
    dr.line((914, 717, 1532, 717), fill=RULE, width=2)
    put(914, 762, phase(t), 24, LIGHT, "bold")
    put(1530, 762, "方块边长 24 mm    /    质量 5.8 g", 20, MUTED, "regular", "rm")
    put(40, 856, "T800 Pro   ×   Wave 01", 23, LIGHT, "bold")
    put(372, 856, "骨盆固定    /    正常重力    /    筷长 204 mm", 20, MUTED)
    put(1560, 856, "MuJoCo  接触仿真", 20, MUTED, "regular", "rm")
    return im


def leader(dr, anchor, pos, color):
    x, y = anchor
    u, v = np.rint(pos).astype(int)
    elbow = x + round((u - x) * 0.35)
    points = [(x, y), (elbow, y), (int(u), int(v))]
    dr.line(points, fill=BG, width=5)
    dr.line(points, fill=color, width=2)
    dr.ellipse((u - 7, v - 7, u + 7, v + 7), fill=color, outline=BG, width=2)


def grip(t):
    _, z = session()
    im, dr, put = header(t, 3)
    size = (1216, 684)
    im.paste(
        clean("t800_standard_palm", t).resize(size, Image.Resampling.LANCZOS),
        (192, 120),
    )
    uv = projection("palm", z["points"][2 * t, :2]) * 0.76 + [192.0, 120.0]
    values = z["normal"][2 * t]
    extra = projection("palm", z["index_point"][2 * t]) * 0.76 + [192.0, 120.0]
    roles = [
        (
            1,
            AMBER,
            68,
            "上筷   /   开合",
            [(10, "食指近侧"), (1, "拇指末节"), (9, "食指末节"), (3, "中指")],
        ),
        (
            0,
            MINT,
            1152,
            "下筷   /   支撑",
            [(0, "掌部"), (1, "拇指近节"), (4, "无名指")],
        ),
    ]
    for k, tone, x, title, patches in roles:
        y0 = 241 if k == 1 else 210
        dr.rounded_rectangle((x, y0 - 55, x + 380, y0 + 307 + 81 * k), 14, fill=PANEL)
        put(x + 23, y0 - 8, title, 26, tone, "bold")
        dr.line((x + 23, y0 + 34, x + 357, y0 + 34), fill=RULE, width=2)
        for i, (j, label) in enumerate(patches):
            y = y0 + 84 + i * 81
            value = values[k, j] if j < 9 else z["index_n"][2 * t, j - 9]
            put(x + 23, y, label, 23, LIGHT)
            put(x + 354, y, f"{value:.2f} N", 24, LIGHT, "mono", "rm")
            if value > 0.001:
                leader(
                    dr,
                    (x + 380 if k else x, y),
                    uv[k, j] if j < 9 else extra[j - 9],
                    tone,
                )
    put(42, 853, "两根筷子共用拇指", 23, LIGHT, "bold")
    put(386, 853, "圆点为接触中心的投影，含背面接触", 20, MUTED)
    put(1558, 853, "仿真瞬时值    /    接触力未输入控制器", 20, MUTED, "regular", "rm")
    return im


def closeup(t):
    _, z = session()
    im, dr, put = header(t, 1)
    # The full lateral workspace remains visible throughout the transfer.
    im.paste(
        clean("t800_standard_macro", t)
        .crop((0, 111, 1600, 883))
        .resize((1372, 662), Image.Resampling.LANCZOS),
        (114, 115),
    )
    legend(dr, put, 134, 137, phase(t))
    idx = slice(max(0, 2 * t - 10), min(len(z["contact_force"]), 2 * t + 10))
    forces = z["contact_force"][idx].mean(0)
    uv = (projection("macro", z["points"][2 * t, :2, 6]) - [0.0, 111.0]) * [
        1372 / 1600,
        662 / 772,
    ] + [114.0, 115.0]
    vertical = z["wrench"][idx, 2, :2, 2].mean(0)
    for k, color in enumerate((MINT, AMBER)):
        if not np.isfinite(uv[k]).all():
            continue
        x = (154, 1162)[k]
        y = round(np.clip(uv[k, 1], 242.0, 680.0))
        dr.rounded_rectangle((x, y - 52, x + 285, y + 52), 12, fill=BG)
        put(x + 19, y - 21, ["下筷", "上筷"][k] + "对方块的竖直力", 20, color, "bold")
        put(x + 20, y + 21, f"{vertical[k]:+.3f} N", 23, LIGHT, "mono")
        put(x + 264, y + 21, "向上为正", 18, MUTED, "regular", "rm")
        leader(dr, (x if k else x + 285, y), uv[k], color)
    put(42, 811, "方块离桌间隙", 19, MUTED)
    put(42, 854, f"{max(z['clearance_mm'][t * 2], 0.0):.1f} mm", 25, MINT, "bold")
    for k, x in enumerate([340, 731]):
        put(x, 811, ["下筷夹力", "上筷夹力"][k], 19, MUTED)
        put(x, 854, f"{forces[k]:.3f} N", 24, LIGHT, "mono")
        dr.rounded_rectangle((x + 134, 848, x + 294, 856), 3, fill=RULE)
        if forces[k] > 0.001:
            dr.rounded_rectangle(
                (x + 134, 848, x + 134 + round(160 * min(forces[k] / 0.22, 1)), 856),
                3,
                fill=[MINT, AMBER][k],
            )
    put(1557, 814, "所有力取 10 毫秒平均", 19, MUTED, "regular", "rm")
    put(1557, 856, "仅用于回放分析", 21, LIGHT, "regular", "rm")
    return im


@lru_cache
def photo():
    _, z = session()
    im = Image.open(OUT / "head.png").convert("RGB")
    draw, _put = layout(im)
    ring = [tuple(x) for x in z["outline"]]
    draw.line(ring + [ring[0]], fill=MINT, width=2, joint="curve")
    u, v = z["observation"]
    draw.ellipse((u - 2, v - 2, u + 2, v + 2), fill=LIGHT)
    return im.crop((514, 515, 1098, 982)).resize((537, 430), Image.Resampling.LANCZOS)


def vision(t):
    r, _z = session()
    im, dr, put = header(t, 2)
    im.paste(cut("standard", "angle", t, (956, 682)), (40, 127))
    legend(dr, put, 60, 147, "侧上方")
    im.paste(photo(), (1023, 127))
    legend(dr, put, 1040, 145, "左眼轮廓拟合   ·   0 ms")
    dr.rounded_rectangle((1023, 578, 1560, 809), 14, fill=PANEL)
    put(1050, 624, "从一帧 RGB 估计桌面偏移", 24, LIGHT, "bold")
    x, y = r["reach_compensation_mm"]
    put(1050, 678, f"X {x:+.1f} mm     Y {y:+.1f} mm", 23, MINT, "mono")
    dr.line((1050, 724, 1537, 724), fill=RULE, width=2)
    put(1050, 765, "夹持阶段只用关节反馈", 21, LIGHT)
    put(42, 857, "T800 Pro   ×   Wave 01", 22, LIGHT, "bold")
    put(368, 857, "已知桌高、边长和朝向    /    无触觉输入", 20, MUTED)
    put(
        1558,
        857,
        f"移送距离  {r['horizontal_travel_mm']:.1f} mm",
        21,
        LIGHT,
        "bold",
        "rm",
    )
    return im


def main():
    with encode(OUT / "pick.mp4", fps=25) as send:
        for t in range(0, 4420, 40):
            send(primary(t))
        for t in range(640, 3040, 40):
            send(grip(t), 2 if t != 2160 else 55)
        for t in range(660, 3960, 20):
            send(closeup(t))
        for t in range(0, 4420, 40):
            send(vision(t))
    with encode(OUT / "close.mp4", fps=25) as send:
        for t in range(0, 4420, 40):
            send(clean("t800_standard_close", t))
    grip(2160).save(OUT / "supports.png")
    primary(2280).save(OUT / "preview.png")
    closeup(2380).save(OUT / "contact.png")
    vision(2200).save(OUT / "vision.png")
    clean("t800_standard_close", 2200).save(OUT / "grasp.png")


if __name__ == "__main__":
    main()
