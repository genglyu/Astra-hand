"""Continuous clock, four cameras. All panels sample the same measured trajectory."""

import argparse
import json
from functools import lru_cache

import numpy as np
from chop_camera import free_pose
from chop_design import TAIL_GRIP
from chop_model import EDGE, OUT
from lab_movie import AMBER, BG, LIGHT, MINT, MUTED, PANEL, RULE, encode, layout
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation
from stage_movie import clean

SHOTS = (
    ("wide", 0, 1040),
    ("angle", 1040, 4280),
    ("transfer", 4280, 8560),
    ("close", 8560, 12840),
    ("diagonal", 12840, 16760),
)


def render(spp, force):
    from chop_render import prepare
    from stage_render import render as export

    for view, start, end in SHOTS:
        key, duration = prepare(view, "brisk")
        assert duration == SHOTS[-1][-1]
        export(key, range(start, end, 40), spp=spp, force=force)


@lru_cache
def session():
    r = json.loads((OUT / "brisk.json").read_text())
    assert r["passed"] and r["duration_ms"] == SHOTS[-1][-1]
    with np.load(OUT / "brisk.npz") as z:
        q = z["qpos"]
        data = {
            k: z[k]
            for k in (
                "contact_force",
                "normal_n",
                "rgb",
                "R",
                "org",
                "center",
                "goal",
                "table",
            )
        }
    Q = Rotation.from_quat(q[:, -4:], scalar_first=True).as_matrix()
    data["clearance"] = (
        q[:, -5] - 0.5 * EDGE * np.abs(Q[:, 2, :]).sum(1) - data["table"][2]
    ) * 1000.0
    return r, data


@lru_cache
def exposure(j):
    r, d = session()
    rgb = d["rgb"][j]
    with np.load(TAIL_GRIP) as z:
        fit = free_pose(
            rgb, d["R"][j], d["org"][j], d["center" if j % 2 == 0 else "goal"], z["Z"]
        )
    assert fit is not None and fit["yaw_deg"] == r["legs"][j]["yaw_command_deg"]
    x, y = np.rint(fit["uv"]).astype(int)
    c = np.array([x - 64, y - 45])
    crop = (
        Image.fromarray(rgb)
        .crop((*c, x + 64, y + 45))
        .resize((320, 225), Image.Resampling.NEAREST)
    )
    draw = ImageDraw.Draw(crop)
    outline = [tuple(p) for p in ((fit["outline"] - c) * 2.5)]
    draw.line(outline + [outline[0]], fill=MINT, width=2, joint="curve")
    a, b = (fit["uv"] - c) * 2.5
    draw.ellipse((a - 3, b - 3, a + 3, b + 3), fill=LIGHT)
    return crop


def phase(leg, ms):
    if ms < 240:
        return "左眼定位"
    if ms < leg["first_grip_ms"]:
        return "下探合筷"
    if ms < leg["above_1mm_interval_ms"][0]:
        return "夹住方块"
    if ms < 1550:
        return "抬起"
    if ms < 2460:
        return "移送"
    if ms < leg["destination_table_ms"]:
        return "下放"
    if ms < leg["last_grip_ms"]:
        return "触桌卸力"
    if ms < 3410:
        return "松筷"
    return "撤手"


def panel(t):
    r, d = session()
    j = t // 4280
    leg = r["legs"][j]
    ms = t - leg["photo_ms"]
    im = Image.new("RGB", (1600, 900), BG)
    dr, put = layout(im)
    put(36, 51, "一双筷子，连续两次往返", 35, LIGHT, "bold")
    put(665, 52, "正常重力   /   手指指令 500 Hz   /   无触觉输入", 20, MUTED)
    put(1560, 51, f"{t * 0.001:.2f} s    /    16.76 s", 24, MINT, "mono", "rm")
    dr.line((35, 95, 1565, 95), fill=RULE, width=3)
    dr.line((35, 95, 35 + round(1530 * t / r["duration_ms"]), 95), fill=MINT, width=4)
    for other in r["legs"][1:]:
        x = 35 + round(1530 * other["photo_ms"] / r["duration_ms"])
        dr.ellipse((x - 4, 91, x + 4, 99), fill=LIGHT)
    name = next(k for k, start, end in SHOTS if start <= t < end)
    img = clean("t800_brisk_" + name, t)
    im.paste(img.resize((1168, 657), Image.Resampling.LANCZOS), (36, 124))
    dr.rounded_rectangle((1224, 124, 1564, 781), 14, fill=PANEL)
    put(1244, 160, "左眼拍摄   /   局部放大", 20, MUTED, "bold")
    im.paste(exposure(j), (1234, 192))
    put(1245, 449, "拍摄时刻", 19, MUTED)
    put(1543, 449, f"{leg['photo_ms'] * 0.001:.2f} s", 21, LIGHT, "mono", "rm")
    put(1245, 493, "估计偏角", 19, MUTED)
    put(1543, 493, f"{leg['yaw_command_deg']:+.2f}°", 22, MINT, "mono", "rm")
    dr.line((1244, 530, 1544, 530), fill=RULE, width=2)
    put(1245, 567, "筷子对方块的法向力", 21, LIGHT, "bold")
    k = t * 2
    force = d["contact_force"][max(0, k - 10) : k + 10, :2].mean(0)
    for a, (label, color) in enumerate((("下筷", MINT), ("上筷", AMBER))):
        y = 615 + 59 * a
        put(1245, y, label, 20, color, "bold")
        put(1543, y, f"{force[a] * 1000:.0f} mN", 23, LIGHT, "mono", "rm")
    put(1245, 743, "10 ms 均值，仿真测量", 18, MUTED)
    put(37, 843, f"第 {j + 1} 趟", 27, MINT, "bold")
    put(183, 843, phase(leg, ms), 25, LIGHT, "bold")
    put(600, 842, "最低点离桌", 21, MUTED)
    put(755, 842, f"{max(d['clearance'][k], 0):.1f} mm", 24, LIGHT, "mono")
    if ms >= 3620:
        put(
            1562,
            842,
            f"最终落点误差  {leg['goal_error_mm']:.2f} mm",
            21,
            MINT,
            "bold",
            "rm",
        )
    else:
        put(
            1562,
            842,
            "同一方块   /   全程不重置   /   原速",
            21,
            MUTED,
            "regular",
            "rm",
        )
    return im


def movie():
    with encode(OUT / "roundtrip.mp4", fps=25) as send:
        for t in range(0, SHOTS[-1][-1], 40):
            send(panel(t))
    panel(14160).save(OUT / "roundtrip.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--render", action="store_true", help="Render the required time windows first"
    )
    p.add_argument("--spp", type=int, default=28)
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    if a.render:
        render(a.spp, a.force)
    movie()
