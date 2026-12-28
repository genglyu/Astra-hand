"""One uninterrupted view of four transfers and an eightfold slow replay of landing."""

import argparse
import json
from functools import lru_cache

import numpy as np
from chop_chain import PLACED, STEPS
from chop_model import OUT
from chop_release import OUTPUT, SAMPLES
from chop_roundtrip import phase
from lab_movie import AMBER, BG, LIGHT, MINT, MUTED, PANEL, RULE, encode, layout
from PIL import Image
from stage_movie import clean

VIEW = "diagonal"
REPLAY = range(15600, 16245, 5)
TIME = PLACED.duration + PLACED.pause
END = TIME * PLACED.count - PLACED.pause
NORMAL = range(0, END, 40)


def render(spp, force=False):
    from chop_render import prepare
    from stage_render import render as export

    key, duration = prepare(VIEW, PLACED.name)
    assert duration == END
    export(key, sorted(set(NORMAL) | set(REPLAY)), spp=spp, force=force)


@lru_cache
def data():
    report = json.loads(OUTPUT.read_text())
    motion = json.loads((OUT / "placed.json").read_text())
    assert report["placed"]["control_sha256"] == motion["control_sha256"]
    assert motion["duration_ms"] == END
    with np.load(SAMPLES) as z:
        f = z["placed"] * 1000.0
    return report, motion["legs"], f


def display_mn(value):
    return f"{value:+.1f}" if abs(value) >= 0.05 else "0.0"


def frame(t, replay=False, hold=False):
    idx = t // TIME
    report, legs, force = data()
    arm = legs[idx]
    ms = t - idx * TIME
    im = Image.new("RGB", (1600, 900), BG)
    dr, put = layout(im)
    title = "第四趟   /   落桌慢放" if replay else "一双筷子，四次夹放"
    put(36, 52, title, 35, LIGHT, "bold")
    put(
        560,
        51,
        "T800 Pro   /   Wave 01     ·     正常重力     ·     无触觉输入",
        20,
        MUTED,
    )
    rate = "定格" if hold else "0.125×" if replay else "原速"
    put(1558, 52, f"{t * 0.001:.3f} s     /     {rate}", 23, MINT, "bold", "rm")
    progress = (t - REPLAY.start) / (REPLAY.stop - REPLAY.start) if replay else t / END
    dr.line((36, 95, 1564, 95), fill=RULE, width=3)
    dr.line((36, 95, 36 + round(1528 * progress), 95), fill=MINT, width=4)
    if not replay:
        for j in range(1, 4):
            x = 36 + round(1528 * j * TIME / END)
            dr.ellipse((x - 4, 91, x + 4, 99), fill=LIGHT)
    shot = clean("t800_placed_" + VIEW, t)
    if replay:
        shot = shot.crop((472, 419, 1128, 788))
    im.paste(shot.resize((1168, 657), Image.Resampling.LANCZOS), (36, 124))
    dr.rounded_rectangle((60, 150, 331, 209), radius=8, fill=BG)
    put(80, 179, f"第 {idx + 1} 趟", 22, MINT, "bold")
    put(192, 179, phase(arm, ms), 22, LIGHT, "bold")
    dr.rounded_rectangle((1224, 124, 1564, 781), 14, fill=PANEL)
    put(1244, 161, "方块受到的竖直力", 23, LIGHT, "bold")
    put(1245, 205, "向上为正    /    10 ms 均值", 18, MUTED)
    # A causal window prevents a contact impulse from appearing before impact.
    b = max(t * STEPS, 1)
    f = force[max(0, b - 10 * STEPS) : b].mean(0)
    for j, (name, c) in enumerate(
        (("下筷", MINT), ("上筷", AMBER), ("桌面", LIGHT), ("重力", MUTED))
    ):
        y = 259 + 50 * j
        put(1246, y, name, 21, c, "bold")
        v = f[j] if j < 3 else -1000 * report["placed"]["weight_n"]
        put(1543, y, display_mn(v) + " mN", 22, c, "mono", "rm")
    dr.line((1244, 453, 1544, 453), fill=RULE, width=2)
    put(1245, 492, "最终落点误差", 21, LIGHT, "bold")
    put(1543, 493, "mm", 19, MUTED, "mono", "rm")
    for x, caption in [(1245, "趟次"), (1370, "原方案"), (1472, "本片")]:
        put(x, 543, caption, 18, MUTED)
    for j in range(4):
        y = 590 + 44 * j
        show = replay or t >= j * TIME + PLACED.duration
        put(1246, y, f"{j + 1}", 21, MINT if j == idx else MUTED, "mono")
        for key, x, c in (("brisk", 1430, MUTED), ("placed", 1543, MINT)):
            v = report[key]["legs"][j]["goal_error_mm"]
            put(
                x, y, f"{v:.2f}" if show else "—", 22, c if show else RULE, "mono", "rm"
            )
    if replay:
        point = report["placed"]["legs"][idx]
        hit = point["first_table_ms"]
        delta = ms - hit
        note = f"距触桌还有 {-delta:.0f} ms" if delta < 0 else f"触桌后 {delta:.0f} ms"
        if delta < 0:
            msg = "方块仍在下降，筷子提供竖直支撑"
        elif delta < 90:
            msg = "桌面开始承重，筷子仍在下压"
        elif delta < 230:
            msg = "手指逐渐松开，桌面承担重量和下压力"
        elif delta < 470:
            msg = "两侧接触陆续解除"
        else:
            msg = "筷子已松开，桌面承担方块的全部重量"
        put(38, 842, note, 24, MINT, "bold")
        put(399, 842, msg, 23, LIGHT)
        put(1562, 842, "第四趟回放   /   局部放大", 20, MUTED, "regular", "rm")
    else:
        captions = (
            "每趟先用头部左眼定位，随后由关节伺服执行",
            "下筷由虎口附近、拇指近节和无名指支撑",
            "拇指末节配合食指、中指开合上筷",
            "放下时手臂多走 1.2 mm，检查桌面反力",
        )
        put(38, 842, captions[idx], 24, LIGHT, "bold")
        put(
            1562,
            842,
            "同一方块，全程不重置    /    受力用于离线分析",
            20,
            MUTED,
            "regular",
            "rm",
        )
    return im


def movie():
    with encode(OUT / "placed.mp4", fps=25) as send:
        for t in NORMAL:
            send(frame(t))
        for t in REPLAY:
            send(frame(t, replay=True))
            if t in (15745, 15840, REPLAY[-1]):
                send(frame(t, replay=True, hold=True), 32)
    frame(15745, replay=True, hold=True).save(OUT / "release.png")
    frame(14360).save(OUT / "placed.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--render", action="store_true")
    p.add_argument("--spp", type=int, default=32)
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    if a.render:
        render(a.spp, a.force)
    movie()
