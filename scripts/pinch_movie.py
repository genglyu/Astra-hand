"""Three studio views and calibrated sensor estimates of the same pinch."""

import json
from functools import lru_cache

import numpy as np
from card_data import HERE, read
from lab_movie import AMBER, BG, LIGHT, MINT, MUTED, RULE, encode, layout
from magic_model import OUT
from magic_movie import frame, raw
from PIL import Image

FOLDER = HERE / "wave"


@lru_cache(maxsize=1)
def series():
    r = json.loads((FOLDER / "estimate.json").read_text())
    z = read(FOLDER / "diagnostic.csv")
    v = read(FOLDER / "vision.csv")
    t = z["time_s"]
    peak, stop = np.array(r["steady_s"])[0]
    return r, t, z, v, peak, stop


def resized(view, t, width=526, height=243):
    im = frame("pinch", view, t)
    h = round(1600 * height / width)
    y0 = (900 - h) // 2
    return im.crop((0, y0, 1600, y0 + h)).resize(
        (width, height), Image.Resampling.LANCZOS
    )


def plate(t=1920, rate=None):
    r, time, z, v, start, stop = series()
    s = t * 0.001
    pic = Image.new("RGB", (1600, 900), BG)
    draw, put = layout(pic)
    put(42, 50, "两指捻牌", 38, LIGHT, "bold")
    put(252, 53, "拇指和食指夹住两张 0.20 mm 的牌", 26, MUTED)
    put(
        1554,
        52,
        ("WAVE 01    /    " if rate is None else f"仿真    {rate:g}×     /    ")
        + f"{s:.2f} s",
        25,
        MINT,
        "mono" if rate is None else "regular",
        "rm",
    )
    pic.paste(
        frame("pinch", "side", t).resize((910, 512), Image.Resampling.LANCZOS),
        (42, 102),
    )
    for name, y, title in [("tip", 102, "指腹接触"), ("edge", 366, "两张牌的上缘")]:
        pic.paste(resized(name, t, 574, 248), (980, y))
        draw.rounded_rectangle(
            (989, y + 7, 1008 + len(title) * 19, y + 44), fill=BG, radius=5
        )
        put(998, y + 25, title, 19, LIGHT, "bold")
    draw.line((42, 647, 1555, 647), RULE, 2)
    put(42, 687, "切向与法向力之比", 24, LIGHT, "bold")
    put(953, 687, "稳定滑动窗口", 21, MINT, "regular", "rm")
    x0, x1 = 97, 951
    y0, y1 = 735, 837

    def cx(u):
        return round(x0 + (x1 - x0) * (u - 0.30) / 2.0)

    def cy(u):
        return round(y1 - (y1 - y0) * u / 0.4)

    draw.rectangle((cx(start), y0, cx(stop), y1), fill="#143339")
    for y in (0.0, 0.2, 0.4):
        draw.line((x0, cy(y), x1, cy(y)), RULE, 1)
        put(x0 - 13, cy(y), f"{y:.1f}", 17, MUTED, "mono", "rm")
    for x in (0.3, 0.8, 1.3, 1.8, 2.3):
        put(cx(x), 867, f"{x:.1f}s", 17, MUTED, "mono", "mm")
    points = [(cx(a), cy(b)) for a, b in zip(time, z["ratio"], strict=True)]
    i = int(np.searchsorted(time, s, side="right"))
    draw.line(points, "#4b687b", 3)
    if i >= 2:
        draw.line(points[:i], MINT, 3)
    if 0.3 <= s <= 2.30:
        x, y = points[max(0, i - 1)]
        draw.line((x, y0, x, y1), LIGHT, 1)
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=AMBER)
    shift = v["a_mm"] - v["b_mm"]
    delta = np.interp(s, v["time_s"], shift - np.median(shift[:20]))
    put(982, 692, "牌间位移  ·  单目", 24, MUTED)
    put(
        1555,
        692,
        f"{max(0.0, delta):.2f} mm" if 0.3 <= s <= 2.30 else "—",
        30,
        LIGHT,
        "mono",
        "rm",
    )
    put(982, 759, "界面法向力", 24, MUTED)
    put(
        1555,
        759,
        f"{np.interp(s, time, z['normal_n']):.3f} N" if 0.3 <= s <= 2.30 else "—",
        30,
        LIGHT,
        "mono",
        "rm",
    )
    put(982, 826, "滑动系数  ·  整段估计", 24, MUTED)
    put(1555, 826, f"{r['mu_kinetic']:.3f}", 31, MINT, "mono", "rm")
    return pic


def movie():
    for key, view, t in [("pinch_side", "side", 2300), ("pinch_front", "front", 2300)]:
        frame("pinch", view, t).save(OUT / f"{key}.png")
    raw("pinch")
    plate().save(OUT / "pinch.png")
    with encode(OUT / "pinch_forces.mp4", fps=50) as send:
        for rate, copies, times in [
            (1.0, 1, range(0, 2400, 20)),
            (0.25, 4, range(300, 2301, 20)),
        ]:
            for t in times:
                send(plate(t, rate), copies)


if __name__ == "__main__":
    movie()
