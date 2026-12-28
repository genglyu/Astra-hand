"""Matched rigid/padded tabletop replay and detailed toss, from recorded poses."""

import argparse
from functools import lru_cache

import numpy as np
from chop_model import LENGTH, OUT, RADIUS
from chop_pickup_movie import (
    analysis,
    data,
    frame,
    indentation,
    pair,
    raw,
    render_slow,
    render_views,
    replay,
)
from hand import axis
from lab_movie import AMBER, BG, LIGHT, MINT, MUTED, RULE, encode, layout
from PIL import Image
from stage_movie import panel

CONTACT = range(200, 1541, 10)


def details(spp, force):
    from chop_render import prepare
    from stage_render import render

    for name, view, ticks in (
        ("runner", "edge", sorted(set(range(0, 1400, 40)).union(CONTACT))),
        ("runner", "shelf", range(1400, 3540, 40)),
        ("hard", "edge", CONTACT),
    ):
        key, _ = prepare(view, name)
        render(key, ticks, spp=spp, force=force)
    render_slow(spp, force, "runner")


@lru_cache
def readings(key):
    with np.load(OUT / f"{key}.npz") as z:
        p = z["qpos"][:, 58:72].reshape(-1, 2, 7)
        low = (
            p[:, :, 2]
            - RADIUS
            - (LENGTH / 2 - RADIUS) * abs(axis(p[:, :, 3:])[:, :, 2])
        )
        clearance = 1000.0 * (low.min(1) - z["table"][2])
        force = z["finger_force"][:, :2].sum((1, 2))
    return clearance.clip(min=0), force


def compare(t):
    i = t * 2
    img = Image.new("RGB", (1600, 900), BG)
    dr, put = layout(img)
    put(38, 55, "指尖能伸进筷子两侧吗？", 38, LIGHT, "bold")
    put(
        1558,
        57,
        "同一组关节目标    /    相同表面摩擦系数  0.45    /    4 倍慢放",
        23,
        MUTED,
        "regular",
        "rm",
    )
    for key, x, title, color in (
        ("hard", 0, "硬桌面", AMBER),
        ("runner", 804, "可压缩软垫", MINT),
    ):
        src = frame("edge", t, key)
        patch = src.crop((200, 84, 1400, 858)).resize(
            (796, 514), Image.Resampling.LANCZOS
        )
        img.paste(patch, (x, 110))
        w = 135 if not x else 184
        panel(img, x + 25, 134, x + w, 183, r=9)
        put(x + (w + 25) / 2, 157, title, 24, color, "bold", "mm")
        gap, force = readings(key)
        put(x + 42, 671, "指筷接触力之和", 21, MUTED)
        put(x + 360, 670, f"{force[i]:.2f} N", 28, LIGHT, "mono", "rm")
        put(x + 418, 671, "双筷净空", 21, MUTED)
        put(x + 750, 670, f"{gap[i]:.2f} mm", 30, color, "mono", "rm")
    dr.line((42, 712, 1554, 712), fill=RULE, width=2)
    put(42, 760, "软垫最大下陷", 24, MUTED)
    put(377, 759, f"{max(0.0, indentation()[i]):.2f} mm", 30, MINT, "mono", "rm")
    put(42, 840, "仿真时刻", 23, MUTED)
    put(377, 839, f"{t * 0.001:.3f} s", 26, LIGHT, "mono", "rm")
    left, right = 442, 1556
    a, b = 2 * CONTACT.start, 2 * CONTACT[-1]
    xs = np.linspace(left, right, b - a + 1)
    for y in (748, 795, 842):
        dr.line((left, y, right, y), fill=RULE, width=1)
    ys = 842.0 - indentation()[a : b + 1].clip(min=0) * 21.5
    dr.line(list(zip(xs, ys)), fill=MINT, width=3)
    x = xs[i - a]
    dr.line((x, 736, x, 851), fill=LIGHT, width=3)
    y = ys[i - a]
    dr.ellipse((x - 6, y - 6, x + 6, y + 6), fill=LIGHT)
    return img


def story():
    target = OUT / "tablecloth.mp4"
    end = round(data("runner")[0]["duration_ms"])
    with encode(target, fps=25) as send:
        for t in range(0, end, 40):
            send(pair(t, "runner"))
        for t in CONTACT:
            send(compare(t))
        for t in replay("runner"):
            send(analysis(t, "runner"))
    pair(1280, "runner").save(target.with_suffix(".png"))
    compare(1360).save(OUT / "rigid_vs_pad.png")
    analysis(7850, "runner").save(OUT / "flight.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--render", action="store_true", help="Render all views.")
    g.add_argument("--details", action="store_true", help="Only render the close-ups.")
    p.add_argument("--force", action="store_true")
    p.add_argument("--spp", type=int, default=30)
    args = p.parse_args()
    if args.render:
        render_views("runner", args.spp, args.force)
    if args.render or args.details:
        details(args.spp, args.force)
    raw("runner")
    story()
