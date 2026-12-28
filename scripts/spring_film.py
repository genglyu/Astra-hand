"""Record power loss and passive closure side by side from spring_bench traces."""

import argparse
import json

import numpy as np
from hand_film import (
    AMBER,
    BLUE,
    FPS,
    LINE,
    MUTED,
    RED,
    TEAL,
    TEXT,
    Movie,
    Studio,
    footer,
    label,
    page,
    panel,
)
from PIL import ImageDraw
from spring_bench import CUT, FLEX, OUT, scene, unpowered

NAMES = ("原手", "屈曲弹簧", "加强弹簧")
KEYS = ("original_off", "assisted_off", "stronger_off")
COLORS = (BLUE, TEAL, AMBER)
COLS = (60, 668, 1276)
GAIN = ("0.0", "1.0", "1.5")


def boxes(im):
    for x, name, color, gain in zip(COLS, NAMES, COLORS, GAIN, strict=True):
        panel(im, (x, 159), 584, 600)
        label(im, (x + 28, 204), name, 33, color, "Bold")
        label(im, (x + 554, 204), gain + "x", 29, MUTED, anchor="rm", mono=True)


def empty(studio, poses, t):
    im = page(
        "空手断电后的自然姿态",
        "PASSIVE FLEXION",
        f"断电后  {t / 1000:.2f} 秒    /    电机力矩为零",
        2,
    )
    boxes(im)
    for x, q in zip(COLS, poses, strict=True):
        im.paste(studio.frame(q[t]), (x + 6, 236))
        flex = np.rad2deg(q[t, FLEX].reshape(4, 3).mean(0))
        label(im, (x + 28, 704), "平均屈曲", 23, MUTED)
        label(
            im,
            (x + 556, 704),
            "   ".join(f"{f:.0f}°" for f in flex),
            30,
            TEXT,
            "Medium",
            anchor="rm",
        )
    label(
        im,
        (60, 828),
        "同一初始手型   ·   腕部固定   ·   同一重力方向",
        33,
        TEXT,
        "Medium",
    )
    label(
        im,
        (60, 911),
        "从根部到指尖依次显示四指的掌指、近端和远端指间关节平均屈曲角。",
        28,
        MUTED,
    )
    footer(
        im,
        "每只手在 15 个屈曲关节上引入可选弹性元件。加强版将扭转刚度和附加阻尼同时提高 50%。",
        "Wave 01   /   22 自由度",
    )
    return im


def hold(studio, poses, drifts, ends, t, rate):
    off = t - CUT
    end = ends[0]
    stage = "合指与移走支撑" if off < 0 else "断电持握" if t < end else "恢复供电并张开"
    time = (
        f"断电后  {off / 1000:05.2f} 秒"
        if off >= 0 and t < end
        else f"仿真时间  {t / 1000:.2f} 秒"
    )
    im = page(
        "同一圆柱的断电持握",
        "POWER LOSS",
        f"{stage}     /     {time}     /     {rate}",
        2,
    )
    boxes(im)
    for i, (x, q, v) in enumerate(zip(COLS, poses, drifts, strict=True)):
        im.paste(studio.frame(q[t], t), (x + 6, 236))
        disp = v[max(0, min(t, end) - CUT)]
        fell = disp > 50.0
        msg = (
            "准备"
            if off < 0
            else "已掉落"
            if fell
            else "重新张开"
            if t >= end
            else "位移越界"
            if disp >= 10.0
            else "持握中"
        )
        tint = RED if fell or disp >= 10.0 else COLORS[i]
        label(im, (x + 28, 704), msg, 28, tint, "Medium")
        if off >= 0:
            val = "> 50 mm" if fell else f"{disp:.2f} mm"
            label(im, (x + 556, 704), val, 30, TEXT, anchor="rm", mono=True)
    d = ImageDraw.Draw(im)
    label(im, (60, 811), "物体位移", 28, TEXT, "Medium")
    label(im, (60, 855), "相对断电时刻", 22, MUTED)
    label(im, (60, 905), "10 mm 判据", 23, RED)
    left, right = 286, 1818

    def xy(t, h):
        return (left + (right - left) * t / (end - CUT), 939 - 10.6 * min(h, 14.0))

    for y in (0.0, 5.0, 10.0):
        a, b = xy(0, y), xy(end - CUT, y)
        d.line([a, b], fill=LINE if y != 10.0 else "#984e53", width=2)
        label(im, (left - 16, a[1]), int(y), 20, MUTED, anchor="rm", mono=True)
    for s in range(0, 31, 5):
        p = xy(s * 1000, 0.0)
        label(im, (p[0], 969), f"{s}s", 20, MUTED, anchor="mm", mono=True)
    for v, col in zip(drifts, COLORS, strict=True):
        u = max(0, min(t, end) - CUT)
        ids = list(range(0, u, 25)) + [u]
        path = []
        for k in ids:
            path.append(xy(k, v[k]))
            if v[k] > 14:
                break
        if len(path) > 1:
            d.line(path, fill=col, width=4, joint="curve")
        x, y = path[-1]
        d.ellipse((x - 6, y - 6, x + 6, y + 6), fill=col)
    footer(
        im,
        "180 克   ·   直径 48 mm   ·   摩擦系数 0.68   ·   无固定约束。恢复供电后，图表保留断电阶段的末值。",
    )
    return im


def build(test=False):
    poses = [np.load(OUT / (k + ".npz"))["qpos"] for k in ("relaxed", "closed")]
    poses.append(unpowered(1.5)[1])
    movie = Movie(OUT / "spring.mp4") if not test else None
    v = Studio(572, 440, scene(visual=True, empty=True)).view(
        eye=(0.56, 0.24, 0.79), up=(0, 1, 0), aim=(0.037, 0.0, 0.095), span=0.192
    )
    try:
        for t in [0, 2000] if test else range(0, 2520, 20):
            im = empty(v, poses, t)
            if t == 2000:
                im.save(OUT / "rest.png")
            if movie:
                movie.add(im, 25 if t == 0 else 1)
        if movie:
            movie.add(im, 35)
    finally:
        v.close()
    meta = json.loads((OUT / "bench.json").read_text())
    assert all(meta[k]["hold_s"] == 30.0 for k in KEYS)
    traces = [np.load(OUT / (k + ".npz")) for k in KEYS]
    poses = [d["qpos"] for d in traces]
    ends = [int(d["release_ms"]) for d in traces]
    drifts = [
        np.linalg.norm(q[CUT : e + 1, 22:25] - q[CUT, 22:25], axis=1) * 1000.0
        for q, e in zip(poses, ends, strict=True)
    ]
    v = Studio(572, 440, scene(visual=True)).view(
        eye=(0.59, 0.275, 0.83), up=(0, 1, 0), aim=(0.036, -0.008, 0.085), span=0.246
    )
    try:
        for start, stop, dt, rate in [
            (0, CUT, 20, "1×"),
            (CUT, 3000, 10, "0.5×"),
            (3000, 31000, 80, "4×"),
            (31000, 31500, 20, "1×"),
            (31500, 32750, 20, "1×"),
        ]:
            ts = range(start, stop, dt)
            if test:
                ts = [start] + ([31480] if stop == 31500 else [])
            for t in ts:
                im = hold(v, poses, drifts, ends, t, rate)
                if t == 31480:
                    im.save(OUT / "cut.png")
                if t == CUT:
                    im.save(OUT / "grip.png")
                if movie:
                    movie.add(im, FPS if t == 31480 else 1)
        if movie:
            movie.add(im, 25)
    finally:
        v.close()
    if movie:
        movie.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--test", action="store_true")
    build(ap.parse_args().test)
