"""Real-time and 1/10 speed replay of the same mirrored pair under two learned throws."""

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
from pen_lab import BASE, axis
from PIL import ImageDraw
from toss_lab import return_errors
from toss_policy import GATE, LEN, OBS, PRE

KINDS = ("recovery", "recovery_high")
COLS = (60, 974)
TINTS = (TEAL, AMBER)
NAMES = ("低抛", "加大转角")
WIDTH = 886


def record(kind, sign):
    root = BASE / kind
    doc = json.loads((root / "result.json").read_text())
    row = next(
        r
        for r in doc["records"]
        if r["mode"] == "adaptive"
        and r["group"] == "opposite"
        and r["pair"] == 0
        and r["z"][1] * sign > 0
    )
    data = dict(np.load(root / f"opposite_0_{sign:+d}.npz"))
    q = data["qpos"]
    xyz = q[:, 22:25] * 1000 + row["z"][1] * axis(q[:, 25:29])
    d, a = return_errors(q[PRE], q[-1])
    total = sum(
        s["retrieved"] for k, s in doc["stats"].items() if k.endswith("/adaptive")
    )
    n = sum(s["cases"] for k, s in doc["stats"].items() if k.endswith("/adaptive"))
    return row, q, xyz, (d, a), (total, n)


def trace(im, x, t, center, row, tint):
    d = ImageDraw.Draw(im)
    left = x + 32
    width = WIDTH - 64
    y = 894
    span = 240

    def at(ms):
        return left + int(np.clip(ms / span, 0.0, 1.0) * width)

    def pos(ms):
        return (at(ms), y - int((center[PRE + ms, 0] - center[PRE, 0]) * 2.95))

    start = row["start_ms"]
    end = row["end_ms"]
    d.rectangle([at(start), y - 109, at(end), y + 19], fill="#192f3e")
    for st in [0, 80, 160, 240]:
        d.line([at(st), y - 109, at(st), y + 19], LINE, width=2)
        label(im, (at(st), y + 41), str(st), 18, MUTED, mono=True, anchor="mm")
    label(im, (left, y - 89), "+30 mm", 17, MUTED)
    label(im, (left - 9, y + 1), "0", 17, MUTED, anchor="rm")
    for st in OBS[1:]:
        d.ellipse([at(st) - 4, y + 7, at(st) + 4, y + 15], fill=BLUE)
    d.line([left, y, left + width, y], LINE, width=2)
    d.line([at(GATE), y - 109, at(GATE), y + 19], BLUE, width=2)
    label(im, (at(GATE) + 12, y - 94), "发出接笔指令", 19, BLUE)
    last = int(np.clip(t, 0, span))
    if last:
        d.line([pos(j) for j in range(last + 1)], tint, width=4, joint="curve")
    xx, yy = pos(last)
    d.ellipse([xx - 6, yy - 6, xx + 6, yy + 6], fill=tint)
    label(
        im,
        (x + WIDTH - 29, y - 96),
        "质心高度变化  /  前 240 ms",
        20,
        MUTED,
        anchor="rm",
    )


def frame(studio, demos, sign, t, slow=False, hold=False):
    note = "配重靠蓝端" if sign < 0 else "配重靠黄端"
    rate = "1/10 慢放" if slow else "原速"
    title = "笔能落回手中吗" if not slow else "从腾空到第一次再接触"
    im = page(title, "LOW TOSS", f"{note}    /    {rate}    /    {t:+04d} ms", 3)
    for i, (row, q, c, error, stats) in enumerate(demos):
        x = COLS[i]
        color = TINTS[i]
        panel(im, (x, 157), WIDTH, 818)
        label(im, (x + 28, 199), NAMES[i], 32, color, "Bold")
        start, end = row["start_ms"], row["end_ms"]
        stage = (
            "准备"
            if t < 0
            else "发力"
            if t < start
            else "无接触飞行"
            if t <= end
            else "再接触"
            if t < 330
            else "等待稳定"
        )
        if t >= LEN:
            stage = "接稳" if row["retrieved"] else "未接稳"
        label(
            im,
            (x + WIDTH - 30, 199),
            stage,
            26,
            RED if t >= LEN and not row["retrieved"] else TEXT,
            anchor="rm",
        )
        im.paste(studio.frame(q[PRE + t]), (x + 6, 236))
        duration = max(0, min(t, end) - start + 1)
        a = axis(q[PRE + start, 25:29])
        b = axis(q[PRE + max(start, min(t, end)), 25:29])
        degrees = np.rad2deg(np.arccos(np.clip(a @ b, -1, 1)))
        if hold:
            msg = f"稳定取回  {stats[0]} / {stats[1]}"
            other = f"本次偏离起点  {error[0]:.1f} mm"
        else:
            msg = f"腾空  {duration:3d} ms"
            other = f"空中笔轴转角  {degrees:4.1f}°"
        label(im, (x + 30, 742), msg, 27, color, "Medium")
        label(im, (x + WIDTH - 30, 742), other, 26, TEXT, anchor="rm")
        trace(im, x, t, c, row, color)
    if hold:
        footer(
            im,
            "每种策略各测 480 次。取回要求最后 200 ms 稳定留在手上。偏离起点指笔的几何中心位移。",
            "14 g   /   偏心 14 mm",
        )
    else:
        footer(
            im,
            "阴影标记连续无接触区间。蓝点为发力后两帧单目图像，高度和接触只在回放时计算。",
            "固定腕   /   25 Hz 视觉",
        )
    return im


def build(still=False):
    studio = Studio(WIDTH - 12, 466).view(
        eye=(0.26, -0.26, 0.93),
        up=(1, 0, 0),
        aim=(0.026, 0, 0.11),
        span=0.146,
        distance=0.52,
    )
    out = None if still else Movie(BASE / "toss.mp4")
    try:
        for sign in (-1, 1):
            demos = [record(kind, sign) for kind in KINDS]
            assert np.array_equal(demos[0][1][: PRE + 1], demos[1][1][: PRE + 1])
            if sign < 0:
                frame(studio, demos, sign, 94, True).save(BASE / "toss.png")
            if still:
                break
            out.add(frame(studio, demos, sign, -PRE), FPS)
            for t in range(-PRE, LEN, 20):
                out.add(frame(studio, demos, sign, t))
            out.add(frame(studio, demos, sign, LEN), 28)
            for t in range(-20, 281, 2):
                out.add(frame(studio, demos, sign, t, True))
            for t in range(300, LEN, 20):
                out.add(frame(studio, demos, sign, t))
            out.add(frame(studio, demos, sign, LEN, hold=True), 105)
    finally:
        studio.close()
    if out is not None:
        out.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--still", action="store_true")
    build(ap.parse_args().still)
