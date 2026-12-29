"""Compare two opposite responses to exactly the same two corrections.

Select illustrations after scoring. A trace is never a command source. All
four counterfactuals start with the recorded release and run at normal gravity.
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from thumb_movie import GREY, ORANGE, TEAL, TOP, WHITE, Camera, font
from thumb_pause import PHOTO, RETURN
from thumb_pause_data import write_csv
from thumb_relook_actions import BANK
from thumb_relook_audit import rows
from thumb_relook_fast import Fork
from thumb_relook_grasp import H, check, regrip
from thumb_relook_movie import save
from thumb_relook_pair import GRID, compose, observed
from thumb_relook_return import UNIVERSAL
from thumb_relook_rust import SCALE, integers

NAMES = ("原样", "只改拇指", "只改食指", "两者合用")
PATTERNS = ("0110", "0001")
WIDTH, HEIGHT = 1760, 1144
INK = "#101821"
HAIR = "#344353"
SKY = "#A8C8FF"


def examples(folder, stage="assessment"):
    data = rows(folder, f"pair_{stage}_grid.csv")
    items = list(observed(folder, stage))
    assert len(data) == len(items) * 4 * len(GRID)
    matches = {p: [] for p in PATTERNS}
    for i, (c, r) in enumerate(items):
        if c[3] != 2:
            continue
        points = [data[(4 * i + a) * len(GRID)] for a in range(4)]
        assert all(
            (int(p["seed"]), int(p["sub"]), int(p["variant"]), int(p["delta"]))
            == (c[0], 2, a, 0)
            for a, p in enumerate(points)
        )
        bits = "".join(p["ok"] for p in points)
        if bits in matches and all(
            p["safe"] == p["restored"] == p["ready"] == "1" for p in points
        ):
            matches[bits].append((c, r, points))
    # Prefer the same disturbance group and encoder mode. No change in either
    # selected correction, step size or velocity offset is allowed.
    options = []
    for left in matches[PATTERNS[0]]:
        for right in matches[PATTERNS[1]]:
            a, r, _ = left
            b, s, _ = right
            if r["thumb"] == s["thumb"] and r["index"] == s["index"]:
                key = (a[1] != b[1], a[2] != b[2], abs(a[4] - b[4]), a[0], b[0])
                options.append((key, left, right))
    if not options:
        raise ValueError("no matched example in this sample")
    _, left, right = min(options, key=lambda t: t[0])
    return left, right


def replay(item):
    c, r, points = item
    delay, sub = c[4], c[3]
    start = PHOTO + delay + H
    launch = start + RETURN
    z = regrip(delay, UNIVERSAL)
    thumb, finger = int(r["thumb"]), int(r["index"])
    out = []
    for a, p in enumerate(points):
        u = integers(compose(z, start, thumb, finger, a)) / SCALE
        f = Fork(c, u, launch)
        v = f.d.qvel[23] * 1000
        row, tr, side = f.evaluate(u, True, 0, True)
        check(row, tr, side, f.sensor, PHOTO + delay, sub)
        assert float(p["vy_mm_s"]) == v
        for k in (
            "safe",
            "ok",
            "stable",
            "turn",
            "solo",
            "restored",
            "degrees",
            "coast_deg",
        ):
            assert float(p[k]) == row[k]
        escaped = np.flatnonzero(
            np.linalg.norm(tr["q"][:, 22:25] - tr["pivot"], axis=1) > 0.12
        )
        last = int(escaped[0]) if escaped.size else len(tr["q"]) - 1
        assert abs(tr["rotation"][last] - row["degrees"]) < 1e-5
        out.append((row, tr, last))
    for _, q, _ in out[1:]:
        k = (start + 50) * sub + 1
        np.testing.assert_array_equal(q["q"][:k], out[0][1]["q"][:k])
    for j in range(2):
        k = launch * sub + 1
        np.testing.assert_array_equal(out[j][1]["q"][:k], out[j + 2][1]["q"][:k])
    return out


def captions(items):
    for i, (c, r, points) in enumerate(items):
        thumb, finger = BANK[int(r["thumb"])], BANK[int(r["index"])]
        for a, p in enumerate(points):
            yield {
                "case": i + 1,
                "seed": c[0],
                "sub": c[3],
                "group": c[1],
                "encoder": c[2],
                "delay": c[4],
                "launch": r["launch"],
                "variant": a,
                "thumb_axis": thumb[1],
                "thumb_mrad": thumb[2] if a & 1 else 0,
                "index_mrad": finger[2] if a & 2 else 0,
                **{
                    k: p[k]
                    for k in (
                        "ok",
                        "vy_mm_s",
                        "restored",
                        "safe",
                        "turn",
                        "solo",
                        "stable",
                        "degrees",
                        "coast_deg",
                    )
                },
            }


def outcome(r):
    if r["ok"]:
        return "一圈接稳"
    if not r["turn"]:
        return "整圈判据未过"
    if not r["solo"]:
        return "惯性段未过"
    return "未接稳"


def panel(cam, item, traces, example, t):
    c, r, points = item
    thumb, finger = BANK[int(r["thumb"])], BANK[int(r["index"])]
    sub = c[3]
    k = (int(r["launch"]) + t) * sub
    im = Image.new("RGB", (WIDTH, HEIGHT), INK)
    d = ImageDraw.Draw(im)

    def label(x, y, s, size=24, color=WHITE, anchor="lm"):
        d.text((x, y), s, font=font(size), fill=color, anchor=anchor)

    label(28, 40, "拇指和食指的修正，可以直接合用吗？", 36)
    label(
        WIDTH - 28,
        42,
        "Wave 01    /    MuJoCo    ·    0.5 ms 步长    ·    0.2× 慢放",
        23,
        GREY,
        "rm",
    )
    d.line((28, 79, WIDTH - 28, 79), fill=HAIR, width=2)
    # All four panels use identical scaling and a common time axis.
    for a, (facts, tr, last) in enumerate(traces):
        x = 28 + (a % 2) * 638
        y = 96 + (a // 2) * 506
        q = tr["q"][k]
        im.paste(cam.frame(q, *TOP), (x, y))
        d.rounded_rectangle((x + 12, y + 13, x + 184, y + 58), radius=9, fill=INK)
        label(x + 26, y + 35, NAMES[a], 25, (GREY, TEAL, SKY, WHITE)[a])
        angle = tr["rotation"][min(last, k)]
        label(x + 600, y + 35, f"{angle:.1f}°", 26, WHITE, "rm")
        if t == 1040:
            col = TEAL if facts["ok"] else ORANGE
            d.rounded_rectangle((x + 14, y + 428, x + 238, y + 475), radius=9, fill=INK)
            label(x + 26, y + 451, outcome(facts), 25, col)
        elif k >= last and last < len(tr["q"]) - 1:
            label(x + 25, y + 450, "已脱手", 24, ORANGE)
    left = 1324
    label(left, 128, f"对照  0{example}   /   02", 24, TEAL)
    label(left, 187, f"起点  {c[0]}", 33)
    label(left, 240, "同一修正，四种组合", 24, GREY)
    d.line((left, 284, WIDTH - 28, 284), fill=HAIR, width=2)
    label(left, 335, "拨出前调拇指", 24, TEAL)
    label(left, 380, f"轴 {thumb[1]}    正弦系数 {thumb[2]:+g} mrad", 23)
    label(left, 449, "拨出时调食指", 24, SKY)
    label(left, 494, f"轴 6    侧摆修正 {finger[2]:+g} mrad", 23)
    d.line((left, 542, WIDTH - 28, 542), fill=HAIR, width=2)
    label(left, 592, "拨出时笔的横向速度", 24, GREY)
    for i, a in enumerate(("原样", "改拇指")):
        label(left, 647 + 54 * i, a, 23, WHITE)
        v = points[i]["vy_mm_s"]
        label(
            WIDTH - 29,
            647 + 54 * i,
            f"{float(v):+.2f} mm/s" if t >= 0 else "待拨出",
            24,
            TEAL if i else WHITE,
            "rm",
        )
    d.line((left, 756, WIDTH - 28, 756), fill=HAIR, width=2)
    stage = (
        "再次松开"
        if t < -70
        else "调整起姿"
        if t < 0
        else "拨笔"
        if t < 70
        else "惯性旋转"
        if t < 290
        else "接回"
        if t < 540
        else "检查稳定"
        if t < 1040
        else "全程验收"
    )
    label(left, 822, stage, 28, TEAL)
    label(WIDTH - 28, 822, f"{t:+d} ms", 25, WHITE, "rm")
    d.line((left, 878, WIDTH - 28, 878), fill=HAIR, width=5)
    end = left + round((WIDTH - 28 - left) * (120 + t) / 1160)
    d.line((left, 878, end, 878), fill=TEAL, width=5)
    if t < 1040:
        msg = ("上排不改食指", "下排加入相同的食指修正", "右列加入相同的拇指修正")
    elif example == 1:
        msg = ("两指各自修正都能转成", "合用时反而失败", "看下一组相同的修正")
    else:
        msg = ("换一个起点", "两指各自修正都失败", "这次合用才转成")
    for i, line in enumerate(msg):
        label(left, 949 + 47 * i, line, 25 if i == 0 else 23, WHITE if i == 0 else GREY)
    label(
        28,
        1115,
        "特选仿真反例    ·    青色为拇指    ·    白环标出笔的一端    ·    以拨出为零时刻，脱手后停止计角",
        21,
        GREY,
    )
    return im.tobytes()


def movie(folder):
    items = examples(folder)
    write_csv(folder / "pair_examples.csv", list(captions(items)))
    cam = Camera()

    def frames():
        for n, item in enumerate(items, 1):
            traces = replay(item)
            for t in range(-120, 1040, 4):
                frame = panel(cam, item, traces, n, t)
                yield frame
                if t in (-120, 0):
                    for _ in range(24):
                        yield frame
            end = panel(cam, item, traces, n, 1040)
            for _ in range(95):
                yield end

    try:
        save(folder / "pair.mp4", f"{WIDTH}x{HEIGHT}", frames())
    finally:
        cam.renderer.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    movie(p.parse_args().folder)
