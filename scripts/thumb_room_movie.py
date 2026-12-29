"""Six synchronized MuJoCo traces. Two illustrations selected after scoring."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from thumb_movie import GREY, ORANGE, TEAL, TOP, WHITE, Camera, font
from thumb_pause_data import write_csv
from thumb_relook_movie import save
from thumb_room_census import reached
from thumb_room_evidence import decisions
from thumb_room_grid import dataset
from thumb_room_motion import SHIFTS
from thumb_room_policy import frozen, parameters
from thumb_room_sim import EFFECTS, STEPS, Start

WIDTH, HEIGHT = 1760, 1080
LEFT, CELL, PIC = 324, 470, (464, 365)
ORDER = (1, 0, 2)
INK = "#101821"
HAIR = "#334254"
BLUE = "#A8CAFF"
NAMES = ("固定退回", "先选退回")
PREP = (
    "沿用旧修正",
    "原样退回",
    "按姿势练习",
    "按拨法练习",
    "备选轨迹",
    "固定搭配轨迹",
)


def select(d, plans):
    """Choose both directions with good support and safe branches. Prefer equal
    nominal success, an illustrative loss of all options and the same strike.
    """
    before, after = plans
    good = d["sub"] == 2
    for a in plans:
        good &= ~(a["unknown"] | a["bad_start"] | a["any_limit"])
    for win in (True, False):
        lost, kept = (before, after) if win else (after, before)
        choices = np.flatnonzero(good & ~lost["three"] & kept["three"])
        if not len(choices):
            raise ValueError("no admissible paired example")

        def score(i, lost=lost, kept=kept):
            g = d["grid"][i, lost["program"][i], lost["finger"][i]]
            return (
                lost["nominal"][i],
                not lost["common"][i],
                kept["finger"][i] == lost["finger"][i],
                np.sum((g[:, 2] == 0) | (g[:, 4] == 0)),
                -d["seed"][i],
            )

        yield max(choices, key=score)


def replay(item, d, model, plans, idx):
    s = Start(*item)
    sub = s.sub
    assert (s.case[0], sub) == (d["seed"][idx], d["sub"][idx])
    traces, captions = [], []
    for method, a in zip(("plain", "options"), plans, strict=True):
        p, j = int(a["program"][idx]), int(a["finger"][idx])
        h = s.handoff(parameters(model, p, s.x))
        np.testing.assert_array_equal(h, d["hand"][idx, p])
        assert h[0] and h[1]
        for k in ORDER:
            r, trace = s.run(j, STEPS[k], keep=True)
            np.testing.assert_array_equal(
                [r[key] for key in EFFECTS], d["grid"][idx, p, j, k]
            )
            gone = np.flatnonzero(
                np.linalg.norm(trace["q"][:, 22:25] - trace["pivot"], axis=1) > 0.12
            )
            limit = int(gone[0]) if gone.size else len(trace["q"]) - 1
            assert abs(trace["rotation"][limit] - r["degrees"]) < 1e-5
            meta = {
                "seed": s.case[0],
                "sub": sub,
                "method": method,
                "program": p,
                "finger": j,
                "index_mrad": SHIFTS[j],
                "delta_mm_s": STEPS[k],
                "dist_mm": h[2],
                "vy_mm_s": h[11],
                "available": a["count"][idx],
                "three": int(a["three"][idx]),
                "escaped": int(bool(gone.size)),
                "end_a": trace["endpoint"][limit, 0],
                "end_b": trace["endpoint"][limit, 1],
                "axis_deg": trace["rotation"][limit],
                **{key: r[key] for key in EFFECTS},
            }
            traces.append((trace, limit))
            captions.append(meta)
    for k, (tr, _) in enumerate(traces):
        common = s.begin * sub + 1
        launch = s.launch * sub + 1
        np.testing.assert_array_equal(tr["q"][:common], traces[0][0]["q"][:common])
        np.testing.assert_array_equal(
            tr["q"][:launch], traces[k // 3 * 3][0]["q"][:launch]
        )
        np.testing.assert_array_equal(tr["ctrl"], traces[k // 3 * 3][0]["ctrl"])
    return s.launch, captions, traces


def examples(folder):
    d, m = dataset(folder, "assessment"), frozen(folder)
    plans = [decisions(d, m, name) for name in ("plain", "options")]
    pairs = reached(folder)
    return [replay(pairs[i], d, m, plans, i) for i in select(d, plans)]


def outcome(meta):
    if meta["ok"]:
        return "一圈接稳"
    if not meta["safe"]:
        return "运动超限"
    if meta["escaped"]:
        return "笔已脱手"
    if not meta["turn"]:
        if abs(meta["axis_deg"] - 360) >= 18:
            return "笔身转角超差"
        if max(abs(meta[k] - 360) for k in ("end_a", "end_b")) >= 20:
            return "笔端转角超差"
        return "绕转半径过小"
    if not meta["solo"]:
        return "惯性段未过"
    return "未能接稳"


def phase(t):
    if t < -80:
        return "第二次松夹"
    if t < -70:
        return "确定退回轨迹"
    if t < -10:
        return "拇指接管"
    if t < 0:
        return "选食指拨法"
    if t < 70:
        return "食指拨出"
    if t < 290:
        return "检查惯性转动"
    if t < 540:
        return "接笔"
    return "检查稳定" if t < 1040 else "全程验收"


def panel(cam, example, turn, t):
    launch, facts, traces = example
    k = (launch + t) * facts[0]["sub"]
    im = Image.new("RGB", (WIDTH, HEIGHT), INK)
    draw = ImageDraw.Draw(im)

    def text(x, y, label, size=23, color=WHITE, align="lm"):
        draw.text((x, y), label, font=font(size), fill=color, anchor=align)

    text(28, 43, "横向余速差 1 mm/s，还能转一圈再接稳吗？", 38)
    text(
        WIDTH - 30,
        44,
        f"特选对照    {turn} / 2      ·      Wave 01      ·      MuJoCo  0.5 ms      ·      0.2× 慢放",
        22,
        GREY,
        "rm",
    )
    draw.line((28, 85, WIDTH - 32, 85), fill=HAIR, width=2)
    text(28, 122, f"起点  {facts[0]['seed']}", 25, GREY)
    for col, label in enumerate(("− 1 mm/s", "原速", "+ 1 mm/s")):
        text(LEFT + col * CELL + PIC[0] / 2, 122, label, 26, WHITE, "mm")
    for i, (meta, (trace, limit)) in enumerate(zip(facts, traces, strict=True)):
        row, col = divmod(i, 3)
        x, y = LEFT + col * CELL, 154 + row * 379
        q = trace["q"][k]
        view = cam.frame(q, *TOP).resize(PIC, resample=Image.Resampling.LANCZOS)
        im.paste(view, (x, y))
        angle = trace["rotation"][min(k, limit)]
        text(x + 442, y + 34, f"{angle:.1f}°", 24, WHITE, "rm")
        if t == 1040 or (k >= limit and limit < len(trace["q"]) - 1):
            msg = outcome(meta) if t == 1040 else "已脱手"
            draw.rounded_rectangle(
                (x + 14, y + 307, x + 197, y + 352), radius=8, fill=INK
            )
            text(x + 27, y + 329, msg, 24, TEAL if meta["ok"] else ORANGE)
        if col == 0:
            accent = (BLUE, TEAL)[row]
            text(28, y + 40, NAMES[row], 34, accent)
            text(28, y + 92, "再选拨法", 25)
            if t >= -80:
                text(28, y + 145, PREP[meta["program"]], 23, GREY)
            if t >= -10:
                text(28, y + 190, f"侧摆  {meta['index_mrad']:+g} mrad", 23)
            if t >= 0:
                text(28, y + 235, f"原速  {meta['vy_mm_s']:+.2f} mm/s", 23)
            if t == 1040:
                text(28, y + 293, f"共用拨法  {meta['available']} / 7", 22, GREY)
                text(
                    28,
                    y + 335,
                    "选中，三点全过"
                    if meta["three"]
                    else ("有解，没选中" if meta["available"] else "七种均未全过"),
                    24,
                    TEAL if meta["three"] else ORANGE,
                )
    text(28, 953, phase(t), 28, TEAL)
    text(WIDTH - 32, 953, f"{t:+d} ms", 25, WHITE, "rm")
    draw.line((LEFT, 953, WIDTH - 215, 953), fill=HAIR, width=5)
    end = LEFT + round((WIDTH - 215 - LEFT) * (t + 120) / 1160)
    draw.line((LEFT, 953, end, 953), fill=TEAL, width=5)
    text(
        28,
        1027,
        "每行使用相同指令，只改变拨出时笔的横向速度。青色为拇指，白环标记笔的一端。脱手后停止计角。",
        23,
        GREY,
    )
    return im


def movie(folder):
    items = examples(folder)
    write_csv(folder / "examples.csv", [row for _, rows, _ in items for row in rows])
    cam = Camera()

    def frames():
        for i, item in enumerate(items, 1):
            for t in range(-120, 1040, 4):
                frame = panel(cam, item, i, t).tobytes()
                yield frame
                if t in (-120, 0):
                    for _ in range(20):
                        yield frame
            frame = panel(cam, item, i, 1040).tobytes()
            for _ in range(120):
                yield frame

    try:
        save(folder / "handoff.mp4", f"{WIDTH}x{HEIGHT}", frames())
    finally:
        cam.renderer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    movie(parser.parse_args().folder)
