"""Matched examples under an on-time grant and a denial. No invented animation."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from thumb_defer_compare import alternatives
from thumb_defer_live import edition, run
from thumb_defer_sim import data
from thumb_defer_source import DEST, camera, inputs
from thumb_movie import GREY, ORANGE, TEAL, TOP, WHITE, Camera, font
from thumb_pause_data import write_csv
from thumb_relook_movie import save
from thumb_room_motion import SHIFTS
from thumb_room_movie import (
    BLUE,
    CELL,
    HAIR,
    HEIGHT,
    INK,
    LEFT,
    ORDER,
    PIC,
    PREP,
    WIDTH,
    outcome,
)
from thumb_room_sim import EFFECTS, STEPS

PAIR = ("excluded_denied", "excluded")


def select(d, a):
    """First by seed, preferring 0.5 ms. Both grants have to alter the motion."""
    no, yes = (a[name] for name in PAIR)
    eligible = (
        yes["asked"]
        & no["asked"]
        & (yes["wait"] > 5)
        & (no["wait"] <= 5)
        & ~no["unknown"]
        & ~yes["unknown"]
        & ~no["bad"]
        & ~yes["bad"]
    )
    examples = []
    for gain in (True, False):
        want = eligible & (yes["three"] == gain) & (no["three"] != gain)
        for sub in (2, 1, 4):
            good = np.flatnonzero(want & (d["sub"] == sub))
            if len(good):
                examples.append(int(good[np.argmin(d["seed"][good])]))
                break
    return examples


def rerun(c, m, a, i):
    videos = []
    facts = []
    seed, _, _, sub, _, _ = c
    for row, name in enumerate(PAIR):
        for k in ORDER:
            # Grant the same request at r or deny it then. No physical fork
            # or branch scores are accessible to these independent runs.
            r, s, path = run(c, m, name, STEPS[k], keep=True)
            assert r["sent"] == -20 and r["arrived"] == 0 and r["permit"] == row
            assert r["status"] == "launched" and r["wait"] == a[name]["wait"][i]
            assert (
                r["program"] == a[name]["program"][i]
                and r["finger"] == a[name]["finger"][i]
            )
            np.testing.assert_array_equal(
                [r[f] for f in EFFECTS], a[name]["score"][i, k]
            )
            escaped = np.flatnonzero(
                np.linalg.norm(path["q"][:, 22:25] - path["pivot"], axis=1) > 0.12
            )
            end = int(escaped[0]) if escaped.size else len(path["q"]) - 1
            facts.append(
                {
                    "seed": seed,
                    "sub": sub,
                    "grant": row,
                    "r": r["r"],
                    "wait": r["wait"],
                    "launch": s.launch,
                    "delta": STEPS[k],
                    "method": r["method"],
                    "program": s.program,
                    "finger": s.finger,
                    "shift_mrad": SHIFTS[s.finger],
                    "three": int(a[name]["three"][i]),
                    "vy": a[name]["vy"][i],
                    "escaped": int(bool(escaped.size)),
                    "axis_deg": path["rotation"][end],
                    "end_a": path["endpoint"][end, 0],
                    "end_b": path["endpoint"][end, 1],
                    "output": r["output"],
                    **{f: r[f] for f in EFFECTS},
                }
            )
            videos.append((path, end))
    r = facts[0]["r"]
    common = (r + min(f["wait"] for f in facts)) * sub
    for n, (path, _) in enumerate(videos):
        np.testing.assert_array_equal(
            path["q"][: common + 1], videos[0][0]["q"][: common + 1]
        )
        np.testing.assert_array_equal(path["ctrl"], videos[n // 3 * 3][0]["ctrl"])
    assert not np.array_equal(videos[0][0]["ctrl"], videos[3][0]["ctrl"])
    return facts, videos


def phase(t, w):
    if t < 0:
        return "仍在夹持"
    if t < w:
        return "延长夹持"
    if t < w + 120:
        return "松夹与退回"
    if t < w + 190:
        return "拨出"
    if t < w + 410:
        return "惯性段"
    if t < w + 1160:
        return "接回与验收"
    return "验收结束"


def panel(cam, item, t):
    facts, videos = item
    first = facts[0]
    sub = first["sub"]
    r = first["r"]
    im = Image.new("RGB", (WIDTH, HEIGHT), INK)
    draw = ImageDraw.Draw(im)

    def label(x, y, msg, size=23, color=WHITE, align="lm"):
        draw.text((x, y), msg, font=font(size), fill=color, anchor=align)

    label(26, 43, "同一次申请，延长夹持能帮上忙吗？", 36)
    label(
        WIDTH - 25,
        43,
        f"特选起点  {first['seed']}     ·     MuJoCo  {1 / sub:g} ms     ·     Wave 01 右手",
        23,
        GREY,
        "rm",
    )
    draw.line((26, 83, WIDTH - 26, 83), fill=HAIR, width=2)
    label(26, 120, "拨出时的横向扰动", 24, GREY)
    for j, title in enumerate(("− 1 mm/s", "原速", "+ 1 mm/s")):
        label(LEFT + CELL * j + PIC[0] / 2, 120, title, 25, WHITE, "mm")
    for n, (meta, (tr, end)) in enumerate(zip(facts, videos, strict=True)):
        row, col = divmod(n, 3)
        x, y = LEFT + CELL * col, 150 + 379 * row
        k = min((r + t) * sub, len(tr["q"]) - 1)
        frame = cam.frame(tr["q"][k], *TOP).resize(
            PIC, resample=Image.Resampling.LANCZOS
        )
        im.paste(frame, (x, y))
        if t >= meta["wait"] + 120:
            angle = tr["rotation"][min(k, end)]
            label(x + 441, y + 32, f"{angle:.1f}°", 24, WHITE, "rm")
        done = k == len(tr["q"]) - 1
        if done or (meta["escaped"] and k >= end):
            msg = outcome(meta) if done else "笔已脱手"
            draw.rounded_rectangle(
                (x + 11, y + 305, x + 207, y + 353), radius=8, fill=INK
            )
            label(x + 25, y + 329, msg, 23, TEAL if meta["ok"] else ORANGE)
        if col:
            continue
        w = meta["wait"]
        accent = TEAL if row else BLUE
        title = ("批准延长" if row else "维持原额度") if t >= 0 else "等待答复"
        label(26, y + 36, title, 32, accent)
        label(26, y + 84, phase(t, w), 24)
        if t >= w:
            label(26, y + 130, f"松夹   +{w} ms", 24, GREY)
        if t >= w + 40:
            label(26, y + 175, PREP[meta["program"]], 23, GREY)
        if t >= w + 110:
            label(26, y + 219, f"食指侧摆  {meta['shift_mrad']:+g} mrad", 23)
        if t >= w + 120:
            label(26, y + 265, f"拨出   +{w + 120} ms", 23, GREY)
        if done:
            label(
                26,
                y + 323,
                "三点全过" if meta["three"] else "未能三点全过",
                26,
                TEAL if meta["three"] else ORANGE,
            )
    label(
        26, 948, "申请延长" if t < 0 else ("答复到达" if t == 0 else "相对原定松夹"), 25
    )
    x2 = WIDTH - 216
    draw.line((LEFT, 948, x2, 948), fill=HAIR, width=6)
    pos = LEFT + round((x2 - LEFT) * (t + 20) / 1200)
    draw.line((LEFT, 948, pos, 948), fill=TEAL, width=6)
    label(WIDTH - 26, 948, f"{t:+d} ms", 25, WHITE, "rm")
    speed = "0.05×" if t < 20 else "0.2×"
    label(
        26,
        1021,
        "提前 20 ms 申请，原定松夹时答复。每行三次用同一套指令，青色为拇指，白环标记笔的一端。",
        23,
        GREY,
    )
    label(WIDTH - 26, 1021, speed + " 慢放", 23, GREY, "rm")
    return im


def movie(folder, out):
    camera()
    d = data(folder / "test.npz")
    a = alternatives(folder, d, data(folder / "test_view.npz"))
    indices = select(d, a)
    if not indices:
        raise ValueError("no matching change to illustrate")
    work = inputs(folder, "test")
    m = edition(folder, "excluded")[0]
    items = [rerun(work[i][0], m, a, i) for i in indices]
    write_csv(out / "examples.csv", [f for facts, _ in items for f in facts])
    cam = Camera()

    def frames():
        for item in items:
            for t in [*range(-20, 20), *range(20, 1181, 4)]:
                picture = panel(cam, item, t).tobytes()
                repeat = {-20: 20, 0: 30, 1180: 105}.get(t, 1)
                for _ in range(repeat):
                    yield picture

    try:
        save(out / "hold.mp4", f"{WIDTH}x{HEIGHT}", frames())
    finally:
        cam.renderer.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path, nargs="?", default=DEST)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    movie(args.folder, args.out or args.folder)
