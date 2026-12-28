"""Synchronized movie of the first mirrored pair, rendered from replay-verified tapes."""

import argparse
import json
from pathlib import Path

import numpy as np
from hand import ROOT
from hand_film import (
    AMBER,
    BLUE,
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
from pen_again import AGAIN_FRAMES
from pen_judge import digest
from pen_policy import FRAME_TIMES, PERIOD, SETTLE
from pen_protocol import checksum, dump
from PIL import Image, ImageDraw
from spiral_spin import END, MAIN, MS, OUT, SPAN

REPORT = ROOT / "reports/spiral"
NAMES = ("原手", "直接加装", "加装后标定补偿")
COLORS = (BLUE, AMBER, TEAL)
W, H = 580, 450


def read(folder, s, m):
    base = folder / "trials" / f"opposite_000_{s:+}_{m}"
    row = json.loads(base.with_suffix(".json").read_text())
    trace = base.with_suffix(".npz")
    assert checksum(trace) == row["trace_sha256"] and row["full_replay"]
    with np.load(trace) as tape:
        q = tape["qpos"]
        effort = np.r_[0, np.cumsum(np.square(tape["motor"]).sum(1)) * 0.001]
        assert len(q) == len(effort) == MS + 1 and digest(q) == row["state_sha256"]
        assert abs(effort[-1] - row["session"]["effort_Nm2s"]) < 1e-10
        stamps = np.r_[
            0,
            20,
            60,
            SPAN + FRAME_TIMES[1:],
            SPAN + END + AGAIN_FRAMES,
            SPAN + 2 * END + AGAIN_FRAMES,
        ]
        frames = np.concatenate(
            [tape["early_rgb"], tape["rgb"][1:], *tape["extra_rgb"]]
        )
        assert len(frames) == len(stamps) and np.all(np.diff(stamps) > 0)
        rgb = [
            Image.fromarray(i).resize((148, 111), Image.Resampling.LANCZOS)
            for i in frames
        ]
    return row, q, effort, stamps, rgb


def result(attempt):
    if attempt["qualified"]:
        return "五圈停稳", TEAL
    if attempt["slip"]:
        return "失去支撑", RED
    if not attempt["admissible"]:
        return "前序越界", RED
    if attempt["five"]:
        return "停笔未过", AMBER
    if any(s.startswith("radius_") for s in attempt["reasons"]):
        return "投影过小", AMBER
    return "圈数未过", AMBER


def draw(studio, group, s, t):
    i = max(0, min(2, (t - SPAN) // END))
    cur = t - SPAN - i * END
    n = max(0, min(5, (cur - SETTLE) // PERIOD))
    state = (
        "探测"
        if t < SPAN
        else "起转"
        if cur < SETTLE
        else "刹停"
        if n == 5
        else f"转动 {n + 1}/5"
    )
    if t == MS:
        state = "结束"
    im = page(
        f"同一支笔，连续三次尝试    /    偏心 {s * 14:+} mm",
        "PEN   /   SPIRAL",
        f"第 {i + 1} 次     ·     {state}     ·     {t / 1000:.2f} s",
        1 if s < 0 else 2,
    )
    for j, (row, q, effort, stamps, frames) in enumerate(group):
        attempts = row["attempts"]
        x = 60 + 608 * j
        tint = COLORS[j]
        panel(im, (x, 160), 588, 815)
        label(im, (x + 21, 203), NAMES[j], 31, tint, "Bold")
        done = sum(
            int(a["qualified"])
            for k, a in enumerate(attempts)
            if t >= SPAN + (k + 1) * END
        )
        label(im, (x + 566, 203), f"通过  {done} / 3", 24, TEXT, anchor="rm")
        im.paste(studio.frame(q[t]), (x + 4, 244))
        idx = int(np.searchsorted(stamps, t - 20, side="right") - 1)
        if idx >= 0:
            im.paste(frames[idx], (x + 14, 566))
            ImageDraw.Draw(im).rectangle(
                (x + 13, 565, x + 162, 677), outline=LINE, width=2
            )
            label(im, (x + 17, 549), f"单目  {stamps[idx] * 0.001:.2f} s", 18, MUTED)
        label(im, (x + 22, 740), "累计电机出力", 24, MUTED)
        label(im, (x + 566, 740), f"{effort[t]:.2f}  N²·m²·s", 25, TEXT, anchor="rm")
        d = ImageDraw.Draw(im)
        d.line([x + 21, 779, x + 566, 779], fill=LINE, width=5)
        d.line([x + 21, 779, x + 21 + 545 * t / MS, 779], fill=tint, width=5)
        for k, a in enumerate(attempts):
            cx = x + 105 + 189 * k
            complete = t >= SPAN + (k + 1) * END
            active = k == i and t < MS
            valid = min(n, a["turns"]) if active else a["turns"] if complete else 0
            msg, c = (
                result(a)
                if complete
                else ("进行中", tint)
                if active
                else ("待起转", MUTED)
            )
            label(im, (cx, 820), f"第 {k + 1} 次", 21, MUTED, anchor="mm")
            for circle in range(5):
                bx = cx - 55 + circle * 24
                fill = tint if circle < valid else LINE
                d.rounded_rectangle((bx, 854, bx + 15, 864), radius=3, fill=fill)
            label(im, (cx, 912), msg, 24, c, "Medium", anchor="mm")
    footer(
        im,
        "00 号手   ·   每条短线代表一圈连续通过   ·   成功还需停稳   ·   指令仅来自单目和关节反馈",
        "固定腕   /   原速   /   正常重力",
    )
    return im


def run(o):
    o.out.mkdir(exist_ok=True, parents=True)
    studio = Studio(W, H).view(
        eye=(0.35, 0.83, 0.54), aim=(0.012, -0.019, 0.12), span=0.235
    )
    movie = None if o.still else Movie(o.out / "pen.mp4")
    manifest = []
    try:
        for s in (-1, 1):
            group = [read(o.folder, s, m) for m in MAIN]
            for row, q, *_ in group:
                assert np.array_equal(q[0], group[0][1][0])
                assert (
                    row["attempts"][0]["initial_frame"]
                    == group[0][0]["attempts"][0]["initial_frame"]
                )
                manifest.append(
                    {
                        k: row[k]
                        for k in (
                            "group",
                            "pair",
                            "sign",
                            "mode",
                            "seed",
                            "trace_sha256",
                            "state_sha256",
                        )
                    }
                )
            for t in (5160, MS):
                image = draw(studio, group, s, t)
                image.save(o.out / f"pen_{s:+}_{t}.png")
                if o.still:
                    image.resize((960, 540)).save(OUT / f"draft{s}_{t}.png")
            if movie:
                movie.add(draw(studio, group, s, 0), 40)
                for t in range(0, MS, 20):
                    movie.add(draw(studio, group, s, t))
                    if t % 2000 == 0:
                        print(s, t, flush=True)
                movie.add(draw(studio, group, s, MS), 100)
    finally:
        studio.close()
    if movie:
        movie.close()
    dump(o.out / "film.json", manifest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=REPORT)
    p.add_argument("--folder", type=Path, default=OUT / "bench")
    p.add_argument("--still", action="store_true")
    run(p.parse_args())
