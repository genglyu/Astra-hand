"""Validated continuous twenty-turn Charge. First fully successful mirror pair."""

import argparse
import json

import numpy as np
from hand import ROOT, axis
from hand_film import (
    LINE,
    MUTED,
    RED,
    TEXT,
    Movie,
    Studio,
    footer,
    label,
    page,
    panel,
)
from pen_bench import signed
from pen_crosscheck import Verify, pixels
from pen_extend import replay
from pen_film import COLS, NAMES, TINTS, WIDTH
from pen_lab import BASE
from pen_policy import PERIOD, SETTLE
from pen_protocol import checksum, dump
from pen_short import BAL, EDGE, SPAN
from pen_streak import Streak
from PIL import ImageDraw
from spin import FWD

DST = BASE / "steady"
N = 20
LAST = SPAN + SETTLE + N * PERIOD
END = LAST + 720


def source():
    plan = json.loads((DST / "protocol.json").read_text())
    records = [json.loads(t) for t in (DST / "opposite.jsonl").read_text().splitlines()]
    pair = next(
        i
        for i, (a, b) in enumerate(zip(records[::2], records[1::2], strict=True))
        if a["success"] and b["success"]
    )
    c = next(k for k in plan["cases"] if k["group"] == "opposite" and k["pair"] == pair)
    weights = (EDGE, BAL, ROOT / "models/pen_steady.npz")
    for f, k in zip(weights, ("model", "probe", "steady"), strict=True):
        assert plan[k] == checksum(f)
    net, probe, steady = (dict(np.load(f)) for f in weights)
    check = Verify()
    rig = Streak(net)
    runs = []
    doc = []
    try:
        for s in (-1, 1):
            r = next(x for x in records if x["pair"] == pair and x["sign"] == s)
            row, d = rig.run_long(
                signed(c, s),
                np.array(c["x"][0]),
                c["seeds"][0],
                probe,
                N,
                steady,
                keep=True,
            )
            assert all(v == r[k] for k, v in row.items())
            pixels(d)
            u, mem, end = replay(
                net,
                probe,
                N,
                *(
                    d[k]
                    for k in ("early_pixels", "early_encoders", "pixels", "encoders")
                ),
                steady,
            )
            assert (
                np.array_equal(u, d["commands"])
                and mem == r["early"]
                and end == r["memory_out"]
            )
            check.physics(d)
            q = np.vstack([d["start"][1:30], d["approach"][:, 1:30], d["qpos"][1:]])
            assert len(q) == END + 1
            a = axis(q[:, 25:])
            p = np.column_stack([a @ FWD, -a[:, 1]])
            track = np.unwrap(np.arctan2(p[:, 1], p[:, 0])) / (2 * np.pi)
            track -= track[SPAN]
            runs.append((q, p, track, r))
            doc.append(r)
    finally:
        rig.close()
    return runs, {
        "selection": "First mirror pair that passes all twenty cycles and the brake for both signs. No intermediate placements.",
        "trajectories": doc,
        "simulation_steps_per_side": END,
        "verified_full_model": check.runs,
    }


def path(im, x, p, t, tint):
    cx = x + WIDTH - 125
    cy = 409
    d = ImageDraw.Draw(im)
    d.rounded_rectangle(
        [cx - 98, cy - 101, cx + 98, cy + 143],
        13,
        fill="#0e1924",
        outline=LINE,
        width=2,
    )
    for m in (36, 79):
        d.ellipse([cx - m, cy - m, cx + m, cy + m], outline=LINE, width=1)
    d.line([cx - 85, cy, cx + 85, cy], LINE, width=1)
    d.line([cx, cy - 85, cx, cy + 85], LINE, width=1)
    d.ellipse([cx - 9, cy - 9, cx + 9, cy + 9], fill="#51333b", outline=RED, width=1)
    shape = np.array([cx, cy]) + p[max(0, t - PERIOD) : t + 1] * [109, -109]
    if len(shape) > 1:
        d.line([tuple(v) for v in shape], tint, width=3)
    a, b = shape[-1]
    d.ellipse((a - 5, b - 5, a + 5, b + 5), fill=TEXT)
    label(im, (cx, cy + 113), "笔轴投影", 22, MUTED, anchor="mm")


def frame(studio, runs, t, rate=1):
    phase = (
        "初始夹持"
        if t < SPAN
        else "调整"
        if t < SPAN + SETTLE
        else "停稳"
        if t >= LAST
        else "连续旋转"
    )
    slow = "原速" if rate == 1 else "末圈 1/5 慢放"
    note = f"{phase}    /    {slow}    /    {t / 1000:.2f} s"
    im = page("反向配重的两支笔，各自连续转二十圈", "ENDURANCE", note, 7)
    for i, (q, p, track, r) in enumerate(runs):
        x = COLS[i]
        tint = TINTS[i]
        panel(im, (x, 157), WIDTH, 818)
        label(im, (x + 26, 199), NAMES[i], 31, tint, "Bold")
        num = max(0, min(N, (t - SPAN - SETTLE) // PERIOD))
        m = r["memory_out"] if num else r["early"] if t >= SPAN else None
        label(
            im,
            (x + WIDTH - 28, 199),
            f"估计偏心  {m:+.1f} mm" if m is not None else "等待观测",
            26,
            TEXT,
            anchor="rm",
        )
        im.paste(studio.frame(q[t]), (x + 6, 236))
        path(im, x, p, t, tint)
        label(im, (x + 31, 774), "已通过的整圈", 24, MUTED)
        label(im, (x + 238, 774), f"{num:02d} / 20", 33, tint, "Bold", mono=True)
        label(
            im,
            (x + WIDTH - 30, 774),
            f"累计转角  {track[t]:.2f} 圈"
            if t != END
            else f"停稳后质心波动  {r['com_span']:.2f} mm",
            25,
            TEXT,
            anchor="rm",
        )
        d = ImageDraw.Draw(im)
        width = (WIDTH - 60) / N
        for j in range(N):
            left = x + 30 + width * j
            d.rounded_rectangle(
                [left, 827, left + width - 5, 858],
                radius=4,
                fill=tint if num > j else LINE,
            )
            if j == num and t >= SPAN + SETTLE:
                frac = (t - SPAN - SETTLE - j * PERIOD) / PERIOD
                if frac > 0:
                    d.rectangle([left, 827, left + (width - 5) * frac, 858], fill=MUTED)
            if (j + 1) % 5 == 0 or not j:
                label(
                    im,
                    (left + (width - 5) / 2, 903),
                    str(j + 1),
                    23,
                    MUTED,
                    mono=True,
                    anchor="mm",
                )
    note = (
        "画面取自两支笔都通过的第一对样本。反向配重组共 64 次独立放笔，50 次通过，18 对双侧通过。"
        if t == END
        else "一次夹持，腕部固定。曲线记录笔轴端点在计圈平面上的投影。每圈另查接触、速度和转角，最后还需停稳。"
    )
    footer(im, note, "单目 25 Hz    /    正常重力")
    return im


def build(still):
    runs, doc = source()
    studio = Studio(WIDTH - 12, 492).view(
        eye=(0.35, 0.83, 0.54), aim=(-0.014, -0.012, 0.12), span=0.218
    )
    movie = None if still else Movie(BASE / "endurance.mp4")
    try:
        frame(studio, runs, LAST - 192).save(BASE / "endurance.png")
        frame(studio, runs, END).save(BASE / "endurance_result.png")
        if not still:
            movie.add(frame(studio, runs, 0), 60)
            for t in range(0, END, 20):
                movie.add(frame(studio, runs, t))
            movie.add(frame(studio, runs, END), 82)
            for t in range(LAST - PERIOD, LAST + 164, 4):
                movie.add(frame(studio, runs, t, 5))
            for t in range(LAST + 180, END, 20):
                movie.add(frame(studio, runs, t))
            movie.add(frame(studio, runs, END), 116)
    finally:
        studio.close()
    if movie:
        movie.close()
        dump(BASE / "endurance_source.json", doc)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--still", action="store_true")
    build(p.parse_args().still)
