"""One physically continuous run, including a failed first attempt and two restarts."""

import argparse
import json

import mujoco as mj
import numpy as np
from hand_film import (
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
from pen_bench import signed
from pen_film import COLS, NAMES, TINTS, WIDTH
from pen_judge import digest
from pen_lab import BASE, axis, plant
from pen_policy import FRAME_TIMES, PERIOD, SETTLE
from pen_protocol import checksum, dump
from pen_retry import BAL, EDGE, END, OUT, RESTART, SPAN, audit, take, verify_row
from pen_short import Short
from PIL import Image, ImageDraw
from spin import FWD

DURATION = SPAN + 3 * END


def original(pair):
    folder = OUT / "carry"
    plan = json.loads((OUT / "protocol.json").read_text())
    case = next(
        r for r in plan["cases"] if r["group"] == "opposite" and r["pair"] == pair
    )
    rows = [json.loads(t) for t in (folder / "results.jsonl").read_text().splitlines()]
    net, ctrl, probe = (dict(np.load(p)) for p in (EDGE, RESTART, BAL))
    assert all(checksum(p) == plan["weights"][p.stem] for p in (EDGE, RESTART, BAL))
    rig = Short(net)
    model = plant(full=True, audit=False)
    d = mj.MjData(model)
    result = []
    proof = []
    try:
        for sign in (-1, 1):
            old = next(
                r
                for r in rows
                if r["group"] == "opposite" and r["pair"] == pair and r["sign"] == sign
            )
            rec, trace = take(
                rig,
                ctrl,
                probe,
                signed(case, sign),
                np.asarray(case["x"][0]),
                case["seeds"][0],
                "carry",
                True,
            )
            assert old["attempts"] == rec["attempts"]
            commands = verify_row(net, ctrl, probe, old, trace)
            audit(model, d, trace, commands)
            q = trace["qpos"]
            a = axis(q[:, 25:])
            radius = np.hypot(a @ FWD, a[:, 1])
            t = np.r_[
                0,
                20,
                60,
                SPAN + FRAME_TIMES[1:],
                SPAN + END + AGAIN_FRAMES,
                SPAN + 2 * END + AGAIN_FRAMES,
            ]
            rgb = np.concatenate(
                [trace["early_rgb"], trace["rgb"][1:], *trace["extra_rgb"]]
            )
            assert (
                len(rgb) == len(t) and len(q) == DURATION + 1 and np.all(np.diff(t) > 0)
            )
            result.append((old["attempts"], q, radius, t, rgb))
            proof.append(
                {
                    "pair": pair,
                    "group": "opposite",
                    "sign": sign,
                    "selection": "Pair 1 is the first mirror pair with a missed first attempt, both pens then complete two restarts. Pair 0 is available as a separate replay.",
                    "hash": digest(commands),
                    "qualified": [r["qualified"] for r in old["attempts"]],
                    "timestamps": t.tolist(),
                    "simulation_steps": DURATION,
                }
            )
    finally:
        rig.close()
    return result, proof


def plot(im, x, rad, t, errors):
    d = ImageDraw.Draw(im)
    left = x + 30
    right = x + WIDTH - 30
    y = 878

    def px(k):
        return left + int((right - left) * k / DURATION)

    def py(v):
        return y - int(100 * min(v, 0.78))

    d.rectangle([left, py(0.08), right, y], fill="#51333b")
    d.line([left, py(0.08), right, py(0.08)], RED, 1)
    for i in range(3):
        start = SPAN + i * END
        d.line([px(start), y - 77, px(start), y + 5], LINE, 2)
        state = t >= start + END
        color = TEAL if state and errors[i]["qualified"] else RED if state else MUTED
        title = f"第 {i + 1} 次"
        if state:
            title += "  合格" if errors[i]["qualified"] else "  未通过"
        label(im, (px(start + END // 2), 921), title, 25, color, anchor="mm")
    indices = np.arange(0, t + 1, 5)
    if len(indices) > 1:
        d.line(list(zip(map(px, indices), map(py, rad[indices]), strict=True)), TEAL, 2)
    for start in range(0, t, 10):
        if min(rad[start : min(start + 10, t + 1)]) < 0.08:
            c = px(start)
            d.ellipse([c - 4, y - 9, c + 5, y + 1], fill=RED)
    d.line([px(t), y - 76, px(t), y + 5], TEXT, 2)


def frame(studio, records, t):
    i = int(np.clip((t - SPAN) // END, 0, 2))
    cur = t - SPAN - i * END
    done = t == DURATION
    title = "只放一次笔，停稳后重新起转"
    stage = (
        "夹持探测"
        if cur < 0
        else "重新起转"
        if i and cur < SETTLE
        else "调整"
        if cur < SETTLE
        else "停稳"
        if cur >= SETTLE + 5 * PERIOD
        else f"第 {1 + (cur - SETTLE) // PERIOD} 圈"
    )
    note = f"第 {i + 1} 次    /    {stage}    /    {t / 1000:.2f} s"
    if done:
        note = "原速回放    /    同一对笔    /    共 10.16 s"
    im = page(title, "RESTART", note, 5)
    for side, (rows, q, radius, stamps, frames) in enumerate(records):
        x = COLS[side]
        tint = TINTS[side]
        panel(im, (x, 157), WIDTH, 818)
        label(im, (x + 28, 199), NAMES[side], 31, tint, "Bold")
        value = (
            rows[0]["memory_out"]
            if t >= SPAN + SETTLE + PERIOD
            else rows[0]["memory_in"]
            if t >= SPAN
            else None
        )
        text = f"估计偏心  {value:+.1f} mm" if value is not None else "尚未估计"
        label(im, (x + WIDTH - 28, 199), text, 26, TEXT, anchor="rm")
        im.paste(studio.frame(q[t]), (x + 6, 233))
        idx = max(0, np.searchsorted(stamps, t - 20, "right") - 1)
        image = Image.fromarray(frames[idx]).resize(
            (184, 138), Image.Resampling.LANCZOS
        )
        im.paste(image, (x + 26, 554))
        ImageDraw.Draw(im).rectangle([x + 25, 553, x + 210, 692], outline=LINE, width=2)
        label(im, (x + 26, 531), "最近单目输入", 19, MUTED)
        label(im, (x + 28, 751), "笔轴投影半径", 22, MUTED)
        label(im, (x + WIDTH - 28, 751), "红区内计圈不可靠", 22, MUTED, anchor="rm")
        plot(im, x, radius, t, rows)
    if done:
        note = "全组 96 次独立放笔，95 次在三轮内合格，65 次三轮均合格。画面选自有过失败的第 2 对样本。"
    elif t >= SPAN + SETTLE + 4 * PERIOD:
        note = "左侧第 1 次转动中投影半径过小。控制器继续按原时序运行，停下后仍握着同一支笔。"
    else:
        note = "外观相同，偏心分别为 −14 与 +14 mm。全程只用一台相机和关节角，计圈结果不反馈给控制器。"
    footer(im, note, "固定腕    /    正常重力")
    return im


def build(still):
    records, doc = original(1)
    studio = Studio(WIDTH - 12, 486).view(
        eye=(0.35, 0.83, 0.54), aim=(0.012, -0.019, 0.12), span=0.22
    )
    out = None if still else Movie(BASE / "retry.mp4")
    try:
        frame(studio, records, 5160).save(BASE / "retry.png")
        frame(studio, records, DURATION).save(BASE / "retry_result.png")
        if not still:
            out.add(frame(studio, records, 0), 65)
            for t in range(0, DURATION, 20):
                out.add(frame(studio, records, t))
            out.add(frame(studio, records, DURATION), 145)
    finally:
        studio.close()
    if out:
        out.close()
        dump(BASE / "retry_source.json", {"recordings": doc})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--still", action="store_true")
    build(p.parse_args().still)
