"""Two mirrored pens, including unsuccessful attempts. All motion comes from the scored traces."""

import argparse
import json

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
from pen_bench import records, table
from pen_judge import EDGE, TICKS, Trial, digest
from pen_lab import BASE, axis
from pen_policy import END, FRAME_TIMES, PERIOD, SETTLE
from pen_protocol import TEST, checksum, dump
from PIL import Image, ImageDraw
from spin import FWD

SIGNS = (-1, 1)
WIDTH = 886
COLS = (60, 974)
TINTS = (BLUE, AMBER)
NAMES = ("A     蓝端偏重", "B     黄端偏重")


def take(folder, group, k, sign, i, row, engine, plan):
    # Replay nonzero pair indices from raw inputs. Never change an action for filming.
    source = folder / "adaptive" / f"sample_{group}_{sign:+d}_{i}.npz"
    if k == 0:
        with np.load(source) as src:
            data = dict(src)
    else:
        case = plan[group, k]
        stats, data = engine.run(
            row["z"],
            np.asarray(case["x"][i]),
            case["seeds"][i],
            row["memory_in"],
            frames=True,
            pre_ms=case["pre_ms"][i],
        )
        assert stats["success"] == row["success"]
    assert row["actions_sha256"] == digest(data["commands"])
    a = axis(data["qpos"][:, 25:29])
    turns = np.unwrap(np.arctan2(-a[:, 1], a @ FWD)) / (2 * np.pi)
    data["turns"] = turns - turns[0]
    return row, data


def select(rows, group, hop):
    pairs = sorted({k for g, k, _, _ in rows if g == group})
    if group == "in_grip":
        pairs = pairs[: len(pairs) // 2]
    for need_fail in [True, False]:
        for k in pairs:

            def success(i, sg, k=k):
                return rows[group, k, sg, i]["hop_success" if hop else "success"]

            if need_fail and any(success(0, s) for s in SIGNS):
                continue
            if all(any(success(i, s) for i in (1, 2)) for s in SIGNS):
                return k
    return 0


def info(demo, t, hop):
    row, data = demo
    if t < 0:
        return "合指夹住", MUTED
    if t < SETTLE:
        if "free" in data:
            if data["free"][t]:
                return "腾空" if hop else "暂时脱离", AMBER
            if data["pair_contact"][t]:
                return "双指接触", TEAL
            return "单侧接触", MUTED
        return "接笔与调整", MUTED
    if t == END:
        if row["success"] and (not hop or row["hop"]):
            return "五圈并停稳", TEAL
        if hop and not row["hop"]:
            return "抛接未达标", RED
        if row["five"]:
            return "五圈后未停稳", RED
        if row["slip"]:
            return "未能保持", RED
        reason = row["reasons"][0].split("_")[0]
        return {
            "radius": "转动半径不足",
            "speed": "关节速度超限",
            "penetration": "接触过深",
            "support": "接触不足",
            "mean": "平均半径不足",
            "local": "单圈角度偏差",
            "cumulative": "累计角度偏差",
        }.get(reason, "未通过"), RED
    k = min(5, (t - SETTLE) // PERIOD)
    if row["turns"] < k:
        return "本次未通过", RED
    if k >= 5:
        return "制动与停稳", TEAL
    return f"第 {k + 1} 圈", TEXT


def draw_panel(im, x, studio, demo, side, t, hop, slow):
    row, data = demo
    panel(im, (x, 157), WIDTH, 820)
    hue = TINTS[side]
    label(im, (x + 28, 198), NAMES[side], 31, hue, "Bold")
    label(
        im,
        (x + WIDTH - 28, 199),
        f"实际偏心  {row['z'][1]:+.0f} mm",
        26,
        MUTED,
        anchor="rm",
    )
    q = (
        data["qpos"][t]
        if t >= 0
        else data["approach"][max(0, len(data["approach"]) + t - 1), 1:30]
    )
    im.paste(studio.frame(q), (x + 6, 234))
    if t < 0:
        label(im, (x + 27, 276), "统一闭合指令", 22, MUTED)
    elif not slow:
        idx = max(0, int(np.searchsorted(FRAME_TIMES, t - 20, side="right") - 1))
        patch = Image.fromarray(data["rgb"][idx]).resize(
            (188, 141), Image.Resampling.LANCZOS
        )
        im.paste(patch, (x + 24, 623))
        d = ImageDraw.Draw(im)
        d.rectangle((x + 23, 622, x + 212, 764), outline=LINE, width=2)
        label(im, (x + 24, 600), f"单目输入  {FRAME_TIMES[idx]} ms", 19, MUTED)
    if t >= 0 and slow:
        ms = int(row.get("flight_ms", 0))
        duration = min(ms, max(0, t - int(row.get("lift_ms") or 0)))
        label(im, (x + 28, 274), f"连续脱离  {duration} ms", 27, hue, "Medium")
        if t >= int(row.get("touch_ms") or 250):
            what = "上升" if hop else "下落"
            height = row["rise_mm" if hop else "fall_mm"]
            label(im, (x + 28, 321), f"{what}  {height:.2f} mm", 23, MUTED)
    start = row["memory_in"]
    now = row["memory_out"] if t >= SETTLE + PERIOD else start
    label(im, (x + 28, 831), "端侧估计", 23, MUTED)
    label(
        im, (x + 169, 831), "未知" if now is None else f"{now:+.1f} mm", 30, hue, "Bold"
    )
    status, color = info(demo, t, hop)
    label(im, (x + WIDTH - 28, 831), status, 30, color, "Bold", anchor="rm")
    dt = ImageDraw.Draw(im)
    for k, end in enumerate(TICKS):
        begin = end - PERIOD
        frac = float(np.clip((t - begin) / PERIOD, 0, 1))
        xa = x + 29 + 132 * k
        dt.rounded_rectangle((xa, 893, xa + 120, 906), radius=5, fill=LINE)
        tint = hue if frac < 1.0 else TEAL if k < row["turns"] else RED
        if frac > 0:
            dt.rounded_rectangle(
                (xa, 893, xa + int(120 * frac), 906), radius=5, fill=tint
            )
        label(im, (xa + 60, 936), f"{k + 1}", 21, MUTED, anchor="mm", mono=True)
    complete = min(row["turns"], int((TICKS <= t).sum()))
    label(im, (x + WIDTH - 28, 903), f"{complete} / 5", 34, TEXT, "Medium", anchor="rm")


def slide(demo, studio, group, i, t, hop, slow=False):
    grip = group == "in_grip"
    title = (
        "指间微抛后连续转笔"
        if hop
        else "已夹住的笔，调整握姿再起转"
        if grip
        else "同样外观，配重方向相反"
    )
    if slow:
        title = "微抛与回夹" if hop else "松指与回夹"
    rate = "1/20 慢放" if slow else "原速"
    im = page(
        title,
        "FINGER CHARGE",
        f"尝试  {i + 1} / 3     ·     {rate}     /     {t:+05d} ms",
        1,
    )
    for side, take_i in enumerate(demo):
        draw_panel(im, COLS[side], studio, take_i, side, t, hop, slow)
    if t <= 0:
        msg = (
            "每次从新的随机握姿开始，配重方向保持不变。更换物体时清空记忆。"
            if not i
            else "重新放笔，只带入上一次估计的有符号偏心距离。"
        )
    elif slow:
        msg = "回放按物理接触判定脱离。控制器在前 240 ms 执行同一段已发出的关节指令。"
    elif t == END:
        msg = "绿色表示连续合格的圈数。连续五圈后还须制动，最后半秒质心位移范围小于 2 mm，角度波动小于 7°。"
    else:
        msg = "固定手腕。已知色环位置，未知配重、质量和摩擦。首圈完成时更新估计，用于后四圈和下次尝试。"
    footer(im, msg, "RGB 25 Hz   /   指令 500 Hz")
    return im


def build(hop=False, group="opposite", still=False, pair=None):
    folder = BASE / "mini" if hop else TEST
    model = ROOT / "models/pen_hop.npz" if hop else EDGE
    stem = "hop" if hop else "grip" if group == "in_grip" else "spin"
    if hop:
        group = "in_grip"
    meta = json.loads((folder / "adaptive/config.json").read_text())
    assert meta["model_sha256"] == checksum(model)
    rows = table(records(folder, "adaptive"))
    plan = {
        (r["group"], r["pair"]): r
        for r in json.loads((folder / "protocol.json").read_text())["cases"]
    }
    k = select(rows, group, hop) if pair is None else pair
    engine = Trial(dict(np.load(model)))
    try:
        demos = [
            [
                take(folder, group, k, s, i, rows[group, k, s, i], engine, plan)
                for s in SIGNS
            ]
            for i in range(3)
        ]
    finally:
        engine.close()
    print(group, k, [[r["success"] for r, _ in p] for p in demos], flush=True)
    studio = Studio(WIDTH - 12, 552)
    camera = {"eye": (0.35, 0.83, 0.54), "aim": (0.012, -0.019, 0.114), "span": 0.243}
    close = {"eye": (-0.26, -0.91, 0.37), "aim": (0.012, -0.023, 0.143), "span": 0.113}
    out = None if still else Movie(BASE / (stem + ".mp4"))
    try:
        studio.view(**camera)
        slide(demos[1], studio, group, 1, 1280, hop).save(BASE / (stem + ".png"))
        if group == "in_grip":
            studio.view(**close)
            slide(demos[0], studio, group, 0, 75 if hop else 14, hop, True).save(
                BASE / (stem + "_slow.png")
            )
        if still:
            return
        for i, demo in enumerate(demos):
            studio.view(**camera)
            pre = demo[0][0]["pre_ms"]
            out.add(slide(demo, studio, group, i, -pre, hop), 60)
            if pre:
                for t in range(-pre, 0, 20):
                    out.add(slide(demo, studio, group, i, t, hop))
            for t in range(0, END, 20):
                out.add(slide(demo, studio, group, i, t, hop))
            out.add(slide(demo, studio, group, i, END, hop), 85)
            if i == 0 and pre:
                studio.view(**close)
                for t in range(165 if hop else 95):
                    out.add(slide(demo, studio, group, i, t, hop, True))
                out.add(slide(demo, studio, group, i, 240, hop, True), 48)
    finally:
        studio.close()
    out.close()
    dump(
        BASE / (stem + "_source.json"),
        {
            "group": group,
            "pair": k,
            "model": meta["model_sha256"],
            "selection": "First paired example with two initial failures and later successes when available. All three attempts shown.",
            "rows": [[r for r, _ in p] for p in demos],
        },
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hop", action="store_true")
    ap.add_argument("--group", choices=("opposite", "in_grip"), default="opposite")
    ap.add_argument("--still", action="store_true")
    ap.add_argument("--pair", type=int)
    args = ap.parse_args()
    build(args.hop, args.group, args.still, args.pair)
