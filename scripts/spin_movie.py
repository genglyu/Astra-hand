"""Plate a real-time motor run. Only the frames in the highlighted sampling windows reach the policy."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import argparse
import json

import numpy as np
from lab_movie import LIGHT, MINT, MUTED, encode, layout
from PIL import Image
from spin import CACHE, DIR, GROUPS, PERIOD, SETTLE
from spin_camera import VIEW
from stage_movie import clean, panel

NAMES = ("拇指", "食指", "中指", "无名指", "小指")
PLATE = {"lower": "orbit", "upper": "orbit_side", "feedback": "orbit_feedback"}


def data(key):
    with np.load(DIR / f"{key}.npz") as z:
        d = dict(z)
    r = json.loads((DIR / f"{key}.json").read_text())
    assert r["passed"] and r["goal"] == r["valid_turns"]
    return r, d


def capture(key):
    from optics import Renderer

    _r, d = data(key)
    rig = Renderer()
    try:
        times = d["exposure_ms"].ravel()
        dest = CACHE / f"live_{key}"
        dest.mkdir(parents=True, exist_ok=True)
        for t in range(0, len(d["ctrl"]), 40):
            ix = np.searchsorted(times, t)
            if ix < len(times) and times[ix] == t:
                frame = d["frames"][ix]
            else:
                frame = rig.image(d["qpos"][t], VIEW, dense=True)[0]
            Image.fromarray(frame).resize((304, 228), Image.Resampling.LANCZOS).save(
                dest / f"{t}.png"
            )
    finally:
        rig.close()


def work(d):
    dq = np.diff(d["qpos"][:, :22], axis=0)
    raw = np.maximum(0.0, dq * d["torque_nm"])
    per = np.column_stack([raw[:, sl].sum(1) for sl in GROUPS])
    return np.vstack([np.zeros(5), np.cumsum(per, axis=0)])


def frame(key, t, r, d, energy):
    base = clean(PLATE[key], t)
    stop = SETTLE + PERIOD * r["goal"]
    panel(base, 38, 34, 396, 144)
    panel(base, 1200, 34, 1562, 170)
    panel(base, 1245, 545, 1562, 844)
    panel(base, 38, 526, 382, 844)
    draw, put = layout(base)
    draw.rounded_rectangle([60, 59, 66, 118], 3, fill=MINT)
    put(
        85,
        70,
        "单目连续转笔" if key != "feedback" else "单目预测纠偏",
        30,
        LIGHT,
        "bold",
    )
    put(85, 112, "WAVE 01   /   MUJOCO", 18, MUTED, "mono")
    put(370, 71, "原速", 19, MINT, "bold", "rm")
    put(370, 111, "1×", 18, MINT, "mono", "rm")
    put(1227, 65, "笔轴绕转", 19, MUTED)
    put(1536, 65, f"{t / 1000:05.2f} s", 20, MUTED, "mono", "rm")
    angle = d["winding"][t] - d["winding"][0]
    put(1224, 118, f"{angle:.2f}", 44, MINT, "mono")
    put(1537, 122, f"/ {r['goal']} 圈", 22, LIGHT, "regular", "rm")
    draw.rounded_rectangle((1228, 153, 1536, 157), 2, fill="#3d5262")
    ratio = min(1.0, max(0.0, angle / r["goal"]))
    if ratio > 0.0:
        draw.rounded_rectangle((1228, 153, 1228 + 308 * ratio, 157), 2, fill=MINT)
    put(1270, 580, "五指正机械功", 21, LIGHT, "bold")
    put(1536, 580, "J / 圈", 17, MUTED, "regular", "rm")
    k = min(t, stop)
    x = energy[k] - energy[max(k - PERIOD, SETTLE)] if k >= SETTLE else np.zeros(5)
    for j, (label, v) in enumerate(zip(NAMES, x)):
        y = 626 + j * 38
        tone = MINT if v > 0.002 else "#7892a4"
        put(1271, y, label, 18, LIGHT if v > 0.002 else MUTED)
        draw.rounded_rectangle([1342, y - 4, 1462, y + 4], 4, fill="#334557")
        if v > 0.0005:
            draw.rounded_rectangle(
                [1342, y - 4, 1342 + 120 * min(1.0, v / 0.62), y + 4], 4, fill=tone
            )
        put(1537, y, f"{v:.3f}", 17, tone, "mono", "rm")
    put(1271, 819, "最近一圈的关节正功", 16, MUTED)
    put(58, 557, "单目相机", 20, LIGHT, "bold")
    put(362, 557, "25 Hz", 18, MUTED, "mono", "rm")
    stamp = (t - 20) // 40 * 40
    times = d["exposure_ms"].ravel()
    i = np.searchsorted(times, stamp)
    update = i < len(times) and times[i] == stamp and d["accepted"].ravel()[i]
    path = CACHE / f"live_{key}" / f"{stamp}.png"
    if stamp >= 0 and path.exists():
        with Image.open(path) as im:
            base.paste(im, (58, 580))
    elif stamp >= times[0]:
        selected = np.searchsorted(times, stamp, side="right") - 1
        base.paste(
            Image.fromarray(d["frames"][selected]).resize(
                (304, 228), Image.Resampling.LANCZOS
            ),
            (58, 580),
        )
    else:
        draw.rectangle([58, 580, 361, 807], fill="#000000")
        put(210, 694, "等待首帧", 18, MUTED, "regular", "mm")
    if update:
        draw.rectangle((57, 579, 362, 808), outline=MINT, width=2)
    phase = (
        "起手"
        if t < SETTLE
        else "收笔"
        if t > stop and t - stop < 220
        else "停稳"
        if t >= stop + 220
        else "转动"
    )
    put(
        58,
        825,
        "用于纠偏"
        if update and stamp < times[-3]
        else "采样"
        if update
        else "相机回放",
        16,
        MINT if update else MUTED,
    )
    put(362, 825, phase, 16, LIGHT, "regular", "rm")
    return base


def compose(key):
    r, d = data(key)
    n = len(d["ctrl"])
    if not (CACHE / f"live_{key}" / "0.png").exists():
        capture(key)
    energy = work(d)
    with encode(DIR / f"{key}.mp4") as send:
        for t in range(0, n, 20):
            send(frame(key, t, r, d, energy))
    frame(key, SETTLE + PERIOD * min(5, r["goal"] - 1) - 40, r, d, energy).save(
        DIR / f"{key}_preview.png"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("items", nargs="+", choices=list(PLATE))
    ap.add_argument("--capture", action="store_true")
    args = ap.parse_args()
    for item in args.items:
        if args.capture:
            capture(item)
        else:
            compose(item)
