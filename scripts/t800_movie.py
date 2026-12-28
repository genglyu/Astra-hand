"""Compose the measured arm-and-hand performances and synchronized close views."""

import argparse
import json
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
from fruit import orientation
from hand import axis
from lab_movie import AMBER, BG, LIGHT, MINT, MUTED, PANEL, RULE, encode, layout
from PIL import Image
from spin import components
from stage_movie import clean
from t800_model import OUT
from t800_trial import relative
from tricks import LOCAL

ORDER = ("poker", "pen", "toss", "walk", "apple", "ball")
TITLES = {
    "poker": "弹指换牌",
    "pen": "偏重笔连续绕转",
    "toss": "抛币与接回",
    "walk": "指背往返滚币",
    "apple": "掌中转苹果",
    "ball": "掌中转球",
}
CONTEXT = {
    "poker": "两张独立的标准尺寸扑克牌",
    "pen": "质心向黄端偏移 14 mm",
    "toss": "直径 31.6 mm  /  质量 12 g",
    "walk": "食指到小指，再原路返回",
    "apple": "非球形物体  /  质量 116 g",
    "ball": "直径 68 mm  /  质量 84 g",
}
SIZE = (1600, 900)
ROSE = "#ffaca9"


@lru_cache(maxsize=2)
def take(k):
    r = json.loads((OUT / (k + ".json")).read_text())
    assert r["passed"]
    with np.load(OUT / (k + ".npz")) as f:
        z = dict(f)
    rel = relative(z["qpos"], z["palm"])
    if k in ("apple", "ball"):
        with np.load(OUT.parent / f"economy/{k}.npz") as f:
            settle = int(f["settle_steps"])
        z["turns"] = orientation(rel, settle)[0]
        z["turns"][:settle] = 0
    if k == "pen":
        angle = np.unwrap(components(rel)[2])
        z["turns"] = (angle - angle[0]) / (np.pi * 2)
    if k == "walk":
        v = axis(rel[:, 25:]) @ LOCAL.T
        angle = np.unwrap(np.arctan2(v[:, 0], v[:, 2]))
        z["face"] = v[:, 2]
        z["flip"] = (angle - angle[140]) / np.pi
    return r, z


def cut(k, view, t, size, dx=0):
    image = clean("t800_" + k + "_" + view, t)
    w, h = size
    box = round(900 * w / h)
    left = (1600 - box) // 2 + dx
    return image.crop((left, 0, left + box, 900)).resize(size, Image.Resampling.LANCZOS)


def legend(dr, put, x, y, label, tone=LIGHT):
    n = 20 + len(label) * 19
    dr.rounded_rectangle((x, y, x + n, y + 37), 7, fill=BG)
    put(x + n / 2, y + 18, label, 18, tone, "bold", "mm")


def header(k, ms, rate):
    im = Image.new("RGB", SIZE, BG)
    dr, put = layout(im)
    dr.rounded_rectangle((40, 31, 46, 74), 3, fill=MINT)
    put(66, 51, TITLES[k], 35, LIGHT, "bold")
    put(376, 53, CONTEXT[k], 21, MUTED)
    put(
        1560,
        52,
        f"{ms:04d} ms     /     {rate:g}×",
        23,
        MINT if rate == 1 else AMBER,
        "mono",
        "rm",
    )
    dr.line((40, 101, 1560, 101), fill=RULE, width=2)
    return im, dr, put


def metric(put, x, y, text, value, tone=LIGHT):
    put(x, y, text, 20, MUTED)
    put(x, y + 48, value, 29, tone, "bold")


def standard(k, t):
    r, z = take(k)
    step = round(0.001 / float(z["dt"]))
    j = t * step
    im, dr, put = header(k, t, 1.0)
    left = cut(
        k, "wide", t, (832, 688), dx=-23 if k in ("pen", "toss", "apple", "ball") else 0
    )
    im.paste(left, (40, 129))
    im.paste(cut(k, "close", t, (662, 438)), (898, 129))
    legend(dr, put, 55, 145, "整机视角")
    legend(dr, put, 914, 145, "同步近景")
    dr.rounded_rectangle((898, 586, 1560, 817), 16, fill=PANEL)
    dp = (z["palm"][j, :3] - z["palm"][0, :3]) * 1000
    shift = round(float(np.linalg.norm(dp)), 1)
    if k == "poker":
        angle = z["separation_deg"][j]
        label = "两张牌的夹角"
        value = f"{angle:.1f}°"
        note = (
            "红桃 A 在前"
            if t < 300
            else "食指换接黑桃 7"
            if t < r["fully_hidden_from_ms"]
            else "红桃 A 留在拇指和中指之间"
        )
    elif k == "toss":
        toss = r["toss"]
        lift = 1000 * (z["qpos"][j, 60] - z["qpos"][0, 60])
        label = "硬币上升高度"
        value = f"{lift:.1f} mm"
        note = (
            "准备抛出"
            if t < toss["air_start_ms"]
            else "硬币空中翻转"
            if t < toss["air_end_ms"]
            else "硬币已接回"
        )
    elif k == "walk":
        phase = z["flip"][j]
        label = "翻面进度"
        value = f"{max(0, min(6.0, phase if t <= 1880 else 6.0 - phase)):.1f} / 6"
        note = "正向滚动" if t < 1880 else "反向滚回" if t < 3620 else "回到食指"
    else:
        label = "相对掌部的圈数"
        value = f"{max(0.0, z['turns'][j]):.2f} 圈"
        note = (
            "无名指与小指配合"
            if k == "pen"
            else ("中指、无名指和小指拨动" if k == "apple" else "拇指、中指和小指拨动")
        )
    metric(put, 927, 627, label, value, MINT)
    metric(put, 1244, 627, "掌根距起点", f"{shift:.1f} mm")
    dr.line((928, 729, 1533, 729), fill=RULE, width=2)
    put(928, 773, note, 23, LIGHT, "bold")
    put(42, 860, "T800 Pro   ×   Wave 01", 22, LIGHT, "bold")
    put(349, 860, "MuJoCo    /    骨盆固定    /    右臂七轴与手指联动", 19, MUTED)
    put(1560, 860, "仿真回放    ·    正常重力", 19, MUTED, "regular", "rm")
    return im


def transfer(t, rate):
    r, z = take("poker")
    im, dr, put = header("poker", t, rate)
    for x, view, name in [(40, "close", "观众视角"), (813, "rear", "背面")]:
        im.paste(cut("poker", view, t, (747, 493)), (x, 126))
        legend(dr, put, x + 15, 142, name)
    j = t * 4
    normal = z["normal_n"][j - 20 : j].max(axis=0)
    dr.rounded_rectangle((40, 645, 1560, 793), 14, fill=PANEL)
    for k, txt, x in [(0, "红桃 A 接触", 73), (1, "黑桃 7 接触", 430)]:
        fingers = "、".join(
            name
            for name, f in zip(("掌", "拇", "食", "中", "无名", "小"), normal[k])
            if f > 0.005
        )
        metric(
            put,
            x,
            690,
            txt,
            fingers + "指" if fingers else "未接触",
            ROSE if k == 0 else LIGHT,
        )
    metric(put, 834, 690, "牌面夹角", f"{z['separation_deg'][j]:.1f}°")
    metric(
        put,
        1157,
        690,
        "旧牌已完全藏住",
        "是" if t >= r["fully_hidden_from_ms"] else "还在换牌",
        MINT if t >= r["fully_hidden_from_ms"] else AMBER,
    )
    put(
        40,
        845,
        "固定观众位置    /    两个视角同步    /    接触取最近 5 毫秒",
        20,
        MUTED,
    )
    put(
        1559,
        845,
        "抬手后继续夹持两张牌" if t > 800 else "食指换接新牌，中指带动旧牌",
        21,
        LIGHT,
        "bold",
        "rm",
    )
    return im


def flight(t):
    r, z = take("toss")
    obs = r["toss"]
    im = clean("t800_toss_close", t)
    dr, put = layout(im)
    dr.rounded_rectangle((40, 36, 492, 164), 16, fill=BG)
    put(67, 77, "抛币与接回", 29, LIGHT, "bold")
    put(457, 79, "0.25×", 21, AMBER, "mono", "rm")
    note = (
        "离手前"
        if t < obs["air_start_ms"]
        else "空中"
        if t < obs["air_end_ms"]
        else "接回后"
    )
    put(67, 128, f"{t} ms    /    {note}", 21, MINT)
    dr.rounded_rectangle((40, 745, 615, 855), 16, fill=BG)
    put(65, 779, "距初始高度", 19, MUTED)
    put(
        65,
        819,
        f"硬币  {1000 * (z['qpos'][t, 60] - z['qpos'][0, 60]):+.1f} mm     掌根  {1000 * (z['palm'][t, 2] - z['palm'][0, 2]):+.1f} mm",
        24,
        LIGHT,
        "bold",
    )
    return im


def create(k):
    r, _ = take(k)
    goal = OUT / (k + ".mp4")
    with encode(goal, fps=25) as send:
        for t in range(0, r["duration_ms"], 40):
            send(standard(k, t))
        if k == "poker":
            for t in range(160, 820, 10):
                send(transfer(t, 0.25))
            for t in range(840, 1881, 40):
                send(transfer(t, 1))
            final = transfer(1880, 1)
            final.save(OUT / "poker_detail.png")
            send(final, 22)
        elif k == "toss":
            for t in range(100, 780, 10):
                send(flight(t))
            send(standard(k, 1480), 18)
    preview = {
        "pen": 1920,
        "poker": 1800,
        "toss": 360,
        "walk": 1880,
        "apple": 2120,
        "ball": 2400,
    }
    standard(k, preview[k]).save(OUT / (k + "_frame.png"))
    if k == "poker":
        clean("t800_poker_wide", 1840).save(OUT / "poker_preview.png")
        clean("t800_poker_rear", 1880).save(OUT / "poker_rear.png")


def join():
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)
        lst = []
        meta = [";FFMETADATA1", "title=T800 Pro × Wave 01"]
        n = 0
        for k in ORDER:
            clip = OUT / (k + ".mp4")
            (path / clip.name).symlink_to(clip)
            lst.append("file " + clip.name)
            frames = int(
                subprocess.check_output(
                    [
                        "ffprobe",
                        "-v",
                        "error",
                        "-select_streams",
                        "v:0",
                        "-show_entries",
                        "stream=nb_frames",
                        "-of",
                        "csv=p=0",
                        str(clip),
                    ]
                )
            )
            meta.extend(
                [
                    "[CHAPTER]",
                    "TIMEBASE=1/25",
                    f"START={n}",
                    f"END={n + frames}",
                    f"title={TITLES[k]}",
                ]
            )
            n += frames
        (path / "set.txt").write_text("\n".join(lst) + "\n")
        (path / "chapters.ini").write_text("\n".join(meta) + "\n")
        out = OUT / "T800-Wave.part.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-f",
                "concat",
                "-i",
                "set.txt",
                "-f",
                "ffmetadata",
                "-i",
                "chapters.ini",
                "-map",
                "0:v",
                "-map_metadata",
                "1",
                "-map_chapters",
                "1",
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                str(out),
            ],
            cwd=path,
            check=True,
        )
        subprocess.run(
            ["ffmpeg", "-v", "error", "-xerror", "-i", str(out), "-f", "null", "-"],
            check=True,
        )
        out.replace(OUT / "T800-Wave.mp4")
        print("T800-Wave.mp4", n, "frames", n / 25.0, "s")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tasks", nargs="*")
    p.add_argument("--join", action="store_true")
    args = p.parse_args()
    for k in args.tasks:
        if k not in ORDER:
            p.error("Unknown task")
        create(k)
    if args.join:
        join()
