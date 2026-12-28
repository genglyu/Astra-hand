"""Replay two contrary results from the paired occlusion test, with real controller inputs."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import argparse
import json

import numpy as np
from lab_movie import AMBER, BG, LIGHT, MINT, MUTED, PANEL, RULE, encode, layout
from PIL import Image
from spin import DIR
from spin_camera import Agent
from spin_recording import Replay
from spin_run import Engine
from spin_stop import PATH

CLIPS = ((8, 8200), (4, 5160))
ROSE = "#ff9f95"


def replay(k, case, stats, info, net):
    sim = Engine(net)
    runs = []
    try:
        for j in (0, 1):
            metrics, data = sim.run(
                case,
                info["horizon"],
                "camera",
                "mixed",
                info["seed"] + 4000 + k,
                save_frames=True,
                retain=bool(j),
            )
            assert (metrics["valid_turns"], metrics["passed"]) == tuple(stats[j, :2])
            # Pass the saved three frames through the stand-alone NumPy path as well.
            agent = Agent(PATH, retain=bool(j))
            for i, t in enumerate(data["decisions_ms"]):
                frames = dict(
                    zip(data["exposure_ms"][i], data["frames"][3 * i : 3 * i + 3])
                )
                signal, action, good, pose = agent.step(
                    t, frames, stop=i == len(data["decisions_ms"]) - 1
                )
                assert action == data["action"][i]
                np.testing.assert_array_equal(good, data["accepted"][i])
                np.testing.assert_array_equal(
                    signal.repeat(2, axis=0), data["ctrl"][t : t + 2 * len(signal)]
                )
                if action == len(net["steer"]) + 1:
                    assert j == 1 and good.sum() < 2 and np.isnan(pose).all()
            keep = (
                "qpos",
                "frames",
                "decisions_ms",
                "accepted",
                "exposure_ms",
                "action",
                "mask",
            )
            runs.append(({key: data[key] for key in keep}, metrics["valid_turns"]))
            print(k + 1, j, metrics["valid_turns"], data["action"][:17], flush=True)
            del data
        a, b = [x[0] for x in runs]
        np.testing.assert_array_equal(a["mask"], b["mask"])
        np.testing.assert_array_equal(a["qpos"][0], b["qpos"][0])
        first = int(np.flatnonzero(a["action"] != b["action"])[0])
        np.testing.assert_array_equal(
            a["qpos"][: a["decisions_ms"][first] + 1],
            b["qpos"][: b["decisions_ms"][first] + 1],
        )
    finally:
        sim.close()
    return runs


def picture(k, ms, runs, rig, net):
    im = Image.new("RGB", (1600, 900), BG)
    dr, put = layout(im)
    dr.rounded_rectangle((33, 27, 39, 64), 3, fill=MINT)
    put(58, 44, "色环被挡时，下一圈怎么转？", 32, LIGHT, "bold")
    put(620, 46, "相同起点与遮挡时序    /    单目 25 Hz", 21, MUTED)
    put(
        1562,
        45,
        f"选例 {k + 1:03d}     /     {ms / 1000:05.2f} s",
        23,
        LIGHT,
        "regular",
        "rm",
    )
    dr.line((36, 88, 1564, 88), fill=RULE, width=2)
    for j, (d, count) in enumerate(runs):
        x = 36 + 776 * j
        title = ("图像不足时按定时模板转动", "图像不足时最多沿用一圈指令")[j]
        color = [AMBER, MINT][j]
        put(x + 5, 127, title, 25, LIGHT, "bold")
        i = int(np.searchsorted(d["decisions_ms"], ms, side="right") - 1)
        failed = i + 1 > count
        ticks = min(i + 1, count)
        txt = f"连续 {ticks} 圈" if not failed else f"第 {ticks + 1} 圈未通过"
        put(x + 744, 127, txt, 23, ROSE if failed else color, "bold", "rm")
        hero = rig.image(d["qpos"][ms])
        # Crop the vertically unused part of the presentation lens only.
        hero = hero.crop((0, 72, 1070, 791)).resize(
            (752, 505), Image.Resampling.LANCZOS
        )
        im.paste(hero, (x, 164))
        if failed:
            dr.rectangle((x, 164, x + 751, 668), outline=ROSE, width=3)
        for b in range(3):
            left = x + 194 * b
            y = 690
            ok = i >= 0 and d["accepted"][i, b]
            tint = MINT if ok else (AMBER if i >= 0 else RULE)
            if i >= 0:
                thumb = Image.fromarray(d["frames"][i * 3 + b]).resize(
                    (182, 136), Image.Resampling.LANCZOS
                )
                im.paste(thumb, (left, y))
            else:
                dr.rectangle((left, y, left + 181, y + 135), fill=PANEL)
            dr.rectangle((left, y, left + 181, y + 135), outline=tint, width=2)
            when = f"{d['exposure_ms'][i, b]} ms" if i >= 0 else "等待曝光"
            put(left + 91, y + 163, when, 18, MUTED, "regular", "mm")
        n = 0 if i < 0 else int(d["accepted"][i].sum())
        act = -1 if i < 0 else int(d["action"][i])
        status = (
            "夹笔起转"
            if i < 0
            else "视觉纠偏"
            if n >= 2
            else "沿用一次"
            if act == len(net["steer"]) + 1
            else "定时模板"
        )
        put(x + 593, 706, "最近决策", 19, MUTED)
        put(x + 593, 753, f"{n} / 3 帧有效" if i >= 0 else "尚未采样", 21, LIGHT)
        put(x + 593, 800, status, 24, MINT if n >= 2 else AMBER, "bold")
    return im


def summary(info, v, rows):
    im = Image.new("RGB", (1600, 900), BG)
    dr, put = layout(im)
    put(76, 95, "混合遮挡下的 100 圈试验", 42, LIGHT, "bold")
    put(1520, 99, f"{info['n']} 组相同起点   /   配对比较", 24, MUTED, "regular", "rm")
    dr.line((76, 155, 1524, 155), fill=RULE, width=2)
    for i, (text, tint) in enumerate([("定时模板", AMBER), ("沿用一次", MINT)]):
        x = 76 + 740 * i
        dr.rounded_rectangle((x, 202, x + 700, 548), 20, fill=PANEL)
        put(x + 39, 263, text, 29, LIGHT, "bold")
        put(x + 39, 365, f"{info['completed'][i]} / {info['n']}", 53, tint, "mono")
        put(x + 660, 366, "完成并停稳", 23, MUTED, "regular", "rm")
        dr.rounded_rectangle((x + 40, 423, x + 660, 433), 5, fill=RULE)
        dr.rounded_rectangle(
            (x + 40, 423, x + 40 + 620 * info["completed"][i] / info["n"], 433),
            5,
            fill=tint,
        )
        put(x + 39, 495, f"平均连续 {info['average_turns'][i]:.2f} 圈", 24, LIGHT)
    for h, k in enumerate(rows):
        a, b = v[k, :, 0].astype(int)
        put(
            78,
            628 + h * 62,
            f"选例 {k + 1:03d}    /    连续 {a} 圈与 {b} 圈",
            26,
            LIGHT,
        )
    delta = v[:, 1, 0] - v[:, 0, 0]
    put(1520, 631, "沿用指令时的连续圈数", 22, MUTED, "regular", "rm")
    put(
        1520,
        692,
        f"{sum(delta > 0)} 组增加      {sum(delta == 0)} 组相同      {sum(delta < 0)} 组减少",
        27,
        LIGHT,
        "bold",
        "rm",
    )
    dr.line((76, 761, 1524, 761), fill=RULE, width=2)
    put(
        77,
        822,
        "沿用上一圈的电机指令，位置测量仍标为无效。连续看不清时恢复定时模板。",
        24,
        MUTED,
    )
    return im


def main(preview=False):
    info = json.loads((DIR / "memory.json").read_text())
    with np.load(DIR / "memory.npz") as z:
        cases, v = z["cases"], z["stats"]
    assert info["seed"] == 518437 and info["n"] == 128
    with np.load(PATH) as f:
        net = dict(f)
    results = [replay(k, cases[k], v[k], info, net) for k, _ in CLIPS]
    rig = Replay()
    try:
        poster = picture(8, 4600, results[0], rig, net)
        poster.save(DIR / "memory.png")
        last = summary(info, v, [j for j, _ in CLIPS])
        if preview:
            return
        with encode(DIR / "memory.mp4", fps=25) as send:
            for runs, (k, dur) in zip(results, CLIPS):
                for ms in range(0, dur, 40):
                    still = picture(k, ms, runs, rig, net)
                    send(still)
                send(still, 15)
            send(last, 112)
    finally:
        rig.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--preview", action="store_true")
    main(**vars(p.parse_args()))
