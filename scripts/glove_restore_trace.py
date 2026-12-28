"""Trace a release that briefly crossed the gap left by a planned trajectory."""

import argparse
from pathlib import Path

import numpy as np
from glove_cross import digest
from glove_mixed_load import DEST, SEED, block, release_timing, run
from glove_restore import PLANS
from glove_results import load, save

OUT = DEST / "recovery_trace"
TARGET = Path(__file__).resolve().parents[1] / "reports/elastic"
RULES = ("advance", "guard", "rebound")


def capture():
    OUT.mkdir(exist_ok=True)
    c = dict(block("cylinder", 72, SEED))[55]
    for rule in RULES:

        def inspect(case, x, r, rule=rule):
            row = release_timing(case, x, r)
            start = r["stop"]
            np.savez_compressed(
                OUT / (rule + ".npz"),
                q=r["q"][start:-1],
                ref=r["ref"][start:],
                cmd=r["command"][start:],
                inter=r["inter"][start:],
                normal=r["contacts"][start:, :6].sum(1),
                ring=r["ring_pinky_N"][start:],
                time=np.arange(len(r["ref"]) - start),
            )
            return row

        _, v = run((55, c, "fade"), diagnose=inspect, restore_plan=PLANS[rule])
        t = v["inter_timing"]
        print(rule, t["restore_peak_N"], t["stroke_peak_N"], v["clear_ms"], flush=True)


def records():
    checked = {}
    for source in ("paired", "guard", "rebound"):
        for v in load(DEST / source / "reviewed_055_fade.json"):
            checked[v["rule"]] = v
    data = []
    for rule in RULES:
        with np.load(OUT / (rule + ".npz"), allow_pickle=False) as f:
            r = dict(f)
        row = checked[rule]
        assert row["ref_sha256"] == digest(r["ref"])
        np.testing.assert_array_equal(r["time"], np.arange(4020))
        assert r["time"].size == len(r["q"]) == 4020
        assert r["inter"][:400].sum(1).max() == row["restore_peak_N"]
        assert r["inter"][400:].sum(1).max() == row["stroke_peak_N"]
        assert np.all(r["ring"] <= r["inter"][:, 4])
        np.testing.assert_array_equal(r["ring"][400:], r["inter"][400:].sum(1))
        print(
            rule,
            np.rad2deg(r["q"][:1401, 17]).min(),
            np.rad2deg(r["q"][:1401, 17]).max(),
            np.max(r["ring"][400:]),
            np.max(r["ring"]),
            np.max(r["inter"][:, :4].sum(1)),
        )
        if data:
            np.testing.assert_array_equal(r["q"][0], data[0]["q"][0])
            np.testing.assert_array_equal(r["ref"][:, :17], data[0]["ref"][:, :17])
            np.testing.assert_array_equal(r["ref"][:, 18:], data[0]["ref"][:, 18:])
            np.testing.assert_array_equal(r["cmd"][:, :17], data[0]["cmd"][:, :17])
            np.testing.assert_array_equal(r["cmd"][:, 18:], data[0]["cmd"][:, 18:])
        data.append(r)
    table = []
    for t in range(1401):
        row = {"ms": t}
        for name, r in zip(RULES, data, strict=True):
            row.update(
                {
                    name + "_" + k: float(x)
                    for k, x in {
                        "target_deg": np.rad2deg(r["ref"][t, 17]),
                        "actual_deg": np.rad2deg(r["q"][t, 17]),
                        "ring_pinky_N": r["ring"][t],
                        "thumb_N": r["inter"][t, :4].sum(),
                        "inter_N": r["inter"][t].sum(),
                        "hand_load_N": r["normal"][t],
                        "ring_ref_delta_deg": np.rad2deg(
                            abs(r["ref"][t, 13:17] - data[0]["ref"][t, 13:17])
                        ).max(),
                        "ring_delta_deg": np.rad2deg(
                            abs(r["q"][t, 13:17] - data[0]["q"][t, 13:17])
                        ).max(),
                    }.items()
                }
            )
        table.append(row)
    save(TARGET, "restore_trace", table)
    return data


def render(data):
    from glove_charts import axes, point, trace
    from hand_film import (
        AMBER,
        BLUE,
        LINE,
        MUTED,
        RED,
        TEAL,
        TEXT,
        footer,
        label,
        page,
        panel,
    )
    from PIL import ImageDraw

    image = page(
        "小指和无名指在复电后何时碰到",
        "FINGER CONTACT",
        "渐退断电   /   第 055 组   /   固定右腕",
        19,
    )
    pen = ImageDraw.Draw(image)
    label(image, (68, 194), "小指掌骨第 17 轴", 26, TEXT, "Medium")
    for x, c, txt in (
        (336, TEAL, "实测角度"),
        (593, MUTED, "目标角度"),
        (872, AMBER, "恢复驱动结束  400 ms"),
        (1339, BLUE, "标记点  468 ms"),
    ):
        if c == MUTED:
            for dx in (0, 22, 44):
                pen.line([(x + dx, 195), (x + dx + 11, 195)], fill=c, width=3)
        elif c == BLUE:
            point(pen, x + 28, 195, c, 7)
        else:
            pen.line([(x, 195), (x + 56, 195)], fill=c, width=4)
        label(image, (x + 75, 194), txt, 23, TEXT)
    cases = ("原先提前到终点", "只检查目标间隙", "为回弹预留空间")
    times = np.array([0, 400, 900, 1400])
    for i, (name, r) in enumerate(zip(cases, data, strict=True)):
        x0 = 60 + 608 * i
        panel(image, (x0, 241), 584, 710)
        label(image, (x0 + 33, 293), name, 31, TEXT, "Bold")
        t = r["time"][:1401]
        angle = np.rad2deg(r["q"][:1401, 17])
        ref = np.rad2deg(r["ref"][:1401, 17])
        force = r["ring"][:1401]
        hi = float(r["ring"][400:].max())
        assert (
            force[400:].max() == hi
            and max(angle) < 6
            and min(angle) > 0
            and max(force) < 2.4
        )
        for upper in (True, False):
            y0 = 401 if upper else 680
            scale = axes(
                image,
                (x0 + 86, y0, x0 + 534, y0 + 167),
                times,
                [0, 2, 4, 6] if upper else [0.0, 0.8, 1.6, 2.4],
                xformat=(lambda _: "") if upper else str,
                yformat=lambda v: f"{v:g}",
            )
            x, y = scale
            pen.line([(x(400), y0), (x(400), y0 + 167)], fill=AMBER, width=2)
            if upper:
                label(image, (x0 + 33, 355), "角度  /  °", 24, MUTED)
                label(
                    image,
                    (x0 + 544, 355),
                    f"目标 {ref[468]:.1f}°     实测 {angle[468]:.2f}°",
                    24,
                    TEAL,
                    anchor="rm",
                )
                trace(pen, scale, t, angle, TEAL, 4)
                for start in range(0, len(t), 50):
                    trace(
                        pen,
                        scale,
                        t[start : start + 28],
                        ref[start : start + 28],
                        MUTED,
                        3,
                    )
                point(pen, x(468), y(angle[468]), BLUE, 7)
            else:
                label(image, (x0 + 33, 632), "小指与无名指的接触力  /  N", 24, TEXT)
                trace(pen, scale, t, force, RED, 3)
                point(pen, x(468), y(force[468]), BLUE, 7)
                label(image, (x0 + 33, 913), "400 ms 后峰值", 24, MUTED)
                label(
                    image,
                    (x0 + 545, 913),
                    f"{hi:.3f} N",
                    28,
                    RED if hi else TEAL,
                    "Medium",
                    anchor="rm",
                    mono=True,
                )
        pen.line([(x0 + 32, 324), (x0 + 552, 324)], fill=LINE, width=2)
    footer(
        image,
        "横轴为复电后的毫秒数。三次仅改变小指掌骨的目标轨迹，无名指各轴目标角不变。下排只统计两指间的直接法向力。",
        "仿真   /   1 kHz",
    )
    image.save(TARGET / "restore_trace.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture", action="store_true")
    if p.parse_args().capture:
        capture()
    else:
        render(records())
