"""Compare two validated motor programs with a common clock and work surface."""

import argparse
import json
from functools import lru_cache

import numpy as np
from chop_model import OUT
from lab_movie import AMBER, BG, LIGHT, MINT, MUTED, PANEL, RULE, encode, layout
from PIL import Image
from stage_movie import clean
from t800_movie import legend

TAKES = (("standard", "pick", "初版"), ("landing", "landing", "慢合筷与低位落桌"))


@lru_cache
def trace(file):
    with np.load(OUT / (file + ".npz")) as z:
        data = {
            k: z[k] for k in ("contact_force", "height_mm", "clearance_mm", "gap_mm")
        }
    r = json.loads((OUT / (file + ".json")).read_text())
    assert r["passed"]
    return data, r


def transition(t, r):
    if t < r["first_grip_ms"]:
        return "接近方块"
    if t < r["above_1mm_interval_ms"][0]:
        return "夹住"
    if t < r["destination_table_ms"]:
        return "离桌"
    if t < r["last_grip_ms"]:
        return "触桌卸力"
    return "双侧夹持已结束"


def compare(t, rate=0.5):
    im = Image.new("RGB", (1600, 900), BG)
    dr, put = layout(im)
    put(43, 50, "从夹起到落桌", 34, LIGHT, "bold")
    put(
        397,
        52,
        "同一相机图像和起点    /    方块 5.8 g    /    摩擦系数 0.68",
        21,
        MUTED,
    )
    put(1558, 52, f"{t:04d} ms    /    {rate:g}×", 23, MINT, "mono", "rm")
    for i, (name, key, title) in enumerate(TAKES):
        x = 40 + 772 * i
        data, r = trace(key)
        color = (AMBER, MINT)[i]
        pic = clean("t800_" + name + "_macro", t)
        im.paste(
            pic.crop((206, 0, 1394, 900)).resize((748, 567), Image.Resampling.LANCZOS),
            (x, 112),
        )
        legend(dr, put, x + 22, 130, title, color)
        dr.rounded_rectangle((x, 681, x + 748, 823), 12, fill=PANEL)
        at = t * 2
        force = data["contact_force"][at - 10 : at + 10, :2].mean(0)
        put(x + 26, 720, transition(t, r), 22, color, "bold")
        put(
            x + 719,
            720,
            f"最低点离桌  {max(0.0, data['clearance_mm'][at]):.2f} mm",
            22,
            LIGHT,
            "regular",
            "rm",
        )
        put(x + 26, 777, f"下筷 {force[0]:.3f} N      上筷 {force[1]:.3f} N", 21, LIGHT)
        put(
            x + 720,
            777,
            f"筷尖中心距  {data['gap_mm'][at]:.1f} mm",
            20,
            MUTED,
            "regular",
            "rm",
        )
        begin = r["destination_table_ms"]
        end = r["last_grip_ms"]
        put(x + 8, 859, f"触桌至末次双侧接触  {end - begin:.1f} ms", 21, color, "bold")
        put(
            x + 730,
            859,
            f"落点误差  {r['goal_error_mm']:.2f} mm",
            20,
            LIGHT,
            "regular",
            "rm",
        )
    dr.line((41, 94, 1558, 94), fill=RULE, width=2)
    dr.line((41, 94, 41 + round(1517 * t / 4420), 94), fill=MINT, width=3)
    return im


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clean-only", action="store_true")
    clips = p.add_mutually_exclusive_group()
    clips.add_argument(
        "--chain", action="store_true", help="Encode the continuous transfers"
    )
    clips.add_argument(
        "--brisk",
        action="store_true",
        help="Encode the four transfers from one viewpoint",
    )
    clips.add_argument(
        "--tail", action="store_true", help="Encode the grip closer to the tail"
    )
    clips.add_argument(
        "--balanced",
        action="store_true",
        help="Encode the revised pinch height and timing",
    )
    a = p.parse_args()
    if a.balanced or a.tail or a.chain or a.brisk:
        name = next(
            key for key in ("brisk", "chain", "tail", "balanced") if getattr(a, key)
        )
        report = json.loads((OUT / (name + ".json")).read_text())
        assert report["passed"]
        duration = (
            report["duration_ms"]
            if a.chain or a.brisk
            else round(report["duration_s"] * 1000)
        )
        key = f"t800_{name}_" + ("diagonal" if a.brisk else "close")
        with encode(OUT / (name + ".mp4"), fps=25) as send:
            for t in range(0, duration, 40):
                send(clean(key, t))
        clean(key, 6400 if a.brisk else 7440 if a.chain else 2240).save(
            OUT / (name + ".png")
        )
        return
    with encode(OUT / "landing.mp4", fps=25) as send:
        for t in range(0, 4420, 40):
            send(clean("t800_landing_close", t))
    if a.clean_only:
        return
    with encode(OUT / "comparison.mp4", fps=25) as send:
        for t in range(640, 3140, 20):
            send(compare(t))
        for t in range(3140, 3900, 20):
            send(compare(t, 0.125), 4)
        for t in range(3900, 4420, 20):
            send(compare(t))
    compare(3580, 0.125).save(OUT / "comparison.png")


if __name__ == "__main__":
    main()
