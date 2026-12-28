"""Render the first low-friction return with matched center and finger commands."""

import argparse
import json
from pathlib import Path

import numpy as np
from dual_pass import aperture
from lab_movie import AMBER, BG, MINT, MUTED, PANEL, RULE
from movie import LIGHT, font
from PIL import Image, ImageDraw
from skill_cycles import compact
from skill_entry import sha
from skill_exchange_film import Record, Studio
from skill_handoff import finger_ok
from skill_receive import kinematic
from skill_world import OUT

CASE = "slippery_coin_00"
SOURCES = ("cycles_fusion", "cycles_fusion_oriented")
BEGIN, END = 480, 800
SHOTS = (700, 760)


def observations(rec):
    t = rec.times["ret_rim"]
    gaps = [
        aperture(kinematic(), rec.q[(t + j) * rec.n, :73], "right")
        for j in range(BEGIN, END + 1, 2)
    ]
    fingers = rec.force[(t + BEGIN) * rec.n : (t + END) * rec.n, [1, 2, 5, 6]]
    return {
        "state_sha256": rec.score["state_sha256"],
        "force_sha256": sha(rec.force),
        "control_sha256": rec.score["control_sha256"],
        "gap_mm": np.round(gaps, 6).tolist(),
        "least_n": np.round(fingers.reshape(-1, rec.n, 4).min(axis=(1, 2)), 6).tolist(),
        "release": "ret_open" in rec.times,
    }


def measure(records, paths):
    a, b = records
    assert a.n == b.n and a.sample == b.sample
    assert a.policy["return"][:2] == b.policy["return"][:2]
    assert a.policy["return_shift_mm"] == b.policy["return_shift_mm"]
    t = a.times["ret_aim"]
    k = t * a.n
    end = a.times["end"] * a.n
    for field, stop in (
        ("q", k + 1),
        ("force", k),
        ("rgb", a.ms.searchsorted(t)),
        ("ms", a.ms.searchsorted(t)),
    ):
        np.testing.assert_array_equal(
            getattr(a, field)[:stop], getattr(b, field)[:stop]
        )
    evidence = []
    for r, p in zip(records, paths, strict=True):
        with np.load(p.with_suffix(".npz")) as src:
            u = src["ctrl"]
        assert sha(u) == r.score["control_sha256"]
        evidence.append(
            {
                "initial_states": sha(r.q[: k + 1]),
                "initial_controls": sha(u[:k]),
                "initial_force": sha(r.force[:k]),
                "initial_rgb": sha(r.rgb[: r.ms.searchsorted(t)]),
                "common_fingers": sha(u[:end, :44]),
            }
        )
    assert evidence[0] == evidence[1]
    return {
        "id": CASE,
        "shared_until_ms": t,
        "hand_until_ms": a.times["end"],
        "prefix": evidence[0],
        "shown_ms": a.times["ret_rim"] + SHOTS[-1],
        "angle_deg": b.policy["tilt"]["applied_deg"],
        "curves": [observations(r) for r in records],
    }


def check(data, rows):
    a, b = rows
    assert a["sample"] == b["sample"] and a["id"] == b["id"] == data["id"] == CASE
    assert (
        a["offset_mm"] == b["offset_mm"]
        and a["score"]["handoff"] == b["score"]["handoff"]
    )
    assert (
        a["times_ms"]["ret_aim"] == b["times_ms"]["ret_aim"] == data["shared_until_ms"]
    )
    assert a["times_ms"]["end"] == b["times_ms"]["ret_open"] == data["hand_until_ms"]
    assert a["score"]["failures"] == ["ret_rim_gap"] and b["score"]["passed"]
    assert data["angle_deg"] == b["tilt"]["applied_deg"]
    for row, line in zip(rows, data["curves"], strict=True):
        assert row["times_ms"]["ret_rim"] + SHOTS[1] == data["shown_ms"]
        assert row["score"]["state_sha256"] == line["state_sha256"]
        assert row["score"]["control_sha256"] == line["control_sha256"]
        assert (
            len(line["gap_mm"]) == 1 + (END - BEGIN) // 2
            and len(line["least_n"]) == END - BEGIN
        )
        for time, gap in zip(SHOTS, row["gap_mm"], strict=True):
            assert abs(line["gap_mm"][(time - BEGIN) // 2] - gap) < 5.1e-7
        assert line["release"] == finger_ok(row["gap_mm"]) == row["left_released"]
        assert min(line["least_n"][SHOTS[0] - BEGIN :]) > 0.03
    print("orientation", data["angle_deg"], "deg", a["gap_mm"], "->", b["gap_mm"])


def render(data, records, dest):
    image = Image.new("RGB", (3280, 2160), BG)
    draw = ImageDraw.Draw(image)

    def put(x, y, label, size=21, color=LIGHT, face="regular", anchor="lm"):
        draw.text(
            (2 * x, 2 * y), label, font=font(2 * size, face), fill=color, anchor=anchor
        )

    def line(points, color=RULE, width=1):
        draw.line(
            [(round(2 * x), round(2 * y)) for x, y in points],
            fill=color,
            width=round(2 * width),
            joint="curve",
        )

    t = data["shown_ms"]
    center = np.mean([r.center[t] for r in records], axis=0)
    put(44, 48, "右手接币时的角度校正", 38, face="bold")
    put(
        1596,
        50,
        f"低抓力第 0 组   /   同机位   /   {t / 1000:.2f} 秒   /   MuJoCo",
        22,
        MUTED,
        anchor="rm",
    )
    colors = (AMBER, MINT)
    for j, (rec, series) in enumerate(zip(records, data["curves"], strict=True)):
        x = 44 + 790 * j
        text = (
            "只校正币心"
            if not j
            else f"校正币心，并将夹持方向旋转 {data['angle_deg']:.2f}°"
        )
        put(x, 118, text, 25, colors[j], "bold")
        gap = series["gap_mm"][(SHOTS[-1] - BEGIN) // 2]
        put(x + 762, 118, f"{gap:.3f} mm", 25, colors[j], "mono", "rm")
        studio = Studio(rec, (1524, 776))
        try:
            studio.m.vis.map.znear = 0.013
            studio.m.vis.headlight.ambient[:] = [0.44, 0.47, 0.51]
            image.paste(studio.image(t, center, 65, 12, 56), (2 * x, 302))
        finally:
            studio.close()
        outcome = (
            "右手指距不足，左手未松开"
            if not j
            else f"左手松开，右手独持时两指最小法向力 {rec.score['right_min_n']:.3f} N"
        )
        put(x, 579, outcome, 22, colors[j], face="bold")
    for j, field in enumerate(("gap_mm", "least_n")):
        x0 = 44 + j * 790
        title = "右拇食指间距  /  mm" if not j else "四个指腹中最小的法向力  /  N"
        put(x0, 654, title, 23, face="bold")
        low, high = (27.5, 28.3) if not j else (0.0, 0.6)
        ticks = [27.5, 27.7, 27.9, 28.1, 28.3] if not j else [0, 0.2, 0.4, 0.6]
        left = x0 + 74
        right = x0 + 750

        def tx(ms, l=left):
            return l + 676 * (ms - BEGIN) / (END - BEGIN)

        def ty(v, lo=low, hi=high):
            return 914 - 212 * (v - lo) / (hi - lo)

        draw.rectangle((2 * left, 1404, 2 * right, 1828), fill=PANEL)
        if j == 0:
            draw.rectangle(
                (2 * left, 2 * ty(28.16), 2 * right, 2 * ty(27.70)), fill="#173b40"
            )
            put(right, 654, "色带为允许松手的指距范围", 18, MUTED, anchor="rm")
        for y in ticks:
            line([(left, ty(y)), (right, ty(y))])
            put(left - 12, ty(y), f"{y:.1f}", 17, MUTED, "mono", "rm")
        for ms in range(BEGIN, END + 1, 80):
            line([(tx(ms), 702), (tx(ms), 914)])
            put(tx(ms), 943, str(ms), 17, MUTED, "mono", "mm")
        for ms in SHOTS:
            for y in range(702, 910, 10):
                line([(tx(ms), y), (tx(ms), y + 5)], MUTED)
            put(tx(ms), 687, str(ms), 16, MUTED, "mono", "mm")
        for curve, ink in zip(data["curves"], colors, strict=True):
            step = 2 if j == 0 else 1
            line(
                [(tx(BEGIN + i * step), ty(v)) for i, v in enumerate(curve[field])],
                ink,
                2.5,
            )
            if not j:
                for ms in SHOTS:
                    x = tx(ms)
                    y = ty(curve[field][(ms - BEGIN) // 2])
                    draw.ellipse(
                        (2 * x - 10, 2 * y - 10, 2 * x + 10, 2 * y + 10),
                        fill=ink,
                        outline=BG,
                        width=2,
                    )
    put(
        820,
        995,
        "右手合指后经过的时间  /  ms      ·      虚线为两次关节与图像采样",
        20,
        anchor="mm",
    )
    put(
        44,
        1044,
        "两次运行到 19.52 秒的状态、控制和图像一致。到 20.84 秒，44 路手指命令始终相同。接触力按每毫秒的最小值离线复核。",
        18,
        MUTED,
    )
    image.resize((1640, 1080), Image.Resampling.LANCZOS).save(dest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=OUT)
    p.add_argument("--out", type=Path, default=OUT / "film/alignment.png")
    args = p.parse_args()
    paths = [args.source / tag / (CASE + ".json") for tag in SOURCES]
    records = [Record(source) for source in paths]
    data = measure(records, paths)
    check(data, [compact(CASE, r.report) for r in records])
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.with_suffix(".json").write_text(
        json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n"
    )
    render(data, records, args.out)


if __name__ == "__main__":
    main()
