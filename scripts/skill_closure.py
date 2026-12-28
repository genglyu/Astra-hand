"""Compare the same left receiver with and without the delayed closing brake."""

import argparse
import json
from pathlib import Path

import numpy as np
from dual_pass import aperture
from lab_movie import AMBER, BG, MINT, MUTED, PANEL, RULE
from movie import LIGHT, font
from PIL import Image, ImageDraw
from skill_entry import sha
from skill_gap import Settings, response
from skill_receive import kinematic
from skill_world import OUT

MODES = ("hold", "brake")
COLORS = (AMBER, MINT)
BEGIN, END = 450, 950


def measure(folder):
    """Read every contact step. Max-pool for plotting only, after timing events."""
    summary = {}
    setpoints = []
    times = None
    for mode in MODES:
        stem = folder / ("nominal_servo_return_" + mode)
        report = json.loads(stem.with_suffix(".json").read_text())
        score = report["score"]
        if times is None:
            times = report["times_ms"]
            summary["zero_ms"] = times["demo_rim"]
            summary["release_ms"] = times["demo_open"] - times["demo_rim"]
            prefix = score["return"]
        assert report["times_ms"] == times and score["return"] == prefix
        with np.load(stem.with_suffix(".npz")) as src:
            n = round(0.001 / float(src["dt"]))
            assert n == 8 and score["passed"]
            start = n * summary["zero_ms"]
            q, u = src["qpos"], src["ctrl"]
            assert sha(q) == score["state_sha256"] and sha(u) == score["control_sha256"]
            force = src["force"][start:, 5:7].max(1)
            depth = src["depth_mm"][start:, 5:7].max(1)
            assert force.max() == score["peak_receiver_n"]
            assert depth.max() == score["demo_overlap_mm"]
            setpoints.append(u[start :: 2 * n, 22:44].copy())
            gaps = [
                aperture(kinematic(), q[start + ms * n, :73], "left")
                for ms in range(BEGIN, END + 1, 2)
            ]
            del q, u

        def peaks(samples, n=n):
            return (
                samples[n * BEGIN : n * END]
                .reshape(-1, n // 2)
                .max(1)
                .round(7)
                .tolist()
            )

        summary[mode] = {
            "state_sha256": score["state_sha256"],
            "control_sha256": score["control_sha256"],
            "first_002_ms": float(np.flatnonzero(force > 0.02)[0] / n),
            "force_peak_ms": float(force.argmax() / n),
            "depth_peak_ms": float(depth.argmax() / n),
            "gap_mm": np.round(gaps, 6).tolist(),
            "force_n": peaks(force),
            "depth_mm": peaks(depth),
        }

    # The old reference and the post-grasp transfer are identical. Check that
    # all changes lie on the calibrated pre-load degree of freedom.
    diff = np.subtract(*setpoints)
    w = response()
    relief = (diff @ w) / (w @ w)
    np.testing.assert_allclose(diff, np.outer(relief, w), atol=1e-14)
    summary["relief_n"] = relief[BEGIN // 2 : END // 2 + 1].round(7).tolist()
    summary["onset_ms"] = int(2 * np.flatnonzero(relief > 1e-4)[0])
    return summary


def check(data, rows):
    records = {r["mode"]: r for r in rows}
    for mode in MODES:
        row, series = records[mode], data[mode]
        score, times = row["score"], row["times_ms"]
        assert score["passed"] and times["demo_rim"] == data["zero_ms"]
        assert data["release_ms"] == times["demo_open"] - data["zero_ms"]
        for key in ("state_sha256", "control_sha256"):
            assert series[key] == score[key]
        for name, metric in (
            ("force", "peak_receiver_n"),
            ("depth", "demo_overlap_mm"),
        ):
            values = np.array(series["force_n" if name == "force" else "depth_mm"])
            assert len(values) == 2 * (END - BEGIN)
            assert abs(max(values) - score[metric]) <= 5.1e-8
            assert int((series[name + "_peak_ms"] - BEGIN) * 2) == values.argmax()
        assert (
            int((series["first_002_ms"] - BEGIN) * 2)
            == np.flatnonzero(np.array(series["force_n"]) > 0.02)[0]
        )
        assert len(series["gap_mm"]) == (END - BEGIN) // 2 + 1
    change = np.array(data["relief_n"])
    assert len(change) == len(data["hold"]["gap_mm"])
    assert change.min() >= 0 and change.max() <= Settings().limit_n
    assert data["onset_ms"] == BEGIN + 2 * np.flatnonzero(change > 0.0001)[0]
    first = data["brake"]["first_002_ms"]
    assert data["onset_ms"] < first
    print(
        "lead (ms)",
        first - data["onset_ms"],
        "peak (N)",
        *(max(data[s]["force_n"]) for s in MODES),
    )


def chart(data, dest):
    # Draw at twice the final resolution to preserve subpixel contact traces.
    im = Image.new("RGB", (3360, 2140), BG)
    draw = ImageDraw.Draw(im)

    def put(x, y, text, size=22, color=LIGHT, face="regular", anchor="lm"):
        draw.text(
            (2 * x, 2 * y), text, font=font(size * 2, face), fill=color, anchor=anchor
        )

    def line(points, color=RULE, width=1):
        draw.line(
            [(round(2 * x), round(2 * y)) for x, y in points],
            fill=color,
            width=round(2 * width),
            joint="curve",
        )

    def x(t):
        return 248 + (t - BEGIN) * 2.04

    a, b = (data[s] for s in MODES)
    put(44, 52, "第三次交接时的闭合制动", 40, face="bold")
    put(
        44,
        106,
        "同一标称初态    /    左拇指与食指    /    2 ms 关节回读    /    125 μs 动力学积分",
        22,
        MUTED,
    )
    for j, label in enumerate(("原持币指令", "28 ms 预判")):
        left = 1182 + 231 * j
        line([(left, 71), (left + 51, 71)], COLORS[j], 4)
        put(left + 66, 70, label, 24, COLORS[j], "bold")
    onset = data["onset_ms"]
    force_at = b["first_002_ms"]
    release = data["release_ms"]
    put(x(onset), 171, "开始减力", 18, MINT, anchor="rm")
    put(x(force_at) + 2, 171, "制动组首次超过 0.02 N", 18, MUTED)
    put(x(release), 171, "右手开始松开", 18, MUTED, anchor="mm")
    rows = [
        ("指距", "mm", 27.7, 28.5, 1, [a["gap_mm"], b["gap_mm"]]),
        (
            "预载减幅",
            "N",
            0,
            0.2,
            2,
            [np.zeros_like(data["relief_n"]), data["relief_n"]],
        ),
        ("法向力", "N", 0, 1.4, 1, [a["force_n"], b["force_n"]]),
        ("接触重叠", "mm", 0, 0.10, 2, [a["depth_mm"], b["depth_mm"]]),
    ]
    for j, (name, unit, v0, v1, digits, curves) in enumerate(rows):
        top = 203 + j * 188
        low = top + 151

        def y(value, *, base=low, lo=v0, hi=v1):
            return base - (value - lo) * 151 / (hi - lo)

        draw.rectangle((2 * x(BEGIN), 2 * top, 2 * x(END), 2 * low), fill=PANEL)
        put(44, top + 61, name, 24, face="bold")
        put(44, top + 98, unit, 21, MUTED, "mono")
        for value in np.linspace(v0, v1, 3):
            line([(x(BEGIN), y(value)), (x(END), y(value))])
            put(227, y(value), f"{value:.{digits}f}", 18, MUTED, "mono", "rm")
        for tick in range(BEGIN, END + 1, 50):
            line([(x(tick), top), (x(tick), low)], RULE, 0.8)
            if j == 3:
                put(x(tick), 955, str(tick), 19, MUTED, "mono", "mm")
        for tick, ink in ((onset, MINT), (force_at, MUTED), (release, MUTED)):
            for h in range(top, low - 2, 8):
                line([(x(tick), h), (x(tick), h + 4)], ink, 1.25)
        if j == 3:
            for offset in range(248, 1264, 14):
                line([(offset, y(0.08)), (offset + 8, y(0.08))], "#bfcce1", 1.25)
        for k, values in enumerate(curves):
            at = np.arange(len(values)) * (2 if j < 2 else 0.5) + BEGIN
            if j >= 2:
                at += 0.25
            line(
                [(x(t), y(v)) for t, v in zip(at, values, strict=True)],
                COLORS[k],
                2.0 if j >= 2 else 3,
            )
            if j >= 2:
                tx, ty = x(at[np.argmax(values)]), y(max(values))
                draw.ellipse(
                    (2 * tx - 9, 2 * ty - 9, 2 * tx + 9, 2 * ty + 9),
                    fill=COLORS[k],
                    outline=BG,
                    width=2,
                )
        col = 1312
        if j == 0:
            put(col, top + 20, "减力至首次超过 0.02 N", 22, face="bold")
            put(col, top + 72, f"{force_at - onset:.3f} ms", 35, MINT, "mono")
            put(
                col,
                top + 126,
                f"{onset:.0f}    →    {force_at:.3f} ms",
                20,
                MUTED,
                "mono",
            )
        elif j == 1:
            put(col, top + 20, "最大预载减幅", 22, face="bold")
            put(col, top + 72, f"{max(data['relief_n']):.3f} N", 35, MINT, "mono")
            put(col, top + 126, "按手指电机指令差换算", 19, MUTED)
        else:
            label = "单指峰值" if j == 2 else "最大重叠"
            put(col, top + 20, label, 22, face="bold")
            for k, values in enumerate(curves):
                put(
                    col,
                    top + 68 + 46 * k,
                    f"{max(values):.{3 if j == 2 else 4}f} {unit}",
                    29,
                    COLORS[k],
                    "mono",
                )
    put(758, 1002, "自左手开始合指经过的时间  /  ms", 21, anchor="mm")
    put(
        44,
        1042,
        "接触力与重叠只用于离线复核，每 0.5 ms 取两指中的最大值。底图水平虚线为旧演示的 0.08 mm 参考上限。",
        18,
        MUTED,
    )
    dest.parent.mkdir(exist_ok=True, parents=True)
    im.resize((1680, 1070), Image.Resampling.LANCZOS).save(dest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=OUT / "exchange/demo")
    p.add_argument("--report", type=Path, default=Path("reports/skills"))
    p.add_argument("--out", type=Path, default=OUT / "film/closure.png")
    p.add_argument("--check", action="store_true", help="draw from the compact traces")
    args = p.parse_args()
    path = args.report / "closure.json" if args.check else args.out.with_suffix(".json")
    rows = [
        json.loads(s)
        for s in (args.report / "continuation_development.jsonl")
        .read_text()
        .splitlines()
    ]
    data = json.loads(path.read_text()) if args.check else measure(args.source)
    check(data, rows)
    if not args.check:
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")
    chart(data, args.out)


if __name__ == "__main__":
    main()
