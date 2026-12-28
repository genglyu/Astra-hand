"""Post hoc diagnosis of the Mesa desk placement with a wrong memory sign."""

import csv
import json

import numpy as np
from desk_readout import predict
from desk_segments import OUT, csv_rows, paths, validate
from desk_signals import CLOCK, recorded
from figures import AFTER, BEFORE, DIM, GOLD, GRAY, INK, LINE, RED, Chart
from monitor import load
from property_filter import STAGE, load_weights

TRACE = OUT / "rim_detail.csv"


def extract():
    scope = "mesa_sweep"
    source = paths(scope)[0]
    _, rows = validate(source, scope)
    audit = json.loads((OUT / "mesa_sweep_readout.json").read_text())["planned"]
    failures = [x for x in audit["direction_failures"] if x["head"] == "memory"]
    assert len(failures) == 1
    case = failures[0]
    row = rows[case["id"]]
    _, packets, _ = recorded(source, row)
    p = packets[0]
    assert p.spin.first and p.serial == 135
    res = predict(packets, load(dual=True))
    valid = res.used[0]
    instant = res.y["properties"][0, :, 0] * p.order
    avg = np.where(valid, instant, 0).cumsum() / np.maximum(1, valid.cumsum())
    current = p.actor[:, 1] * p.order
    initial = current[0]
    weights = load_weights()[STAGE[0], 1, :]
    blended = weights[:, 0] * initial + weights[:, 1] * current + weights[:, 2] * avg
    active = res.report[0] != 0
    np.testing.assert_array_equal(CLOCK[active], np.arange(380, 481, 20))
    np.testing.assert_allclose(blended[active], res.values[0, active, 1] * p.order)
    assert round(float(blended[active][0]), 4) == round(case["first_mm"], 4)
    # Physical ballast is attached to the table only after the pure replay.
    actual = row["case"]["z"][1]
    records = []
    for i, t in enumerate(CLOCK):
        records.append(
            {
                "t_ms": t,
                "exposure_accepted": int(res.y["valid"][0, i]),
                "image_age_ms": int(res.y["age"][0, i]),
                "usable": int(valid[i]),
                "initial_mm": initial,
                "current_mm": current[i],
                "instant_mm": instant[i],
                "average_mm": avg[i] if valid[i] else None,
                "initial_weight": weights[i, 0],
                "current_weight": weights[i, 1],
                "vision_weight": weights[i, 2],
                "blend_mm": blended[i] if valid[i] else None,
                "memory_issued_mm": blended[i] if active[i] else None,
                "sensor_issued_sign": int(res.sign[0, i] * p.order),
                "actual_mm": actual,
            }
        )
    csv_rows(TRACE, records)


def chart():
    with TRACE.open() as f:
        data = [r for r in csv.DictReader(f) if int(r["t_ms"]) <= 840]
    w = 100 * (float(data[0]["initial_weight"]) + float(data[0]["current_weight"]))
    c = Chart(
        "桌缘第 135 场 · 初握估错后连续六拍报错",
        f"Mesa 复验。初始值和当前值在 720 ms 之前来自同一读数，合计占偏心权重 {w:.2f}%。横轴从探测结束起算。",
        850,
    )
    c.key(570, 43, BEFORE, "控制器估计")
    c.key(742, 43, GOLD, "视觉均值")
    c.key(896, 43, RED, "实际报错")
    c.key(1044, 43, AFTER, "事后真值")

    def x(t):
        return 118 + 1010 * t / 840

    def line(rows, key, color, y, *, step=False):
        pts = []
        for r in rows:
            if not r[key]:
                continue
            a, b = x(int(r["t_ms"])), y(float(r[key]))
            if step and pts:
                pts.append((a, pts[-1][1]))
            pts.append((a, b))
        s = " ".join(f"{a:.2f},{b:.2f}" for a, b in pts)
        c.lines.append(
            f'<polyline points="{s}" stroke="{color}" fill="none" stroke-width="3" stroke-linejoin="round"/>'
        )

    def axis(y, labels):
        for label in labels:
            c.text(99, y(label) + 5, f"{label:g}", 15, DIM, anchor="end")
            c.rect(x(0), y(label), x(840) - x(0), 1, GRAY)

    def highlight(ymin, ymax):
        c.rect(x(370), ymin, x(490) - x(370), ymax - ymin, "#3a272d", 2)
        for t in (0, 120, 240, 360, 480, 600, 720, 840):
            c.rect(
                x(t),
                ymin,
                1.6 if t == 720 else 1,
                ymax - ymin,
                BEFORE if t == 720 else LINE,
            )

    def y(v):
        return 191 + (2 - v) * 32

    c.text(45, 184, "mm", 16, DIM)
    highlight(190, 494)
    axis(y, (2, 0, -2, -4, -6))
    line(data, "actual_mm", AFTER, y)
    line(data, "current_mm", BEFORE, y, step=True)
    line(data, "average_mm", GOLD, y)
    for r in data:
        if r["memory_issued_mm"]:
            t, v = int(r["t_ms"]), float(r["memory_issued_mm"])
            c.lines.append(
                f'<circle cx="{x(t):.2f}" cy="{y(v):.2f}" r="6.5" fill="{RED}"><title>{t} ms 　{v:+.3f} mm</title></circle>'
            )
    c.text(x(380), y(-5.6), "380–480 ms 组合输出", 17, RED)
    c.text(x(25), y(-6.45), "初握 −6.89", 16, BEFORE)
    c.text(x(20), y(0.9), "真实偏心 +1.56", 16, AFTER)
    c.text(x(720) + 10, y(-0.95), "更新 −1.37", 16, BEFORE)
    c.text(
        45,
        537,
        "下图放大视觉均值。跌破 −2 mm 后，三份读数的方向和幅值同时满足门槛。",
        18,
        INK,
    )

    def zoom(v):
        return 570 + (-1 - v) * 88

    highlight(566, 695)
    axis(zoom, (-1, -1.5, -2))
    c.rect(x(0), zoom(-2), 1010, 1.3, GOLD)
    line(data, "average_mm", GOLD, zoom)
    for t in (0, 120, 240, 360, 480, 600, 720, 840):
        c.text(x(t), 725, str(t), 15, DIM, "middle")
    c.text(1151, 725, "ms", 14, DIM)
    c.rect(42, 757, 1116, 58, LINE, 8)
    c.text(
        63,
        793,
        "500 ms，视觉均值回到 −1.96 mm，记忆停止报告。六次错误均早于 720 ms 的首圈更新。",
        18,
        INK,
    )
    c.save("handover/rim_detail")


if __name__ == "__main__":
    extract()
    chart()
