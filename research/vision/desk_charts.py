"""Compact, local SVG views generated from scored tables, without training."""

import argparse
import csv

from figures import AFTER, BASE, BEFORE, DIM, GOLD, GRAY, INK, LINE, RED, Chart, read

EMPTY = "#1a2a37"
PALE = "#6385a5"
STUDIES = {
    "opposite": "反配重 ±14 mm",
    "area": "整桌连续物性",
    "rim": "靠近桌缘",
    "hardware": "硬件扰动",
    "drop": "强制松指",
}


def initial():
    source = read("handover/sweep_events")["planned"]
    a = source["all"]
    chart = Chart(
        "初握与首圈后，哪些偏心方向可以报告",
        f"原始整桌记录 · {a['pairs']} 对起姿，共 {a['placements']} 场。按估计绝对值至少 6 mm 报告，保留所有未转笔场景。",
        810,
    )
    chart.key(645, 43, AFTER, "已报且正确")
    chart.key(805, 43, PALE, "幅值不足")
    chart.key(941, 43, GRAY, "没有读数")
    chart.key(1078, 43, RED, "错向")
    chart.text(42, 183, "场景", 17, DIM)
    for x, title in ((245, "初握探测"), (709, "首轮 720 ms 更新")):
        chart.text(x, 183, title, 19, INK, weight=600)
        chart.text(x + 275, 183, "已报 / 全部", 16, DIM)
    rows = [(name, source["group"][key]) for key, name in STUDIES.items()] + [
        ("全部", a)
    ]
    for i, (name, g) in enumerate(rows):
        y = 227 + i * 56
        n = g["placements"]
        chart.text(
            42, y, name, 19, INK if i == 5 else DIM, weight=600 if i == 5 else 400
        )
        for x, field in ((245, "start"), (709, "revision")):
            p = g[field]
            k = p["first_reported"]
            wrong = p["first_wrong"]
            segments = [
                (k - wrong, AFTER),
                (wrong, RED),
                (p["valid_values"] - k, PALE),
                (n - p["valid_values"], GRAY),
            ]
            q = x
            for count, color in segments:
                if count > 0:
                    chart.rect(q, y - 16, 252 * count / n, 20, color)
                    q += 252 * count / n
            chart.text(x + 275, y, f"{k} / {n}", 19, INK, weight=600)
    chart.rect(42, 542, 1116, 1, GRAY)
    s, r = a["start"], a["revision"]
    chart.text(
        42,
        585,
        f"直接取估计正负，初握 {s['valid_values']} 个读数有 {s['raw_wrong']} 个方向错，更新后 {r['valid_values']} 个读数有 {r['raw_wrong']} 个错。",
        20,
        GOLD,
    )
    chart.text(
        42,
        625,
        f"按幅值门槛，两时点错报分别为 {s['first_wrong']} 和 {r['first_wrong']} 场。两个配重方向都正确报告的起姿从 {s['both_correct']} 对增至 {r['both_correct']} 对。",
        18,
        DIM,
    )
    chart.rect(42, 664, 1116, 104, LINE, 9)
    chart.text(
        66,
        705,
        f"另一个限制来自物性记忆。{a['all_segments_blocked']} 场每次初估偏心的绝对值都小于 2 mm，{a['no_spin']} 场未转笔。",
        20,
        INK,
    )
    chart.text(
        66,
        742,
        f"冻结记忆在这些场景无法报告方向。即使后续图像清楚，覆盖上限仍为 {a['memory_max_reportable']} / {a['placements']}。",
        18,
        DIM,
    )
    chart.save("handover/initial")


def paired():
    source = read("handover/mesa_grips_readout")
    d = source["random"]
    failures = [v for v in d["direction_failures"] if v["head"] == "sensor"]
    c = Chart(
        "随机交接时，单视觉在首圈更新前报错",
        "Mesa 同起姿握姿对照 · 48 对起姿，每种握姿 96 场。误判按一场中任意一拍报告了错误偏心方向计。",
        860,
    )
    c.key(661, 43, AFTER, "曾报且全程正确")
    c.key(876, 43, RED, "曾经错向")
    c.key(1034, 43, GRAY, "未报")
    c.text(44, 182, "握姿与判断方法", 17, DIM)
    c.text(291, 182, "每场只计一次，未报数含 1 场未转笔", 17, DIM)
    c.text(907, 182, "全对   /   曾错   /   未报", 16, DIM)
    for i, (condition, key, label) in enumerate(
        (
            ("nominal", "sensor", "标准 · 单视觉"),
            ("random", "sensor", "随机 · 单视觉"),
            ("nominal", "memory", "标准 · 组合记忆"),
            ("random", "memory", "随机 · 组合记忆"),
        )
    ):
        y = 222 + 47 * i
        info = source[condition]["all"]
        n = info["placements"]
        a = info[key]
        wrong = a["wrong_once_or_more"]
        counts = [a["reported"] - wrong, wrong, n - a["reported"]]
        c.text(44, y, label, 19, INK)
        x = 291
        for j, (count, color) in enumerate(
            zip(counts, (AFTER, RED, GRAY), strict=True)
        ):
            width = 565 * count / n
            if count:
                c.rect(x, y - 16, width, 20, color)
                x += width
            c.text(
                928 + 72 * j, y, count, 19, RED if j == 1 and count else INK, "middle"
            )
    c.rect(44, 397, 1112, 1, GRAY)
    c.text(
        44,
        439,
        f"下图单列随机组曾错的 {len(failures)} 场。每个红点代表一次 20 ms 采样，空白也可能表示没有读数。",
        18,
        INK,
    )

    def x(t):
        return 265 + t * 850 / 720

    assert len(failures) == 4
    for t in range(0, 721, 120):
        c.rect(x(t), 502, 1, 187, BEFORE if t in (240, 720) else LINE)
        c.text(x(t), 490, t, 15, DIM, "middle")
    c.text(1143, 490, "ms", 15, DIM)
    for j, item in enumerate(failures):
        y = 525 + 47 * j
        name = f"编号 {item['id']}   {item['true_mm']:+.2f} mm"
        c.text(44, y + 5, name, 17, DIM)
        c.rect(x(0), y, 850, 1, LINE)
        for a, b in item["intervals_ms_inclusive"]:
            assert b < 720
            for t in range(a, b + 1, 20):
                c.lines.append(
                    f'<circle cx="{x(t):.2f}" cy="{y}" r="5.8" fill="{RED}"><title>{t} ms</title></circle>'
                )
    c.rect(44, 729, 1112, 91, LINE, 8)
    c.text(
        65,
        765,
        "4 场都在 240 ms 前首次报错。第 68 场从 120 到 520 ms 连错 21 拍，重抓换手后才有正确的组合方向。",
        17,
        INK,
    )
    c.text(
        65,
        797,
        "另 3 场组合记忆始终拒报。这批错向未在 720 ms 后继续出现，其他场景仍可能出现后段错误。",
        17,
        DIM,
    )
    c.save("handover/paired")


def recovery():
    source = read("recovery/holdout")["frozen"]
    with (BASE / "recovery/holdout_placements.csv").open() as f:
        rows = list(csv.DictReader(f))
    a = source["all"]
    chart = Chart(
        "补充判断后，哪些起姿获得方向读数",
        f"独立留出 · {a['pairs']} 对新起姿，{a['placements']} 场。每列为同一起姿，正负配重各一次。两组起姿独立。",
        790,
    )
    chart.key(517, 43, BEFORE, "原有读数")
    chart.key(673, 43, AFTER, "补充读数")
    chart.key(826, 43, RED, "曾经错向")
    chart.key(982, 43, GRAY, "拒报")
    chart.key(1081, 43, EMPTY, "未转笔")
    for j, (g, label) in enumerate((("opposite", "反配重"), ("mixed", "连续物性"))):
        y = 211 + 147 * j
        for i in range(24):
            x = 202 + i * 39
            chart.text(x + 16, y - 21, i + 1, 14, DIM, "middle")
        for sign in (-1, 1):
            part = sorted(
                [r for r in rows if r["group"] == g and int(r["sign"]) == sign],
                key=lambda r: int(r["pair"]),
            )
            assert [int(r["pair"]) for r in part] == list(range(24))
            at = y + (sign + 1) * 21
            chart.text(42, at + 22, label + ("  −" if sign < 0 else "  +"), 18, DIM)
            for i, row in enumerate(part):
                color = (
                    RED
                    if int(row["combined_wrong"])
                    else BEFORE
                    if int(row["original_issued"])
                    else AFTER
                    if int(row["combined_issued"])
                    else GRAY
                    if int(row["spins"])
                    else EMPTY
                )
                chart.rect(202 + 39 * i, at, 33, 32, color, 4)
    chart.rect(42, 465, 1116, 1, GRAY)
    before, after = a["original"], a["combined"]
    metrics = (
        ("有报告", before["reported"], after["reported"]),
        ("两向均正确的起姿", before["both_correct"], after["both_correct"]),
        ("任意一拍错向", before["wrong_once_or_more"], after["wrong_once_or_more"]),
        (
            "始终未报，含空场",
            before["no_report_including_empty"],
            after["no_report_including_empty"],
        ),
    )
    for i, (name, left, right) in enumerate(metrics):
        x = 48 + i * 279
        chart.text(x, 516, name, 18, DIM)
        chart.text(
            x, 570, f"{left}   →   {right}", 33, AFTER if i < 2 else INK, weight=600
        )
    chart.rect(42, 608, 1116, 136, LINE, 9)
    delays = a["ms_from_revision_min_p50_p90_max"]
    chart.text(
        66,
        654,
        f"新增 {a['newly_covered']} 场有方向读数，其中 {a['newly_covered_wrong']} 场出现过错向。观察器不改变动作或停机。",
        20,
        INK,
    )
    if delays:
        chart.text(
            66,
            701,
            f"从 720 ms 更新到首次补报，延迟中位数 {delays[1]:g} ms，90 分位 {delays[2]:g} ms，最慢 {delays[3]:g} ms。",
            18,
            DIM,
        )
    chart.save("recovery/coverage")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "what",
        choices=("initial", "paired", "recovery", "all"),
        default="all",
        nargs="?",
    )
    option = ap.parse_args().what
    if option in ("initial", "all"):
        initial()
    if option in ("paired", "all"):
        paired()
    if option in ("recovery", "all"):
        recovery()
