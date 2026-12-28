"""Small dependency-free SVG summaries driven directly by the audit reports."""

import json
from html import escape
from pathlib import Path
from xml.etree import ElementTree

BASE = Path(__file__).resolve().parents[2] / "reports/vision"
INK = "#f2f6f9"
DIM = "#abc1d0"
BEFORE = "#96b6e3"
AFTER = "#5de3c5"
LINE = "#263d50"
BG = "#0a1017"
GOLD = "#f5c07c"
RED = "#ff8579"
GRAY = "#304250"


def read(name):
    return json.loads((BASE / (name + ".json")).read_text())


class Chart:
    def __init__(self, title, subtitle, height):
        self.lines = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="{height}" viewBox="0 0 1200 {height}" role="img">',
            f"<title>{escape(title)}</title><desc>{escape(subtitle)}</desc>",
            '<style>text{font-family:"Noto Sans CJK SC","Microsoft YaHei",system-ui,sans-serif;font-variant-numeric:tabular-nums}</style>',
        ]
        self.rect(0, 0, 1200, height, BG, 12)
        self.text(
            42,
            43,
            "ASTRA HAND    /    RGB + 关节角    /    MUJOCO",
            15,
            AFTER,
            weight=600,
        )
        self.text(42, 96, title, 32, weight=650)
        self.text(42, 133, subtitle, 18, DIM)

    def rect(self, x, y, w, h, color, r=0):
        self.lines.append(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" rx="{r}" fill="{color}"/>'
        )

    def text(self, x, y, value, size=18, color=INK, anchor="start", weight=400):
        self.lines.append(
            f'<text x="{x:.2f}" y="{y:.2f}" fill="{color}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}">{escape(str(value))}</text>'
        )

    def key(self, x, y, color, label):
        self.rect(x, y - 12, 14, 14, color, 3)
        self.text(x + 22, y, label, 16, DIM)

    def save(self, name):
        source = "\n".join([*self.lines, "</svg>", ""])
        ElementTree.fromstring(source)
        (BASE / (name + ".svg")).write_text(source)


def pose():
    d, c = read("desk"), read("closed")
    chart = Chart(
        "提前 20 ms 预测笔心和有向笔轴",
        "误差越小越好。每行只取未来笔心仍在手部附近的转动时刻。近手判断只用于离线分层。",
        815,
    )
    chart.key(810, 43, BEFORE, "原观察器")
    chart.key(960, 43, AFTER, "多时距观察器")
    chart.text(42, 192, "场景与时间窗数", 18, DIM)
    for x, title, limit in (
        (335, "中心误差均值 · mm", 10),
        (770, "轴向误差均值 · °", 15),
    ):
        chart.text(x, 192, title, 18, DIM)
        for j in range(3):
            at = x + 145 * j
            chart.rect(at, 213, 1, 497, LINE)
            chart.text(at, 235, f"{limit * j / 2:g}", 14, DIM, "middle")
    cells = [
        ("桌面原轨迹", d["natural"], "near"),
        ("桌面原轨迹，长缺测", d["natural"], "missing_3"),
        ("固定腕，正常画面", c["natural"], "near"),
        ("固定腕，周期遮挡", c["one_side"], "near"),
        ("周期遮挡，长缺测", c["one_side"], "missing_3"),
        ("固定腕，整段无图像", c["no_image"], "near"),
    ]
    for i, (name, condition, group) in enumerate(cells):
        row = condition["pose"]["20"][group]
        y = 272 + i * 78
        chart.text(42, y + 3, name, 19)
        chart.text(42, y + 27, f"{row['windows']:,} 个时间窗", 15, DIM)
        for x, field, limit in ((335, "center_mm", 10), (770, "axis_deg", 15)):
            for dy, prefix, color in ((-10, "frozen_", BEFORE), (13, "", AFTER)):
                val = row[prefix + field][0]
                length = 290 * val / limit
                chart.rect(x, y + dy, length, 12, color, 3)
                chart.text(x + length + 10, y + dy + 12, f"{val:.2f}", 16, color)
    chart.rect(42, 729, 1116, 1, LINE)
    chart.text(
        42,
        760,
        "桌面回放共 320 对起姿。固定腕独立仿真共 60 对，同起姿在三种条件下分别重跑。",
        16,
        DIM,
    )
    chart.text(
        42,
        788,
        "长缺测指末次可信曝光距当前至少 140 ms。时间窗含连续观测和重试，不能作为独立试验。",
        16,
        DIM,
    )
    chart.save("pose")


def stops():
    result = read("guard")
    chart = Chart(
        "误停减少时，也有更多放笔未获批准",
        "每次放笔最多记一次首次批准。色带按放笔数比例绘制，右侧数字给出实际次数。",
        883,
    )
    for x, c, label in (
        (43, AFTER, "全程合格"),
        (204, GOLD, "此前已违规"),
        (384, RED, "本轮误停"),
        (543, GRAY, "未批准"),
    ):
        chart.key(x, 178, c, label)
    names = {
        "frozen": "原观察器",
        "horizons": "多时距",
        "rgb": "RGB 校准后",
        "fusion": "双观察器联合判断",
    }
    columns = [
        ("correct_full", AFTER, 829),
        ("failed_prefix_only", GOLD, 927),
        ("false_local", RED, 1030),
        ("no_call", DIM, 1134),
    ]
    for g, (mode, label) in enumerate(
        (
            ("desk", "桌面回放"),
            ("natural", "固定腕 · 正常画面"),
            ("one_side", "固定腕 · 周期遮挡"),
        )
    ):
        data = result[mode]
        n = data["placements"]
        y = 226 + g * 190
        chart.rect(42, y - 23, 1116, 1, LINE)
        chart.text(42, y + 4, f"{label}    /    {n} 次放笔", 19, weight=600)
        for (_, color, x), name in zip(
            columns, ["全程合格", "此前违规", "本轮误停", "未批准"], strict=True
        ):
            chart.text(x, y + 4, name, 16, color, "end")
        for k, (rule, name) in enumerate(names.items()):
            r = data["stop"][rule]
            row = y + 39 + k * 35
            chart.text(42, row, name, 16, DIM)
            start = 238
            assert sum(r[key] for key, _, _ in columns) == n
            for key, color, x in columns:
                length = 502 * r[key] / n
                chart.rect(
                    start, row - 13, length, 14, GRAY if key == "no_call" else color
                )
                chart.text(x, row, r[key], 18, color, "end", 600)
                start += length
    chart.rect(42, 784, 1116, 1, LINE)
    chart.text(
        42,
        819,
        "此前违规指本轮五圈及停稳合格，但此前的交接或运动约束未通过。这些放笔不能算作整项任务成功。",
        16,
        DIM,
    )
    chart.text(
        42,
        849,
        "桌面与首批 60 对的联合判断均为事后诊断。零次观察到的误停不构成零风险保证。",
        16,
        DIM,
    )
    chart.save("stops")


def partial():
    result = read("partial")
    chart = Chart(
        "遮挡时，单端色环能为控制提供多少信息？",
        "另取 120 对同起姿反配重笔。每种条件均执行 240 次连续三轮，遮挡时段禁用直接双端定位。",
        698,
    )
    for x, title in (
        (42, "遮挡时的策略输入"),
        (432, "首轮"),
        (579, "两轮内"),
        (726, "三轮内"),
        (901, "回升 / 下降"),
        (1135, "累计差值 · 百分点"),
    ):
        chart.text(x, 197, title, 17, DIM, "start" if x == 42 else "end")
    labels = [
        ("strict", "缺帧处理"),
        ("half", "遮左半幅，允许推算"),
        ("triplet", "仅保留一端色号，允许推算"),
    ]
    for k, (name, label) in enumerate(labels):
        row = result[name]
        y = 250 + k * 83
        chart.text(42, y, label, 18)
        for j, val in enumerate(row["within_full"]):
            x = 432 + j * 147
            chart.text(x, y, val, 22, AFTER, "end", 600)
            chart.rect(x - 104, y + 15, 104, 6, GRAY, 2)
            chart.rect(x - 104, y + 15, 104 * val / 240, 6, AFTER, 2)
        change, lo, hi = row["delta_pp"]
        chart.text(
            901, y, (f"{row['rescued']} / {row['lost']}" if k else "—"), 18, INK, "end"
        )
        chart.text(1135, y, f"{change:+.2f}" if k else "对照", 19, INK, "end")
        if k:
            chart.text(1135, y + 23, f"[{lo:+.2f}, {hi:+.2f}]", 15, DIM, "end")
    chart.rect(42, 473, 1116, 1, LINE)
    chart.text(42, 513, "推算只提供动作参考，无法独自确认停机", 20, weight=600)
    for i, (name, label) in enumerate(labels[1:]):
        r = result[name]["cues"]
        chart.text(
            42,
            552 + i * 37,
            f"{label}　采用 {r['applied']:,} / {r['opportunities']:,} 帧，方向反转 {r['reversed']} 帧，较差一端误差超过 10 px 的有 {r['over_10_px']} 帧。",
            17,
            DIM,
        )
    chart.rect(42, 616, 1116, 1, LINE)
    chart.text(
        42,
        654,
        "回升和下降按同一次放笔与缺帧对照比较。区间按配对起始场景分层重采样 4,000 次。",
        16,
        DIM,
    )
    chart.save("partial")


def properties():
    data = read("shifted")["shifted"]
    n = data["placements"]
    row = data["properties"]["all"]
    labels = [
        ("round1_ms240", "首轮　240 ms"),
        ("round1_ms720", "首轮　720 ms"),
        ("round1_ms3340", "首轮　3,340 ms"),
        ("round2_ms3340", "二轮　3,340 ms"),
        ("round3_ms3340", "三轮　3,340 ms"),
    ]
    graph = Chart(
        "看不清笔时，什么时候能判断配重方向？",
        f"{data['pairs']} 对起姿，{n} 次放笔，遮挡起点分为 12 档。偏心、质量和摩擦都由相机、关节和既有动作估计。",
        930,
    )
    graph.key(785, 43, BEFORE, "原控制器")
    graph.key(965, 43, AFTER, "组合估计")
    graph.text(42, 189, "同拍可用数", 17, DIM)
    for j, title in enumerate(("质量误差 · g", "偏心误差 · mm", "摩擦系数误差")):
        x = 258 + j * 310
        graph.text(x, 189, title, 17, DIM)
        high = max(
            row[k]["mae"][model][j]
            for k, _ in labels
            for model in ("actor", "combined")
        )
        for i, (key, _) in enumerate(labels):
            for model, dy, color in (("actor", 0, BEFORE), ("combined", 19, AFTER)):
                y = 212 + i * 72 + dy
                v = row[key]["mae"][model][j]
                length = 194 * v / max(high, 0.00001)
                graph.rect(x, y, length, 11, color, 3)
                graph.text(
                    x + length + 9,
                    y + 11,
                    f"{v:.3f}" if j == 2 else f"{v:.2f}",
                    15,
                    color,
                )
    for i, (k, name) in enumerate(labels):
        y = 224 + i * 72
        graph.text(42, y, name, 18)
        graph.text(42, y + 22, f"{row[k]['eligible']} / {n}", 15, DIM)
    graph.rect(42, 564, 1116, 1, LINE)
    graph.text(42, 605, "三轮中曾报告偏心方向", 19, weight=600)
    for x, c, label in (
        (857, AFTER, "全对"),
        (993, RED, "曾报错"),
        (1120, DIM, "未报告"),
    ):
        graph.text(x, 605, label, 17, c, "end")
    for i, (rule, name) in enumerate(
        (
            ("direct", "单看预判器"),
            ("after_entry", "延后至 240 ms"),
            ("weighted_only", "使用组合估计"),
            ("agreement", "再要求三份同向"),
        )
    ):
        stats = data["continuous_sign"][rule]
        correct = stats["reported"] - stats["ever_wrong"]
        y = 648 + i * 43
        graph.text(42, y, name, 18)
        x = 245
        for col, v, c in (
            (857, correct, AFTER),
            (993, stats["ever_wrong"], RED),
            (1120, stats["silent"], GRAY),
        ):
            width = 500 * v / n
            graph.rect(x, y - 15, width, 15, c)
            x += width
            graph.text(col, y, v, 19, c if c != GRAY else DIM, "end", 600)
    graph.rect(42, 808, 1116, 1, LINE)
    graph.text(
        42,
        844,
        "上图的两种读数在每一行采用相同样本，报告平均绝对误差。即使偏心符号被暂缓，内部偏心估计仍计入误差。",
        16,
        DIM,
    )
    graph.text(
        42,
        873,
        "下图按放笔计数。全对要求至少报告过一次且从未报错。三份估计一致时仍须通过方向与幅值检查。",
        16,
        DIM,
    )
    graph.text(
        42,
        902,
        "组合结果只用于旁路判断。图中的误差变化不能解释为控制成功率的提升。",
        16,
        DIM,
    )
    graph.save("properties")


def deadlines():
    raw = read("deadline_diagnostics")["example"]
    test = read("long_gap")
    d = test["long_gap"]
    bound = test["deadline_ms"]
    data = d["deadlines"]
    chart = Chart(
        "末次可靠曝光之后，预判能用多久？",
        "上图回看先前的一次失败。下表在新一批扩围试验上比较两种显示期限，其他条件和动作相同。",
        878,
    )
    chart.text(
        42, 184, "已知失败　/　编号 254，首轮，预判 20 ms 后的有向轴", 19, weight=600
    )
    chart.key(692, 184, AFTER, "两者都报告")
    chart.key(874, 184, GOLD, "仅原规则报告")
    chart.key(1053, 184, GRAY, "均暂缓")
    left = 115
    pixels = 1018
    base = 462
    scale = 1.69
    chart.rect(left, base - 120 * scale, pixels, 30 * scale, "#321f27")
    for deg in (0, 30, 60, 90, 120):
        y = base - scale * deg
        chart.text(98, y + 5, f"{deg}°", 15, RED if deg == 90 else DIM, "end")
        chart.rect(left, y, pixels, 1, RED if deg == 90 else LINE)
    chart.text(
        left + pixels - 12, base - scale * 111 + 7, "误差超过 90°", 15, RED, "end"
    )
    h = 20
    ticks = raw["issued_ms"]
    coords = []
    for i, (t, angle, allowed, age) in enumerate(
        zip(
            ticks,
            raw[str(h)]["error_deg"],
            raw[str(h)]["shown"],
            raw["age_ms"],
            strict=True,
        )
    ):
        x = left + pixels * i / (len(ticks) - 1)
        y = base - scale * angle
        color = GRAY if not allowed else AFTER if age + h <= bound else GOLD
        coords.append((x, y, color))
        if i % 4 == 0:
            chart.text(x, 488, f"{t}", 15, DIM, "middle")
        if t in (760, 860):
            label = "末次定位到达" if t == 760 else "短期限开始暂缓"
            chart.rect(x, 247, 1, base - 247, BEFORE)
            chart.text(x, 235, label, 16, BEFORE, "middle")
    points = " ".join(f"{x:.2f},{y:.2f}" for x, y, _ in coords)
    chart.lines.append(
        f'<polyline points="{points}" fill="none" stroke="{DIM}" stroke-width="1.5"/>'
    )
    for x, y, c in coords:
        chart.lines.append(
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5.5" fill="{c}" stroke="{BG}" stroke-width="1.5"/>'
        )
    chart.text(623, 515, "发出预判的时刻 / ms", 15, DIM, "middle")
    chart.rect(42, 541, 1116, 1, LINE)
    chart.text(
        42,
        582,
        f"独立验证　/　{d['pairs']} 对起姿，左半幅每 480 ms 遮挡 280 ms",
        19,
        weight=600,
    )
    chart.text(42, 632, "曝光至目标的时限", 17, DIM)
    for x, h in ((471, 20), (711, 40), (950, 80)):
        chart.text(x, 632, f"预判 {h} ms　报告 / 报反", 16, DIM, "end")
    chart.text(1140, 632, "曾报反的放笔", 16, DIM, "end")
    for i, (key, label, c) in enumerate(
        (
            ("standard", "原规则　260 ms", BEFORE),
            ("quarter_turn", f"缩短到　{bound} ms", AFTER),
        )
    ):
        y = 682 + 48 * i
        chart.text(42, y, label, 19, c, weight=600)
        for x, h in ((471, 20), (711, 40), (950, 80)):
            r = data[key][str(h)]
            chart.text(
                x, y, f"{r['reported']:,} / {r['reversals']:,}", 19, c, "end", 600
            )
        chart.text(
            1140, y, f"{data[key]['ever_wrong']} / {d['placements']}", 19, c, "end", 600
        )
    chart.rect(42, 763, 1116, 1, LINE)
    chart.text(
        42,
        804,
        "报告和报反按时刻计。右列按放笔计，同一支笔多个时距或多轮中出现过一次报反就记一次。",
        16,
        DIM,
    )
    chart.text(
        42,
        835,
        "缩短时限只会隐藏过期预判，不会修正错误轨迹或让滑脱的笔回到手中。",
        16,
        DIM,
    )
    chart.save("deadlines")


if __name__ == "__main__":
    pose()
    stops()
    if (BASE / "partial.json").exists():
        partial()
    if (BASE / "shifted.json").exists():
        properties()
    if (BASE / "deadline_diagnostics.json").exists() and (
        BASE / "long_gap.json"
    ).exists():
        deadlines()
