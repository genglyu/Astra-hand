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


if __name__ == "__main__":
    pose()
    stops()
    if (BASE / "partial.json").exists():
        partial()
