"""A4 recording form and cut-out optical baselines. Run with system pycairo."""

import math

import cairo
from card_data import COLORS, HERE, LENGTHS

DARK = "#182b40"
BLUE = "#195884"
GREEN = "#006e64"
MUTED = "#445c70"
RULE = "#bac9d3"
WHITE = "#ffffff"
LIGHT = "#eff4f6"
S = 72.0 / 25.4


def colour(hexcode):
    ctx.set_source_rgb(*(int(hexcode[j : j + 2], 16) / 255.0 for j in (1, 3, 5)))


def text(x, y, value, size=3.3, ink=DARK, bold=False, align=0):
    ctx.select_font_face(
        "Noto Sans CJK SC",
        cairo.FONT_SLANT_NORMAL,
        cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL,
    )
    colour(ink)
    ctx.set_font_size(size)
    w = ctx.text_extents(value).x_advance
    px = x - align * w
    assert px >= 3.0 and px + w <= 207.0, (px, w, value)
    ctx.move_to(px, y)
    ctx.show_text(value)
    return px + w


def line(x1, y1, x2, y2, ink=RULE, width=0.24):
    ctx.move_to(x1, y1)
    ctx.line_to(x2, y2)
    ctx.set_line_width(width)
    colour(ink)
    ctx.stroke()


def rect(x, y, w, h, ink, outline=None):
    ctx.rectangle(x, y, w, h)
    if ink:
        colour(ink)
        ctx.fill_preserve()
    if outline:
        colour(outline)
        ctx.set_line_width(0.20)
        ctx.stroke()
    else:
        ctx.new_path()


def arrow(x1, y1, x2, y2, ink):
    line(x1, y1, x2, y2, ink, 0.54)
    a = math.atan2(y2 - y1, x2 - x1)
    for angle in [a - 0.46, a + 0.46]:
        line(x2, y2, x2 - 2.5 * math.cos(angle), y2 - 2.5 * math.sin(angle), ink, 0.54)


def dot(x, y, key):
    colour(COLORS[key])
    ctx.arc(x, y, 1.36, 0, math.tau)
    ctx.fill()


def header(name, i):
    text(15, 15, "ASTRA   /   WAVE 01      ·      实验记录", 3.35, BLUE, True)
    text(195, 15, f"纸牌摩擦     {i:02d} / 02", 3.3, MUTED, True, 1)
    line(15, 20, 195, 20, DARK, 0.34)
    text(15, 33, name, 7.2, DARK, True)
    line(15, 279, 195, 279, DARK)
    text(
        15,
        286,
        "双牌各厚 0.20 mm    ·    法向力与切向力用 N    ·    距离用 mm    ·    时间用 s",
        3.0,
        MUTED,
    )


def guidance():
    header("拇指与食指对捏，怎样确认是牌在滑", 1)
    text(
        15,
        43,
        "两张牌预先放到指腹间，手腕固定。只做一次单向慢行程，掌心和另外三指全程避让。",
        3.55,
    )
    rect(15, 51, 180, 59, LIGHT)
    text(20, 58, "相机画面示意", 3.3, BLUE, True)
    text(112, 58, "沿牌边看受力", 3.3, BLUE, True)
    # Exaggerated offsets for legibility.
    rect(28, 70, 50, 32, "#c3dae4", BLUE)
    rect(33, 65, 50, 32, WHITE, MUTED)
    for k, x, y in [("rail", 54, 61.5), ("a", 61, 68), ("b", 42, 99.5)]:
        for side in (-1, 1):
            dot(x + side * (25 if k == "rail" else 8), y, k)
    rect(44, 78, 17, 6, "#808e9e")
    text(52.5, 82.3, "拇指", 3.0, WHITE, True, 0.5)
    arrow(57, 73, 75, 73, GREEN)
    text(85, 69, "A", 3.8, COLORS["a"], True)
    text(23, 100, "B", 3.8, COLORS["b"], True)
    text(20, 107, "画面转正后，向右为正切向。", 3.15, MUTED)
    line(104, 56, 104, 105, RULE)
    rect(120, 78, 61, 2.5, WHITE, MUTED)
    rect(115, 80.5, 61, 2.5, "#c3dae4", BLUE)
    rect(138, 63, 21, 6, "#d9e3e8")
    text(148.5, 67.3, "拇指", 3.3, DARK, True, 0.5)
    rect(138, 92, 21, 6, "#d9e3e8")
    text(148.5, 96.4, "食指", 3.3, DARK, True, 0.5)
    arrow(148, 69.5, 148, 77, DARK)
    arrow(148, 91.5, 148, 84, DARK)
    arrow(149, 75.2, 164, 75.2, GREEN)
    arrow(147, 86.2, 132, 86.2, GREEN)
    text(142, 75, "N", 3.0, DARK, True)
    text(151, 90, "N", 3.0, DARK, True)
    text(166, 76, "剪切", 3.0, GREEN)
    text(112, 107, "牌厚放大示意。两侧夹力不相加。", 3.1, MUTED)
    for y, title, l1, l2 in [
        (
            123,
            "01    先排除指腹滑动",
            "用外侧边缘的红、蓝点估计两张牌的位置和转角。紫点固定在参照平面，点距 50 mm。",
            "同时跟踪指腹外侧标记或记录末节姿态。若先发生指腹相对牌滑动，废弃这次牌间测量。",
        ),
        (
            151,
            "02    对齐时间，统一受力方向",
            "用同一可见事件测每路延迟，做零点、增益和轴向标定。记录空载同姿态力矩与接触位置。",
            "两侧切向力都取手指施加给纸牌的力。若传感器报告反作用力，先反向，再投影到牌面。",
        ),
        (
            179,
            "03    分开读起滑和匀速段",
            "起滑前观察切向与法向力比的峰值。滑动时只取速度稳定段的比值中位数。两侧分别校正自重。",
            "静止时只能给下界。转动、边缘翘起、突跳、遮挡、饱和或两路不一致的样本需要复查。",
        ),
        (
            207,
            "04    用独立台架交叉检查",
            "没有触觉时可用斜板加相机，缓慢倾斜到起滑，静摩擦系数近似为起滑角的正切。",
            "动摩擦用水平拉力计和已称重的滑块。只露出要测的界面，牵引线尽量平行于接触面。",
        ),
    ]:
        text(15, y, title, 4.1, DARK, True)
        text(15, y + 8, l1, 3.34, MUTED)
        text(15, y + 15, l2, 3.34, MUTED)
    line(15, 232, 195, 232)
    text(15, 241, "每次记录", 3.7, GREEN, True)
    text(
        15,
        250,
        "纸牌批次、牌对编号、正背面、纸纹方向、重复次数、温湿度与表面状态。每个条件换多对牌。",
        3.22,
    )
    text(
        15,
        257,
        "按实物安全限制和已校准量程从低载开始。夹力目标、通信频率和接触点均需按实物核实。",
        3.22,
    )
    text(
        15,
        269,
        "第 2 页含实际尺寸标记条。点贴在非接触区，切勿改变两牌间的涂层。",
        3.46,
        BLUE,
        True,
    )


def labels():
    header("光学标记条与记录表", 2)
    text(
        15,
        43,
        "A4 彩色，打印选实际大小或 100%。先用尺量下面两条竖线间的距离，再裁切。",
        3.46,
    )
    line(15, 53, 115, 53, DARK)
    for x in (15, 115):
        line(x, 50, x, 56, DARK, 0.36)
    text(124, 54, "校验长度 100.0 mm", 3.25, BLUE, True)
    text(
        15,
        67,
        "同组两点中心距固定。每个颜色只保留一对，全部沿滑动方向布置。",
        3.5,
        DARK,
        True,
    )
    for i, (k, tag) in enumerate(
        zip(COLORS, ("参照面", "纸牌 A", "纸牌 B", "拇指外侧", "食指外侧"), strict=True)
    ):
        y = 77 + 12 * i
        distance = LENGTHS[k]
        text(15, y + 1.1, tag, 3.3)
        text(57, y + 1.1, f"{int(distance)} mm", 3.14, MUTED, align=1)
        w = distance + 5
        for j in range(2 if i == 0 else 5):
            x = 64 + (w + 4) * j
            rect(x, y - 2.15, w, 4.3, None, "#bcc5cb")
            for dx in (2.5, w - 2.5):
                dot(x + dx, y, k)
    line(15, 134, 195, 134)
    text(
        15,
        144,
        "批次                                     温度              °C       相对湿度                 %       日期",
        3.52,
        DARK,
        True,
    )
    text(
        15,
        154,
        "载荷档                                滑动方向                            标定文件",
        3.39,
        MUTED,
    )
    xs = [15, 37, 62, 89, 111, 135, 158, 195]
    heads = [
        "牌对编号",
        "接触面",
        "载荷 N",
        "速度",
        "起滑峰值",
        "滑动中位",
        "异常与备注",
    ]
    rect(15, 163, 180, 9, LIGHT)
    for j, v in enumerate(heads):
        text((xs[j] + xs[j + 1]) / 2, 169, v, 3.05, BLUE, True, 0.5)
    for x in xs:
        line(x, 163, x, 262)
    for i in range(12):
        line(15, 163 + i * 9, 195, 163 + i * 9)
    text(15, 272, "同一对牌反复摩擦会改变表面，首滑和后续滑动分开记录。", 3.35, MUTED)


if __name__ == "__main__":
    HERE.mkdir(parents=True, exist_ok=True)
    doc = cairo.PDFSurface(str(HERE / "bench.pdf"), 210 * S, 297 * S)
    doc.set_metadata(cairo.PDF_METADATA_TITLE, "双牌摩擦标定与记录表")
    ctx = cairo.Context(doc)
    ctx.scale(S, S)
    for f in (guidance, labels):
        f()
        ctx.show_page()
    doc.finish()
