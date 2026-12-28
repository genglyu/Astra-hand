"""Read signed, paired experimental results and draw the offline evidence figures."""

import csv

import numpy as np
from glove_digest import REPO, RMS, TARGET, load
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


def samples(name, run):
    with (TARGET / f"{name}.csv").open() as f:
        return {v["case"]: v for v in csv.DictReader(f) if v["run"] == run}


def frame(title, note, kicker, number):
    im = page(title, kicker, note, number)
    panel(im, (60, 175), 935, 785)
    panel(im, (1025, 175), 835, 785)
    return im, ImageDraw.Draw(im)


def title(img, xy, text):
    label(img, xy, text, 33, TEXT, "Bold")


def axes(img, box, xs, ys, *, xformat=str, yformat=str):
    x1, y1, x2, y2 = box
    draw = ImageDraw.Draw(img)

    def x(u):
        return x1 + (float(u) - xs[0]) * (x2 - x1) / (xs[-1] - xs[0])

    def y(u):
        return y2 - (float(u) - ys[0]) * (y2 - y1) / (ys[-1] - ys[0])

    for k in xs:
        draw.line([(x(k), y1), (x(k), y2)], fill=LINE, width=2)
        label(img, (x(k), y2 + 31), xformat(k), 22, MUTED, anchor="mm", mono=True)
    for k in ys:
        draw.line([(x1, y(k)), (x2, y(k))], fill=LINE, width=2)
        label(img, (x1 - 15, y(k)), yformat(k), 22, MUTED, anchor="rm", mono=True)
    return x, y


def point(draw, x, y, color, r=5):
    draw.ellipse((x - r, y - r, x + r, y + r), fill=color)


def precision(report):
    im, d = frame(
        "换向历史如何影响关节跟踪",
        "固定右腕   /   22 轴   /   512 组独立复核",
        "TRACKING",
        6,
    )
    title(im, (103, 237), "同一只虚拟手，配对比较两种补偿")
    label(im, (112, 305), "纵轴    含滞回的补偿误差  /  °", 25, TEAL)
    v = np.arange(7) * 0.05
    x, y = axes(
        im,
        (210, 350, 890, 795),
        v,
        v,
        xformat=lambda z: f"{z:.2f}",
        yformat=lambda z: f"{z:.2f}",
    )
    d.line([(x(0), y(0)), (x(0.30), y(0.30))], fill=MUTED, width=2)
    linear = samples("tracking", "repeat_linear")
    memory = samples("tracking", "repeat_memory")
    for k in linear:
        a, b = float(linear[k][RMS]), float(memory[k][RMS])
        point(d, x(a), y(b), TEAL if a > b else AMBER, 4)
    n = report["comparisons"]["repeat_linear_to_repeat_memory"][
        "rms_reduction_percent"
    ]["lower_in_second"]
    label(im, (243, 396), f"{n} 点在等误差线下方", 26, TEAL, "Medium")
    label(im, (243, 437), f"另 {len(linear) - n} 点未改善", 24, AMBER)
    label(im, (550, 898), "横轴    线性补偿误差  /  °", 25, MUTED, anchor="mm")
    title(im, (1065, 237), "开合误差与全项通过数")
    for pos, word in zip(
        [1065, 1475, 1640, 1810], ["补偿模型", "中位数", "95 分位", "通过"], strict=True
    ):
        label(im, (pos, 317), word, 24, MUTED, anchor="lm" if pos == 1065 else "rm")
    for i, (key, name, col) in enumerate(
        [
            ("linear", "线性", TEXT),
            ("elastic", "非线性曲线", BLUE),
            ("memory", "曲线和滞回", TEAL),
        ]
    ):
        r = report["tracking"]["repeat_" + key]
        yy = 379 + i * 72
        d.line([(1065, yy - 33), (1810, yy - 33)], fill=LINE, width=2)
        label(im, (1065, yy), name, 28, col, "Medium")
        for xx, s in zip(
            [1475, 1640, 1810],
            (f"{r[RMS]['median']:.4f}°", f"{r[RMS]['p95']:.4f}°", f"{r['pass']}/512"),
            strict=True,
        ):
            label(im, (xx, yy), s, 27, col, anchor="rm", mono=True)
    pair = report["comparisons"]["repeat_linear_to_repeat_memory"][
        "rms_reduction_percent"
    ]
    d.line([(1065, 585), (1810, 585)], fill=LINE, width=2)
    label(im, (1065, 645), "相对线性补偿的配对误差降幅中位数", 26, MUTED)
    label(im, (1060, 730), f"{pair['median']:.1f}%", 70, TEAL, "Bold")
    a, b = pair["median_ci95"]
    label(
        im,
        (1065, 814),
        f"按虚拟手重抽样 10,000 次    95% 区间 {a:.1f}% 至 {b:.1f}%",
        25,
        TEXT,
    )
    label(im, (1065, 893), "单场取开与合两段中较大的运动均方根误差。", 25, MUTED)
    footer(
        im,
        "三组均使用同一批非线性卷簧、噪声和延迟。补偿器只能读取名义标定和关节反馈。",
        "仿真结果   /   无实机数据",
    )
    im.save(TARGET / "precision.png")


def support(report):
    im, d = frame(
        "断电能抓住，姿态仍可能漂移",
        "30 秒持握   /   32 组配对   /   同一闭合时序",
        "STATIC HOLD",
        7,
    )
    title(im, (103, 237), "圆柱在持握期间的最大转角  /  °")
    for i, (color, word) in enumerate(
        [(BLUE, "原手"), (TEAL, "卷簧接管"), (AMBER, "完全断电")]
    ):
        xx = 122 + i * 245
        point(d, xx, 305, color, 7)
        label(im, (xx + 18, 305), word, 25, color)
    x, y = axes(
        im,
        (184, 355, 907, 786),
        np.arange(5) * 0.04,
        np.arange(6) * 5,
        xformat=lambda z: f"{z:.2f}",
    )
    d.line([(x(0), y(10)), (x(0.16), y(10))], fill="#dcabb2", width=3)
    label(im, (x(0.16) - 9, y(10) - 24), "10° 上限", 23, RED, anchor="rm")
    data = samples("hold", "matched")
    for v in data.values():
        if v["policy"] == "cancel":
            continue
        color = {"off": AMBER, "stock": BLUE, "transfer": TEAL}[v["policy"]]
        point(d, x(v["static_cost_Nm2"]), y(v["rotation_deg"]), color, 6)
    label(
        im,
        (550, 872),
        "稳定阶段 22 轴电机力矩平方和的时间均值  /  N²·m²",
        24,
        TEXT,
        anchor="mm",
    )
    label(im, (550, 917), "抵消卷簧一组超出横轴范围，见右表。", 22, MUTED, anchor="mm")
    title(im, (1065, 237), "所有条件均未掉落")
    data = report["hold"]["matched"]
    for pos, word in zip(
        [1065, 1500, 1649, 1815],
        ["方式", "出力中位数", "转角中位数", "姿态合格"],
        strict=True,
    ):
        label(im, (pos, 317), word, 23, MUTED, anchor="lm" if pos == 1065 else "rm")
    for i, (key, name, col) in enumerate(
        [
            ("stock", "原手", BLUE),
            ("cancel", "持续抵消卷簧", TEXT),
            ("transfer", "卷簧接管", TEAL),
            ("off", "完全断电", AMBER),
        ]
    ):
        r = data[key]
        yy = 377 + i * 67
        d.line([(1065, yy - 33), (1810, yy - 33)], fill=LINE, width=2)
        label(im, (1065, yy), name, 27, col, "Medium")
        values = [
            f"{r['static_cost_Nm2']['median']:.4f}",
            f"{r['rotation_deg']['median']:.1f}°",
            f"{r['aligned']}/32",
        ]
        for xx, s in zip([1500, 1649, 1815], values, strict=True):
            label(im, (xx, yy), s, 27, col, anchor="rm", mono=True)
    pair = data["reduction_percent_static_cost_Nm2"]
    d.line([(1065, 620), (1810, 620)], fill=LINE, width=2)
    label(im, (1065, 681), "卷簧接管后，配对电机出力降幅中位数", 26, MUTED)
    label(im, (1060, 764), f"{pair['median']:.1f}%", 70, TEAL, "Bold")
    a, b = pair["median_ci95"]
    label(
        im,
        (1065, 846),
        f"95% 区间 {a:.1f}% 至 {b:.1f}%    {pair['lower_in_second']}/32 组降低",
        26,
        TEXT,
    )
    label(im, (1065, 908), "姿态合格要求全程位移 ≤ 10 mm，转角 ≤ 10°。", 24, MUTED)
    footer(
        im,
        "横轴从第 1.5 秒计至第 30 秒。电机力矩平方和不能直接换算为电流、温升或续航。",
        "固定腕   /   重力 9.81 m/s²",
    )
    im.save(TARGET / "hold.png")


def trace(d, axes_xy, time, values, color, width=3):
    x, y = axes_xy
    d.line(
        [(x(a), y(b)) for a, b in zip(time, values, strict=True)],
        fill=color,
        width=width,
        joint="curve",
    )


def stability(report):
    im, d = frame(
        "屈指后静止时，为什么还在振荡",
        "第 027 组   /   编码延迟 18 ms   /   下发延迟 12 ms",
        "OSCILLATION",
        8,
    )
    title(im, (103, 237), "食指近端指间关节的末段误差  /  °")
    title(im, (1065, 237), "22 轴中最大的环路增益")
    left = axes(im, (185, 369, 901, 776), np.arange(7) * 100, [-2, -1, 0, 1, 2])
    right = axes(im, (1158, 369, 1794, 776), [8, 12, 16, 20, 24], [0, 0.5, 1, 1.5, 2])
    x, y = right
    d.line([(x(8), y(1)), (x(24), y(1))], fill=MUTED, width=2)
    label(im, (x(24) - 6, y(1) - 25), "增益 1", 22, MUTED, anchor="rm")
    with (TARGET / "oscillation.csv").open() as f:
        signals = list(csv.DictReader(f))
    with (TARGET / "modes.csv").open() as f:
        gains = list(csv.DictReader(f))
    for i, (ctrl, name, color) in enumerate(
        [("project", "原控制器", AMBER), ("capped", "限制慢速比例增益", TEAL)]
    ):
        data = [
            v for v in signals if v["controller"] == ctrl and v["movement"] == "curl"
        ]
        e = np.array([float(v["pip_error_deg"]) for v in data])
        trace(d, left, [v["ms"] for v in data], e, color, 4)
        delays = range(8, 25)
        worst = [
            max(
                float(v["gain"])
                for v in gains
                if v["controller"] == ctrl and int(v["encoder_ms"]) == h
            )
            for h in delays
        ]
        np.testing.assert_allclose(
            max(worst), report["stability"][ctrl]["worst"]["gain"]
        )
        trace(d, right, delays, worst, color, 4)
        for a, b in zip(delays, worst, strict=True):
            point(d, x(a), y(b), color, 6)
        xx = 122 + i * 354
        point(d, xx, 309, color, 7)
        label(im, (xx + 18, 309), f"{name}   {np.ptp(e):.3f}°", 25, color, "Medium")
        xx = 1078 + i * 360
        point(d, xx, 309, color, 7)
        label(im, (xx + 18, 309), f"最高 {max(worst):.3f}", 25, color, "Medium")
    label(im, (550, 866), "屈指后静止窗口  /  ms", 25, TEXT, anchor="mm")
    label(
        im,
        (550, 914),
        "食指没有安装弹簧。曲线标注为该轴峰峰值。",
        23,
        MUTED,
        anchor="mm",
    )
    label(im, (1470, 866), "编码反馈延迟  /  ms", 25, TEXT, anchor="mm")
    label(
        im,
        (1450, 914),
        "右图按固定电机参数扫描，取相位首次到达 −180° 处。",
        22,
        MUTED,
        anchor="mm",
    )
    footer(
        im,
        "振荡出现在没有弹簧的食指。右图的单轴线性近似用于定位延迟问题，接触状态仍须单独验证。",
        "仿真轨迹   /   采样 1 kHz",
    )
    im.save(TARGET / "stability.png")


def calibration(report):
    from glove_identify import estimate, predict, read, records

    ex = read(REPO / "research/elastic/middle_mcp_synthetic.csv")[9]
    fit, _ = records(ex["fit"])
    test, _ = records(ex["test"])
    seconds = 0.004 * np.arange(len(test))
    im, d = frame(
        "同一角度，换向之后的力矩会不同",
        "虚拟台架   /   6 只手 × 16 根助力轴   /   留出反转轨迹",
        "CALIBRATION",
        9,
    )
    title(im, (103, 237), "未参与标定的中指指根轨迹")
    label(im, (115, 301), "关节角  /  °", 24, TEXT)
    coords = axes(im, (185, 349, 897, 489), range(9), [0, 45, 90])
    trace(d, coords, seconds, np.rad2deg(test[:, 0]), BLUE, 4)
    label(im, (115, 585), "模型力矩减去台架读数  /  mN·m", 24, TEXT)
    coords = axes(im, (185, 634, 897, 795), range(9), [-25, 0, 25])
    for i, (key, word, color) in enumerate(
        [("curve", "仅曲线", AMBER), ("memory", "曲线和滞回", TEAL)]
    ):
        r = (predict(estimate(fit, key), test) - test[:, 2]) * 1e3
        trace(d, coords, seconds, r, color, 2)
        xx = 124 + i * 335
        point(d, xx, 904, color, 7)
        label(
            im,
            (xx + 18, 904),
            f"{word}   {np.sqrt(np.mean(r**2)):.2f}",
            25,
            color,
            "Medium",
        )
    label(im, (907, 904), "时间 / s", 22, MUTED, anchor="rm")
    title(im, (1065, 237), "96 根轴的力矩误差与闭环表现")
    for pos, word in zip(
        [1065, 1442, 1625, 1810], ["模型", "中位数", "95 分位", "开合误差"], strict=True
    ):
        label(im, (pos, 317), word, 24, MUTED, anchor="lm" if pos == 1065 else "rm")
    methods = [
        ("linear", "线性", TEXT),
        ("curve", "非线性曲线", AMBER),
        ("memory", "曲线和滞回", TEAL),
        ("nominal", "未逐件标定", BLUE),
    ]
    for i, (key, word, color) in enumerate(methods):
        yy = 377 + i * 67
        r = report["bench"][key]
        d.line([(1065, yy - 33), (1810, yy - 33)], fill=LINE, width=2)
        label(im, (1065, yy), word, 27, color, "Medium")
        values = ["—", "—"]
        if "held_out" in r:
            values = [f"{r['held_out']['rms_mNm'][p]:.3f}" for p in ("median", "p95")]
        values.append(f"{r[RMS]['median']:.4f}°")
        for xx, v in zip([1442, 1625, 1810], values, strict=True):
            label(im, (xx, yy), v, 27, color, anchor="rm", mono=True)
    d.line([(1065, 624), (1810, 624)], fill=LINE, width=2)
    label(im, (1065, 674), "每只手 32 组开合试验的误差中位数", 26, MUTED)
    label(im, (1065, 735), "手编号", 24, MUTED)
    for k in range(6):
        x = 1285 + 96 * k
        label(im, (x, 735), f"{k + 1:02d}", 23, MUTED, mono=True, anchor="mm")
        for i, (key, word, color) in enumerate(methods[-2:][::-1]):
            y = 795 + i * 58
            if not k:
                label(im, (1065, y), word, 24, color)
            z = report["bench"][key]["per_hand_rms_median_deg"][k]
            label(im, (x, y), f"{z:.3f}", 23, color, mono=True, anchor="mm")
    label(
        im,
        (1065, 916),
        "力矩按轴取均方根误差，单位 mN·m。开合误差单位为度。",
        22,
        MUTED,
    )
    footer(
        im,
        "使用快慢两次全幅扫角标定，在小幅换向和停顿上复核。六只手共享控制器，单件标定只更新力矩模型。",
        "合成数据   /   尚无实机标定",
    )
    im.save(TARGET / "calibration.png")


def isolation(report):
    from glove_digest import FINGERS

    im, d = frame(
        "一根手指微动时，其他手指动了多少",
        "12 组新物性   /   22 轴 × 正反向   /   每个方法 528 次",
        "DIGIT ISOLATION",
        10,
    )
    title(im, (103, 237), "同指保持指腹位置时，其他手指的响应")
    names = ("拇指", "食指", "中指", "无名指", "小指")
    data = list(samples("coupling", "unseen_pad").values())
    label(
        im,
        (108, 304),
        "行是发出动作的手指，列是被观察的手指。格中为峰值的 95 分位。",
        23,
        MUTED,
    )
    for i, word in enumerate(names):
        xx = 310 + 137 * i
        yy = 443 + 86 * i
        label(im, (xx, 366), word, 25, TEXT, anchor="mm")
        label(im, (205, yy), word, 26, TEXT, anchor="rm")
        a = [row for row in data if int(row["digit"]) == i]
        for j in range(5):
            xx = 310 + 137 * j
            changed = [k for k in range(22) if FINGERS[k] == j]
            magnitudes = [
                max(float(r[f"response_{k:02}_deg"]) for k in changed) for r in a
            ]
            v = float(np.percentile(magnitudes, 95))
            ramp = min(1.0, v / 0.40)
            base = np.array([23.0, 41.0, 55.0])
            bg = tuple(
                np.round(base * (1 - ramp) + ramp * np.array([17, 117, 112])).astype(
                    int
                )
            )
            cell = f"{v:.3f}°"
            ink = TEXT
            if i == j:
                cell = "本指"
                bg = "#25303a"
                ink = MUTED
            d.rounded_rectangle((xx - 65, yy - 39, xx + 65, yy + 39), radius=6, fill=bg)
            label(im, (xx, yy), cell, 25, ink, anchor="mm", mono=(i != j))
    label(
        im,
        (109, 874),
        "每次用该指各关节中最大的角度变化，已扣除同条件静止漂移。",
        24,
        TEXT,
    )
    label(im, (109, 918), "食指在这些握姿下未承重，其余各指都与圆柱接触。", 23, MUTED)
    title(im, (1065, 237), "承重指的 432 次微调")
    label(
        im, (1065, 302), "主轴目标 ±1°，达标范围为指令方向的 0.8° 至 1.2°。", 24, MUTED
    )
    for pos, word in zip(
        [1065, 1427, 1560, 1697, 1820],
        ["控制方式", "主轴达标", "中位数", "95 分位", "最大"],
        strict=True,
    ):
        label(im, (pos, 388), word, 23, TEXT, anchor="lm" if pos == 1065 else "rm")
    for i, (key, word, color) in enumerate(
        [
            ("seated", "只动主轴", TEXT),
            ("pad", "指腹补偿", TEAL),
            ("learned", "同指学习", AMBER),
        ]
    ):
        yy = 457 + i * 80
        r = report["coupling"]["unseen_" + key]["contact"]
        d.line([(1065, yy - 37), (1820, yy - 37)], fill=LINE, width=2)
        label(im, (1065, yy), word, 26, color, "Medium")
        values = [f"{r['response_between_0.8_and_1.2_deg']}/{r['n']}"] + [
            f"{r['peak_other_deg'][q]:.3f}°" for q in ("median", "p95", "max")
        ]
        for xx, v in zip([1427, 1560, 1697, 1820], values, strict=True):
            label(im, (xx, yy), v, 25, color, anchor="rm", mono=True)
    d.line([(1065, 660), (1820, 660)], fill=LINE, width=2)
    label(im, (1065, 722), "后三列是其余四指中响应最大的关节。", 25, TEXT)
    r = report["coupling"]["unseen_pad"]["contact"]
    label(
        im,
        (1065, 792),
        f"指腹补偿组未扣除漂移时，峰值中位数为 {r['raw_peak_other_deg']['median']:.3f}°。",
        24,
        TEAL,
    )
    label(im, (1065, 862), "其他手指的目标角始终与静止对照相同。", 24, MUTED)
    label(im, (1065, 909), "握住同一物体时，接触力仍能使邻指位移。", 24, MUTED)
    footer(
        im,
        "同指辅助量的向量长度最多为主指令的 2.5 倍。正反向及 22 根轴共用同一组物性，独立样本为 12 组。",
        "固定腕   /   无触觉输入",
    )
    im.save(TARGET / "independence.png")


def duration(report):
    im, d = frame(
        "握住时省下的出力，松手时可能又花掉",
        "32 组配对   /   持握 30 秒   /   完整周期 36.32 秒",
        "MOTOR LOAD",
        11,
    )
    title(im, (103, 237), "与原手相比，电机出力降低了多少")
    styles = [("static_cost_Nm2", "静止阶段", TEAL), ("cycle_Nm2s", "整个动作", AMBER)]
    for i, (_, word, color) in enumerate(styles):
        xx = 119 + 220 * i
        point(d, xx, 309, color, 7)
        label(im, (xx + 18, 309), word, 25, color)
    label(im, (938, 309), "点为中位数，线为 95% 区间", 23, MUTED, anchor="rm")

    def x(u):
        return 303 + (u + 60) * (876 - 303) / 140

    for tick in range(-60, 81, 20):
        d.line(
            [(x(tick), 366), (x(tick), 802)], fill=TEXT if tick == 0 else LINE, width=2
        )
        label(im, (x(tick), 835), f"{tick}%", 21, MUTED, anchor="mm", mono=True)
    vals = report["duty"]
    for i, num in enumerate((0, 50, 100)):
        yy = 438 + 142 * i
        label(im, (112, yy), f"拇指 {num}%", 26, TEXT, "Medium")
        ratios = vals[f"transfer{num:03}"]
        for step, (k, _, color) in enumerate(styles):
            item = ratios["reduction_percent_" + k]
            y = yy - 27 + step * 54
            lo, hi = item["median_ci95"]
            mid = item["median"]
            d.line([(x(lo), y), (x(hi), y)], fill=color, width=4)
            for xx in [x(lo), x(hi)]:
                d.line([(xx, y - 7), (xx, y + 7)], fill=color, width=3)
            point(d, x(mid), y, color, 9)
            xx, anchor = (x(max(hi, 0)) + 17, "lm") if hi < 55 else (x(lo) - 17, "rm")
            label(im, (xx, y), f"{mid:+.1f}%", 23, color, anchor=anchor, mono=True)
    label(
        im,
        (112, 909),
        "正值表示负担减轻，负值表示增加。每组分别与原手配对。",
        23,
        MUTED,
    )
    title(im, (1065, 237), "各阶段的力矩平方积分  /  N²·m²·s")
    label(im, (1065, 307), "同一组长指弹簧，分别调节拇指的四根助力轴。", 24, MUTED)
    keys = ["stock", "transfer000", "transfer050", "transfer100"]
    labels = ["原手", "拇指 0%", "拇指 50%", "拇指 100%"]
    for xx, word in zip(
        [1065, 1352, 1498, 1640, 1812],
        ["方案", "取物", "持握", "再张开", "全程"],
        strict=True,
    ):
        label(im, (xx, 389), word, 24, MUTED, anchor="lm" if xx == 1065 else "rm")
    for i, (key, word) in enumerate(zip(keys, labels, strict=True)):
        y = 459 + 75 * i
        d.line([(1065, y - 36), (1812, y - 36)], fill=LINE, width=2)
        label(im, (1065, y), word, 25, BLUE if i == 0 else TEXT, "Medium")
        for xx, metric, color in zip(
            [1352, 1498, 1640, 1812],
            ["close", "hold", "reopen", "cycle"],
            [TEXT, TEAL, TEXT, AMBER],
            strict=True,
        ):
            v = vals[key][metric + "_Nm2s"]["median"]
            label(im, (xx, y), f"{v:.2f}", 27, color, mono=True, anchor="rm")
    d.line([(1065, 724), (1812, 724)], fill=LINE, width=2)
    label(im, (1065, 777), "每列分别取中位数，分段数值不能直接相加。", 23, MUTED)
    u, v = [
        vals["transfer050"]["reduction_percent_" + k]["lower_in_second"]
        for k, _, _ in styles
    ]
    label(im, (1065, 849), f"拇指 50% 时，{u}/32 组静态出力下降。", 25, TEAL)
    label(im, (1065, 905), f"计入取物和张开，{v}/32 组的全程积分下降。", 25, AMBER)
    footer(
        im,
        "静止阶段从持握第 1.5 秒开始。各弹簧组保留独立阻尼，0% 仅移除拇指弹力和滞回。",
        "仿真出力   /   未测电耗",
    )
    im.save(TARGET / "duty.png")


def unload(report):
    im, d = frame(
        "松手时，哪根关节需要先动",
        "固定腕   /   拇指助力 50%   /   持握 30 秒后释放",
        "RELEASE",
        12,
    )
    title(im, (103, 237), "小指掌骨角度  /  °")
    label(im, (941, 237), "第 000 组", 25, MUTED, anchor="rm")
    colors = (
        ("step", "立即切换", RED),
        ("ramp", "平滑 140 ms", BLUE),
        ("short", "提前 + 40 ms", TEAL),
    )
    with (TARGET / "unload_trace.csv").open() as f:
        trace = list(csv.DictReader(f))
    x, y = axes(
        im, (182, 371, 925, 780), [0, 100, 200, 300, 400], [-1, 0, 1, 2, 3, 4, 5]
    )
    d.rectangle((x(0), y(0), x(400), y(-1)), fill=(63, 35, 40))
    d.line([(x(0), y(0)), (x(400), y(0))], fill=TEXT, width=2)
    label(im, (x(10), y(-0.59)), "低于下限", 21, RED)
    for i, (k, name, color) in enumerate(colors):
        xx = 120 + 272 * i
        point(d, xx, 310, color, 7)
        label(im, (xx + 19, 310), name, 25, color)
        samples = [
            (x(float(r["ms"])), y(float(r["pinky_CMC_deg"])))
            for r in trace
            if r["method"] == k and 0 <= int(r["ms"]) <= 400
        ]
        d.line(samples, fill=color, width=5)
    label(im, (548, 876), "开始卸力后的时间  /  ms", 24, MUTED, anchor="mm")
    label(im, (105, 917), "角度来自仿真关节。软止挡允许短暂超出几何下限。", 23, MUTED)

    title(im, (1065, 237), "相同握姿下的五种松手方式")
    for xx, word in zip(
        [1064, 1442, 1567, 1698, 1818],
        ["过渡", "越界", "力矩步差", "冲量", "脱离"],
        strict=True,
    ):
        label(im, (xx, 320), word, 23, MUTED, anchor="lm" if xx == 1064 else "rm")
    for xx, word in zip(
        [1442, 1567, 1698, 1818], ["组", "N·m", "N·s", "ms"], strict=True
    ):
        label(im, (xx, 358), word, 21, MUTED, anchor="rm")
    batch = report["release"]["release"]
    for i, (method, desc, color) in enumerate(
        (
            ("step", "立即切换", RED),
            ("early", "只提前本轴", TEXT),
            ("ramp", "只平滑 140 ms", BLUE),
            ("advance", "提前 + 140 ms", TEXT),
            ("short", "提前 + 40 ms", TEAL),
        )
    ):
        stats = batch["transfer050_" + method]
        yy = 423 + i * 67
        d.line([(1064, yy - 34), (1818, yy - 34)], fill=LINE, width=2)
        label(im, (1064, yy), desc, 25, color, "Medium")
        values = [
            f"{stats['release_excess_deg_events']}/{stats['n']}",
            f"{stats['peak_step_Nm']['median']:.3f}",
            f"{stats['inter_impulse_Ns']['median']:.3f}",
            f"{stats['clear_ms']['median']:.1f}",
        ]
        for xx, value in zip([1442, 1567, 1698, 1818], values, strict=True):
            label(im, (xx, yy), value, 24, color, anchor="rm", mono=True)
    d.line([(1064, 725), (1818, 725)], fill=LINE, width=2)
    label(im, (1064, 782), "末三列分别取中位数。冲量只计指间接触。", 24, MUTED)
    confirm = report["release"]["release_pairs"]
    for i, (mode, word) in enumerate(
        [("transfer", "常规握持"), ("brace", "握持并纠偏")]
    ):
        a, b = [
            confirm[f"{mode}050_{m}"]["release_excess_deg_events"]
            for m in ("quick", "short")
        ]
        label(
            im,
            (1064, 844 + 54 * i),
            f"另 32 组{word}，固定 40 ms，提前后越界 {a} → {b} 组。",
            24,
            TEAL,
        )
    footer(
        im,
        "本轴距端点不足 2° 且计划远离时，先移动至多 4°。力矩步差取前 800 ms 所有电机每毫秒变化绝对值的最大值。",
        "仿真   /   编码器反馈",
    )
    im.save(TARGET / "unload.png")


def sizing(report):
    im, d = frame(
        "持续握紧时，哪几个电机省力了",
        "独立卷簧   /   普通圆柱   /   64 组配对复核",
        "MOTOR LOAD",
        13,
    )
    title(im, (105, 238), "相对原手轻握的出力降幅  /  %")
    for x, word, color in [(125, "统一减半", BLUE), (360, "逐轴拟合", TEAL)]:
        point(d, x, 307, color, 7)
        label(im, (x + 18, 307), word, 25, color)
    label(im, (943, 307), "线段表示 95% 区间", 22, MUTED, anchor="rm")
    s = report["sizing"]["verify"]["comparisons"]
    left, width = 342, 481

    def loc(n):
        return left + width * (n + 10) / 90

    for v in (0, 20, 40, 60, 80):
        xx = loc(v)
        d.line([(xx, 373), (xx, 817)], fill=LINE if v else MUTED, width=2)
        label(im, (xx, 850), str(v), 22, MUTED, anchor="mm", mono=True)
    for i, (key, word, units) in enumerate(
        (
            ("static_cost_Nm2", "持握阶段", "力矩平方和"),
            ("cycle_Nm2s", "完整动作", "力矩平方积分"),
            ("largest_rms_Nm", "最吃力的轴", "力矩均方根"),
        )
    ):
        yy = 436 + 156 * i
        label(im, (105, yy - 19), word, 28, TEXT, "Medium")
        label(im, (105, yy + 23), units, 23, MUTED)
        for delta, method, color in ((-23, "half", BLUE), (23, "fitted", TEAL)):
            data = s["stock_to_" + method][key]
            low, high = data["median_ci95"]
            val = data["median"]
            y = yy + delta
            d.line([(loc(low), y), (loc(high), y)], fill=color, width=5)
            for h in (low, high):
                d.line([(loc(h), y - 10), (loc(h), y + 10)], fill=color, width=3)
            point(d, loc(val), y, color, 7)
            label(im, (944, y), f"{val:.1f}%", 27, color, anchor="rm", mono=True)
    label(
        im, (105, 916), "各场分别计算相对变化后取中位数。负值表示出力增加。", 23, MUTED
    )
    title(im, (1067, 238), "各轴持握力矩均方根  /  mN·m")
    for x, word, color in [(1081, "原手轻握", AMBER), (1341, "逐轴拟合", TEAL)]:
        point(d, x, 307, color, 7)
        label(im, (x + 18, 307), word, 25, color)
    with (TARGET / "sizing.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["phase"] == "verify"]

    def values(arm):
        return (
            np.median(
                [
                    [float(r[f"rms_{j:02}_Nm"]) for j in range(22)]
                    for r in rows
                    if r["arm"] == arm
                ],
                axis=0,
            )
            * 1000
        )

    a, b = values("stock"), values("fitted")
    x, y = axes(
        im, (1141, 381, 1811, 753), [0, 4, 8, 12, 16, 21], [0, 35, 70, 105, 140]
    )
    for j in (4, 8, 12, 16):
        d.line([(x(j + 0.5), y(140)), (x(j + 0.5), y(0))], fill=LINE, width=2)
    for j in range(22):
        d.line([(x(j), y(a[j])), (x(j), y(b[j]))], fill=MUTED, width=3)
        point(d, x(j), y(a[j]), AMBER, 6)
        point(d, x(j), y(b[j]), TEAL, 6)
    for j, word in [(2, "拇"), (6.5, "食"), (10.5, "中"), (14.5, "无名"), (19, "小")]:
        label(im, (x(j), 822), word + "指", 23, MUTED, anchor="mm")
    label(im, (1067, 875), "原手的峰值都落在小指第 20 轴。拟合后，", 24, TEXT)
    label(im, (1067, 917), "拇指第 0、1 轴分别在 63 场和 1 场承担峰值。", 24, TEXT)
    footer(
        im,
        "计入合手、持握 30 秒、松手和再张开。正机械功中位数从 1.27 J 增至 2.22 J。实际耗电需要测电流。",
        "仿真   /   固定腕",
    )
    im.save(TARGET / "sizing.png")


def buffer_plot(report):
    im, d = frame(
        "断电后，小指靠什么留在限位内",
        "第 17 轴   /   被动缓冲   /   固定腕持握 30 秒",
        "TRAVEL LIMIT",
        14,
    )
    title(im, (104, 237), "小指掌骨距下限的角度  /  °")
    for x, word, color in [(121, "原止挡", RED), (336, "增加局部缓冲", TEAL)]:
        point(d, x, 306, color, 7)
        label(im, (x + 18, 306), word, 25, color)
    label(im, (941, 306), "开发样本 012", 24, MUTED, anchor="rm")
    with (TARGET / "buffer_trace.csv").open() as f:
        values = list(csv.DictReader(f))
    xr = [0, 5, 10, 15, 20, 25, 30]
    xy = axes(im, (179, 367, 927, 564), xr, [-0.3, 0, 0.3, 0.6, 0.9, 1.2])
    x, y = xy
    d.rectangle((x(0), y(0), x(30), y(-0.3)), fill=(63, 35, 40))
    d.line([(x(0), y(0)), (x(30), y(0))], fill=TEXT, width=2)
    label(im, (105, 651), "原止挡或缓冲件提供的反力矩  /  mN·m", 25, TEXT)
    lower = axes(im, (179, 699, 927, 825), xr, [0, 25, 50])
    for color, pad in [(RED, 0), (TEAL, 1)]:
        rows = [r for r in values if int(r["buffer"]) == pad]
        time = np.array([float(r["ms"]) * 1e-3 for r in rows])
        gap = np.array([float(r["gap_deg"]) for r in rows])
        torque = [1000 * (float(r["stop_Nm"]) + float(r["pad_Nm"])) for r in rows]
        visible = gap <= 1.2
        trace(d, xy, time[visible], gap[visible], color, 4)
        trace(d, lower, time, torque, color, 4)
        point(d, x(time[gap.argmin()]), y(gap.min()), color, 6)
    label(im, (560, 908), "电机出力归零后的时间  /  s", 23, MUTED, anchor="mm")

    title(im, (1064, 237), "48 组新负载的全程检查")

    def row(y, fields, color=TEXT, size=25):
        for i, (xx, word) in enumerate(
            zip((1065, 1446, 1641, 1817), fields, strict=True)
        ):
            label(
                im,
                (xx, y),
                word,
                size,
                color,
                anchor="lm" if i == 0 else "rm",
                mono=i > 0 and y > 370,
            )

    row(310, ["工况", "越界", "最小余量", "姿态合格"], MUTED, 23)
    row(351, ["", "组", "°", "组"], MUTED, 21)
    s = report["buffer"]["confirm"]
    for i, (mode, desc) in enumerate(
        (("powered", "有电松手"), ("fade", "渐进掉电"), ("sudden", "突然断电"))
    ):
        yy = 427 + i * 151
        d.line([(1065, yy - 40), (1817, yy - 40)], fill=LINE, width=2)
        for pad in (0, 1):
            v = s[f"{mode}_{pad}"]
            n = v["n"]
            lo = v["min_gap_deg"]["min"]
            row(
                yy + 60 * pad,
                [
                    desc + ("  + 缓冲" if pad else ""),
                    f"{v['travel_excess_deg_events']}/{n}",
                    f"{lo:.3f}",
                    f"{v['aligned']}/{n}",
                ],
                TEAL if pad else TEXT,
            )
    d.line([(1065, 845), (1817, 845)], fill=LINE, width=2)
    label(im, (1064, 884), "限位检查含合手、持握与再张开。姿态只看圆柱。", 23, MUTED)
    label(im, (1064, 923), "局部缓冲在距下限 1° 内受力，控制器不读取它。", 23, MUTED)
    footer(
        im,
        "左图放大到下限附近，最初约 1.3 秒的角度超出显示范围。掉电 30 秒内，全部关节电机力矩均为零。",
        "仿真   /   额外被动元件",
    )
    im.save(TARGET / "buffer.png")


def limits(report):
    im, d = frame(
        "握住两分钟，圆柱还在原位吗",
        "独立预紧卷簧  /  接触设置、端部反力与松手补偿",
        "HOLD AND RELEASE",
        15,
    )
    title(im, (104, 237), "仍满足位姿要求的场数  /  每组 16 场")
    with (TARGET / "duration.csv").open() as f:
        data = list(csv.DictReader(f))
    modes = ("stock", "powered", "fade", "sudden")
    series = (
        ("原手轻握", TEXT),
        ("逐轴助力", TEAL),
        ("渐进掉电", AMBER),
        ("突然断电", RED),
    )
    for j, (caption, color) in enumerate(series):
        pos = 117 + 213 * j
        point(d, pos, 310, color, 7)
        label(im, (pos + 16, 310), caption, 25, color)
    x, y = axes(im, (166, 368, 914, 666), [0, 30, 60, 90, 120], [0, 4, 8, 12, 16])
    times = report["duration"]["times"]
    for mode, (_, color) in zip(modes, series, strict=True):
        values = [row for row in data if row["arm"] == "native_" + mode]
        events = sorted(
            min(
                (
                    int(v[k])
                    for k in ("first_position_ms", "first_orientation_ms")
                    if v[k]
                ),
                default=121000,
            )
            for v in values
        )
        n = len(values)
        steps = [(x(0), y(n))]
        for ms in events:
            if ms <= 120000:
                steps.extend([(x(ms / 1000), y(n)), (x(ms / 1000), y(n - 1))])
                n -= 1
        steps.append((x(120), y(n)))
        d.line(steps, fill=color, width=4)
        for s in (30, 60, 90, 120):
            test = times[f"native_{mode}_{s}"]
            assert sum(ms > s * 1000 for ms in events) == test["aligned"]
            point(d, x(s), y(test["aligned"]), color, 5)
    label(im, (522, 748), "持握时长  /  s", 23, MUTED, anchor="mm")
    d.line([(104, 787), (945, 787)], fill=LINE, width=2)
    label(im, (104, 832), "曲线使用原接触参数。两种断电方式接近重合。", 25, TEXT)
    label(
        im,
        (104, 878),
        "仅将 impratio 从 5 改为 80，四组到 120 秒均为 16/16。",
        24,
        BLUE,
    )
    label(im, (104, 921), "两种设置共 128 场都握住了圆柱。", 23, MUTED)
    title(im, (1064, 237), "端部缓冲与松手精度")

    def row(y0, items, color=TEXT, size=25, header=False):
        for i, (xx, word) in enumerate(
            zip((1064, 1438, 1634, 1816), items, strict=True)
        ):
            label(
                im,
                (xx, y0),
                word,
                size,
                color,
                anchor="rm" if i else "lm",
                mono=i > 0 and not header,
            )

    label(im, (1064, 302), "另 12 组，含两套接触设置、三种供电方式，120 秒", 23, MUTED)
    row(369, ["被动缓冲", "关节越界", "握住", "位姿合格"], MUTED, 23, True)
    arms = report["end_stops"]["end_pairs"]["arms"]
    for i, (kind, caption) in enumerate((("single", "小指单端"), ("all", "17 轴双端"))):
        u = [r for k, r in arms.items() if k.endswith("_" + kind)]
        total = sum(r["n"] for r in u)
        row(
            427 + 59 * i,
            [
                caption,
                *[
                    f"{sum(r[k] for r in u)}/{total}"
                    for k in ("travel_excess_deg_events", "retained", "aligned")
                ],
            ],
            TEAL if i else TEXT,
        )
    d.line([(1064, 535), (1816, 535)], fill=LINE, width=2)
    label(im, (1064, 585), "另 16 组，30 秒后松手  /  末段最大误差中位数", 25, TEXT)
    row(649, ["实际缓冲", "无补偿 °", "补偿后 °", "误差降低"], MUTED, 23, True)
    with (TARGET / "reopen.csv").open() as f:
        records = list(csv.DictReader(f))
    for j, pct in enumerate(("80", "100", "120")):
        groups = [
            {
                (r["case"], r["mode"]): float(r["reopen_max_abs_deg"])
                for r in records
                if r["percent"] == pct and r["compensation"] == code
            }
            for code in ("0", "1")
        ]
        a, b = groups
        count = sum(b[k] < a[k] for k in a)
        row(
            701 + 53 * j,
            [
                pct + "%",
                *[f"{np.median(list(g.values())):.4f}" for g in groups],
                f"{count}/{len(a)}",
            ],
            TEAL if pct == "100" else TEXT,
        )
    d.line([(1064, 850), (1816, 850)], fill=LINE, width=2)
    label(
        im, (1064, 893), "每对握姿和持握出力相同。每只手重复三种供电方式。", 23, MUTED
    )
    footer(
        im,
        "位姿判据为全程位移 ≤ 10 mm、转角 ≤ 10°。末段精度取松手后最后 600 ms 全部 22 轴的最坏值。",
        "仿真   /   固定腕",
    )
    im.save(TARGET / "limits.png")


def settle_plot(report):
    im, d = frame(
        "松开物体后，再修正每根手指",
        "握持 30 秒  /  16 组物性  /  双端缓冲  /  576 场",
        "TERMINAL PRECISION",
        16,
    )
    with (TARGET / "settle_trace.csv").open() as f:
        curves = {row["key"]: row for row in csv.DictReader(f)}
    with (TARGET / "settle.csv").open() as f:
        results = list(csv.DictReader(f))
    choices = [
        ("raw", "不补偿", TEXT),
        ("all", "全程查表", BLUE),
        ("late", "延后查表", AMBER),
        ("local", "本轴反馈", TEAL),
    ]
    title(im, (104, 237), "张开到位后，最差关节还偏离多少  /  °")
    for j, (_, caption, color) in enumerate(choices):
        px = 117 + j * 210
        point(d, px, 302, color, 7)
        label(im, (px + 17, 302), caption, 25, color)
    t = np.arange(20, 1201, 20)
    for j, pct in enumerate(("80", "120")):
        top = 402 + 283 * j
        label(
            im,
            (106, top - 44),
            f"实际缓冲 {pct}%   ·   有电松手，每 20 ms 取峰值后求 16 场中位数",
            23,
            MUTED,
        )
        xy = axes(
            im,
            (169, top, 935, top + 172),
            [0, 200, 400, 600, 800, 1000, 1200],
            [0, 0.1, 0.2, 0.3, 0.4],
        )
        x, y = xy
        for method, _, color in choices:
            median = np.median(
                [
                    [
                        float(
                            curves[f"{i:03}_powered_{pct}_{method}"][f"ms_{k - 20:04}"]
                        )
                        for k in t
                    ]
                    for i in range(16)
                ],
                axis=0,
            )
            trace(d, xy, t, median, color, 4)
            point(d, x(t[-1]), y(median[-1]), color, 5)
    label(im, (542, 924), "松手后 2.4 s 起，经过的时间  /  ms", 23, MUTED, anchor="mm")

    title(im, (1064, 237), "精度和松手代价")
    label(im, (1064, 300), "每种方法 144 场，含三种实际强度和三种供电方式", 23, MUTED)

    def row(at, words, color=TEXT, head=False):
        for j, (xx, word) in enumerate(
            zip((1064, 1435, 1634, 1816), words, strict=True)
        ):
            label(
                im,
                (xx, at),
                word,
                23 if head else 26,
                color,
                anchor="rm" if j else "lm",
                mono=not head and j > 0,
            )

    row(371, ["方法", "误差中位数", "≤ 0.10°", "积分中位数"], MUTED, True)
    row(414, ["", "°", "场", "N²·m²·s"], MUTED, True)
    for j, (method, name, color) in enumerate(choices):
        a = [v for v in results if v["method"] == method]
        err = np.array([float(v["reopen_max_abs_deg"]) for v in a])
        cost = [float(v["reopen_Nm2s"]) for v in a]
        yy = 484 + 72 * j
        d.line([(1065, yy - 36), (1816, yy - 36)], fill=LINE, width=2)
        row(
            yy,
            [
                name,
                f"{np.median(err):.4f}",
                f"{sum(err <= 0.10)}/{len(a)}",
                f"{np.median(cost):.3f}",
            ],
            color,
        )
    d.line([(1065, 739), (1816, 739)], fill=LINE, width=2)
    active = [v for v in results if v["method"] == "local"]
    latest = max(int(v["last_over_0_10_ms"]) for v in active)
    peak = max(float(v["reopen_max_pp_deg"]) for v in active)
    label(
        im, (1064, 797), f"本轴反馈最迟 {latest} ms 后进入并保持在 0.10° 内。", 25, TEAL
    )
    label(im, (1064, 849), f"末段最差轴的峰峰值最大为 {peak:.4f}°。", 25, TEXT)
    label(
        im, (1064, 912), "积分覆盖整段松手，计全部 22 轴的电机力矩平方和。", 23, MUTED
    )
    footer(
        im,
        "右表误差取最后 600 ms 内全部关节的最大值。末段反馈只读本轴角度，手指离开物体前的轨迹与不补偿时相同。",
        "仿真   /   固定腕",
    )
    im.save(TARGET / "settle.png")


if __name__ == "__main__":
    result = load(TARGET / "summary.json")
    precision(result)
    support(result)
    stability(result)
    calibration(result)
    isolation(result)
    duration(result)
    unload(result)
    sizing(result)
    buffer_plot(result)
    limits(result)
    settle_plot(result)
