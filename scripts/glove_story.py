"""Contact replay and torque figures for the independent-spiral study.

Only the measured q arrays drive the animation. Graphs read logged torques,
not image cues. All hands are the stock shell with simulated internal springs.
"""

import argparse
import json

import numpy as np
from glove_control import Glove
from glove_cycles import CYCLES, Cycle, trial
from glove_film import camera, graph, ramp
from glove_hysteresis import nominal
from glove_isolation import OUT
from glove_phase import Sequence
from hand import ROOT
from hand_film import (
    AMBER,
    LINE,
    MUTED,
    TEAL,
    TEXT,
    Movie,
    footer,
    label,
    page,
    panel,
)
from PIL import Image, ImageDraw

EXPORT = OUT / "film"
REPORT = ROOT / "reports/elastic"
FPS = 25
LEFT = 60
RIGHT = 980
Y = 222
CUT = 2700
START = 4700
FIRM = 5100


def load_cycle(group, name):
    where = CYCLES / group / name
    with np.load(where.with_suffix(".npz")) as f:
        r = dict(f)
    v = json.loads(where.with_suffix(".json").read_text())
    r["meta"] = v
    return finish(r)


def finish(r):
    r["error"] = np.max(abs(np.rad2deg(r["q"][:-1, :22] - r["ref"])), axis=1)
    r["force"] = r["inter"].sum(1)
    r["normal"] = r["contacts"][:, :6].sum(1)
    r["effort"] = (r["tau"] ** 2).sum(1)
    r["angle"] = np.rad2deg(r["q"][:, 9])
    return r


def problem():
    pairs = []
    for group, kind in [("loops", "plan"), ("recover", "recover")]:
        name = "blackout_021_guard-" + kind
        row = json.loads((CYCLES / group / (name + ".json")).read_text())
        spec = Cycle(**row["test"])
        assert spec.interruption == 576
        meta, r = trial(spec)
        assert abs(row["stroke_peak_22_deg"] - meta["stroke_peak_22_deg"]) < 1e-6
        r["meta"] = meta
        pairs.append(finish(r))
    np.testing.assert_array_equal(
        pairs[0]["q"][: START + 1], pairs[1]["q"][: START + 1]
    )
    return pairs


def data():
    baseline = load_cycle("loops", "fist_000_sync-sync")
    planned = load_cycle("recover", "fist_000_guard-recover")
    nominal_grip = load_cycle("safer", "demo_002_guard-recover")
    left, right = problem()
    for row in (baseline, planned, nominal_grip, left, right):
        assert int(row["stop"]) == START
        assert not row["tau"][CUT:START].any()
        assert row["meta"]["external"] == 0.0
    return (baseline, planned), (left, right), nominal_grip


def draw_sample(studio, row, t):
    if row["q"].shape[1] != 22:
        studio.d.mocap_pos[0, 1] = -0.072 - 0.218 * ramp(t - Sequence.support_ms, 480.0)
    return studio.frame(row["q"][t])


def views():
    a, b, c = data()
    board = Image.new("RGB", (4 * 408, 5 * 304))
    for k, eye in enumerate(
        [
            (0.62, 0.18, 0.8),
            (0.30, 0.05, 0.92),
            (0.97, -0.02, 0.29),
            (0.57, -0.50, 0.72),
        ]
    ):
        for empty in (True, False):
            cam = camera(408, 304, empty, eye, height=0.23)
            try:
                for j, (r, t) in enumerate(
                    [(a[1], 0), (a[0], 850), (a[1], 2700), (b[0], 5150), (c, 3599)]
                ):
                    if empty == (j < 4):
                        board.paste(draw_sample(cam, r, t), (408 * k, 304 * j))
            finally:
                cam.close()
    board.save(EXPORT / "views.png")


def parallel(studio, pair, t, phase, still=False):
    if phase == "close":
        title = "握拳时，让拇指最后合拢"
        note = "主动合拢    /    0.50 倍速"
        names = ("同时合拢", "四指先合，拇指跟进")
        bottom = "相同起姿、关节扰动和卷簧。记录接近阶段不同手指间的法向力，压掌与断电后的被动夹持另计。"
        start, end, top = 0, 2180, 16
        keys = ("指间接触峰值", "N")
        traces = [r["force"] for r in pair]
        index = 1
    elif phase == "open":
        title = "重新张开，先给被压住的手指让路"
        note = "主动张开    /    0.44 倍速"
        names = ("所有关节同步张开", "按编码器测得的姿态规划")
        start, end, top = FIRM, FIRM + 1820, 20
        bottom = "关闭电机两秒，按各自停下时的姿态恢复驱动力。下图取每一刻全手 22 轴中最大的跟踪误差。"
        keys = ("张开阶段最大误差", "°")
        traces = [r["error"] for r in pair]
        index = 2
    else:
        title = "意外断电后，先读手指的实际位置"
        note = "第 21 号反例    /    0.27 倍速"
        names = ("先截断读数，接触方向误判", "先判断分离方向，再限制指令")
        start, end, top = FIRM, FIRM + 1150, 16
        keys = ("卸力后最大误差", "°")
        bottom = "合拢到 576 ms 时突然断电。食指自然外展到约 17°，直接限制为 6.8° 会让规划器把两指的相对位置看反。"
        traces = [r["error"] for r in pair]
        index = 3
    im = page(title, "JOINT ORDER" if index != 3 else "RECOVERY", note, index)
    colors = (AMBER, TEAL)
    x = max(start, min(end - 1, t))
    for left, row, text, col, series in zip(
        [LEFT, RIGHT], pair, names, colors, traces, strict=True
    ):
        panel(im, (left, 164), 880, 812)
        label(im, (left + 28, 199), text, 29, col, "Bold")
        im.paste(draw_sample(studio, row, t), (left + 6, Y + 4))
        label(im, (left + 28, 738), keys[0], 25, MUTED)
        stop = end if still else x + 1
        value = series[start:stop].max()
        formatted = f"{value:.2f}" + (" N" if keys[1] == "N" else "°")
        label(im, (left + 844, 734), formatted, 40, col, "Bold", anchor="rm")
        graph(
            im,
            (left + 94, 808, left + 842, 918),
            [(series, col)],
            start,
            end,
            end - 1 if still else x,
            0.0,
            top,
            keys[1],
            500 if index != 3 else 250,
            step=1,
            reference=x if still else None,
            rounding=0,
        )
    footer(im, bottom, "固定腕   /   9.81 m/s²")
    return im


def position(view, t, phase):
    if phase == "close":
        tight = ramp(t - 940, 900)
    elif phase == "open":
        tight = 1.0 - ramp(t - FIRM - 200, 840)
    elif phase == "case":
        tight = 1.0 - ramp(t - FIRM - 260, 750)
    else:
        raise ValueError(phase)
    eye = (0.85, 0.08, 0.54) if phase != "case" else (0.59, 0.03, 0.86)
    view.view(
        eye=eye,
        up=(0.0, 1.0, 0.0),
        aim=(
            0.035,
            0.022 - (0.005 if phase == "case" else 0.022) * tight,
            0.093 - 0.030 * tight,
        ),
        span=0.222 - (0.043 if phase == "case" else 0.085) * tight,
    )
    return view


def hold_panel(studio, r, t):
    im = page(
        "握住圆柱，关闭全部 22 路电机", "POWER TRANSFER", "180 g     /     正常重力", 4
    )
    panel(im, (60, 166), 952, 804)
    panel(im, (1032, 166), 828, 804)
    im.paste(draw_sample(studio, r, t), (66, 215))
    if t < 2180:
        phase = "拇指最后合拢"
    elif t < CUT:
        phase = "逐渐减小电机出力"
    elif t < START:
        phase = "断电保持"
    elif t < FIRM:
        phase = "重新上电，卸力"
    else:
        phase = "张开放下"
    col = TEAL if CUT <= t < START else TEXT
    label(im, (94, 899), phase, 37, col, "Bold")
    label(im, (972, 900), f"{t * 0.001:5.2f} s", 33, col, mono=True, anchor="rm")
    for y, txt, unit, signal, color in [
        (253, "电机最大绝对力矩", "N·m", np.max(abs(r["tau"]), 1), AMBER),
        (610, "手与圆柱接触法向力之和", "N", r["normal"], TEAL),
    ]:
        label(im, (1070, y - 37), txt, 28, TEXT, "Medium")
        label(
            im,
            (1818, y - 36),
            f"{signal[t]:.2f} {unit}",
            35,
            color,
            "Bold",
            anchor="rm",
        )
        top = max(float(np.max(signal[:7001])) * 1.05, 0.5)
        top = np.ceil(top / 10) * 10 if unit == "N" else np.ceil(top * 2) / 2
        graph(
            im,
            (1158, y + 30, 1812, y + 231),
            [(signal, color)],
            0,
            7000,
            t,
            0.0,
            top,
            unit,
            1000,
            step=2,
            rounding=int(unit != "N"),
        )
        for a in (CUT, START):
            x = 1158 + 654 * a / 7000
            d = ImageDraw.Draw(im)
            for y0 in range(y + 29, y + 230, 12):
                d.line((x, y0, x, y0 + 6), fill=MUTED, width=1)
    label(im, (1068, 920), "虚线之间断电 2 秒，台面已下降。", 25, MUTED)
    footer(
        im,
        "接触力只用于事后核对。控制器只读取关节角和自身指令。断电后由预紧卷簧、被动阻尼和接触共同决定姿态。",
    )
    return im


def memory_plot():
    law = Glove(nominal("memory"))
    y = np.zeros(22)
    j = int(np.flatnonzero(law.indices == 9)[0])
    angle = np.r_[np.arange(0.0, 90.01, 0.25), np.arange(89.75, -0.01, -0.25)]
    result = []
    for a in angle:
        y[9] = np.deg2rad(a)
        result.append(law.torque(y, np.zeros_like(y))[j])
    return angle, np.array(result)


def loop_card():
    im = page(
        "同一个角度，卷簧力矩取决于运动历史",
        "SPIRAL SPRING",
        "中指掌指关节    /    准静态模型",
        5,
    )
    panel(im, (60, 166), 1130, 790)
    panel(im, (1210, 166), 650, 790)
    q, tau = memory_plot()
    x = lambda a: 204 + 920 * a / 90
    y = lambda z: 857 - 535 * (z - 0.10) / 0.26
    d = ImageDraw.Draw(im)
    for p in [0.10, 0.15, 0.20, 0.25, 0.30, 0.35]:
        d.line((x(0), y(p), x(90), y(p)), fill=LINE, width=2)
        label(im, (182, y(p)), f"{p:.2f}", 22, MUTED, anchor="rm", mono=True)
    for p in range(0, 91, 15):
        label(
            im,
            (x(p), y(0.10) + 34),
            str(p) + "°",
            23,
            TEAL if p == 45 else MUTED,
            anchor="mm",
        )
    label(im, (110, 224), "屈曲力矩   /   N·m", 29, TEXT, "Medium")
    label(im, (1124, 224), "关节角增加为握紧方向", 24, MUTED, anchor="rm")
    d.line([x(45), y(0.35), x(45), y(0.1)], fill=MUTED, width=2)
    for sel, col, k in [(slice(0, 361), AMBER, 180), (slice(360, None), TEAL, 540)]:
        points = list(zip(x(q[sel]).tolist(), y(tau[sel]).tolist(), strict=True))
        d.line(points, fill=col, width=6, joint="curve")
        left, top = x(q[k]), y(tau[k])
        d.ellipse((left - 10, top - 10, left + 10, top + 10), fill=col)
        label(
            im,
            (left + (26 if k == 540 else -26), top + (-26 if k == 540 else 31)),
            f"{tau[k]:.3f}",
            29,
            col,
            "Bold",
            anchor="lm" if k == 540 else "rm",
        )
    label(im, (1252, 235), "停在 45° 时", 37, TEXT, "Bold")
    for l, top, i, col in [
        ("从伸直向内握紧", 341, 180, AMBER),
        ("从握紧向外张开", 530, 540, TEAL),
    ]:
        label(im, (1252, top), l, 27, MUTED)
        label(im, (1252, top + 76), f"{tau[i]:.3f} N·m", 49, col, "Bold")
    d.line((1255, 718, 1810, 718), fill=LINE, width=2)
    label(im, (1252, 784), "预紧使接近握拳时仍有屈曲力矩。", 26, TEXT)
    label(im, (1252, 839), "角速度为零，滞回状态仍然保留。", 26, TEXT)
    footer(
        im,
        "角度曲线和摩擦带宽是概念参数。16 轴分别存储历史，不跨手指传力。食指四轴不装卷簧。",
        "仿真模型   /   尚未实测标定",
    )
    return im


def present(render=False):
    a, b, c = data()
    view = camera(868, 468)
    clip = None
    if render:
        clip = Movie(EXPORT / "spiral.mp4", fps=FPS)
    try:
        for phase, group, first, last, poster, speed in [
            ("close", a, 0, 2180, 656, 0.50),
            ("open", a, FIRM, FIRM + 1820, 5590, 0.44),
            ("case", b, FIRM, FIRM + 1150, 5210, 0.27),
        ]:
            still = parallel(position(view, poster, phase), group, poster, phase, True)
            still.save(REPORT / (phase + ".png"))
            if clip is not None:
                n = round((last - first) * 0.001 * FPS / speed)
                for t in np.linspace(first, last - 1, n, dtype=int):
                    frame = parallel(position(view, t, phase), group, t, phase)
                    clip.add(frame)
                clip.add(frame, int(FPS * 1.3))
                print(phase, n, flush=True)
    finally:
        view.close()
    view = camera(
        940, 600, False, eye=(0.70, 0.20, 0.81), height=0.246, aim=(0.035, 0.008, 0.082)
    )
    try:
        hold_panel(view, c, 4080).save(REPORT / "grip.png")
        if clip is not None:
            for t in range(0, 7001, 40):
                frame = hold_panel(view, c, t)
                clip.add(frame)
            clip.add(frame, FPS)
    finally:
        view.close()
    end = loop_card()
    end.save(REPORT / "torque.png")
    if clip is not None:
        clip.add(end, 5 * FPS)
        clip.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--movie", action="store_true")
    p.add_argument("--views", action="store_true")
    opts = p.parse_args()
    EXPORT.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    if opts.views:
        views()
    else:
        present(opts.movie)
