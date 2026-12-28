"""Reproduce the preload tests as a silent instrumented MuJoCo replay.

The only animated input to the hand and the free gauge is each archived
trajectory. No spring mesh is shown for the equivalent joint-level design.
"""

import argparse
import json
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from glove_accuracy import ROOT
from glove_contact import CONTACT, CUT, REOPEN, Test, ramp
from glove_preload import ASSISTED, PRE
from glove_rig import assembly
from hand_film import (
    AMBER,
    BLUE,
    LINE,
    MUTED,
    RED,
    TEAL,
    TEXT,
    Movie,
    Studio,
    footer,
    label,
    page,
    panel,
)
from PIL import Image, ImageDraw

BOARD = PRE / "film"
BASE = ROOT / "blind"
HEADS = ("原手", "双端固定簧片曲线", "加入末端预紧")
COLORS = (BLUE, AMBER, TEAL)
X = (60, 668, 1276)
KEYS = ("stock", "arch", "preload")
FPS = 30


def full_model(empty):
    bench = Test(shape="empty" if empty else "cylinder", system="stock")
    xml = assembly(bench.scene, visual=True, empty=empty)
    m = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    if not empty:
        m.geom("platen").rgba[:] = [0.19, 0.28, 0.37, 1.0]
        m.geom("sample_grip").rgba[:] = [0.13, 0.63, 0.58, 1.0]
    return m


def camera(
    w, h, empty=True, eye=(0.62, 0.18, 0.80), height=0.224, aim=(0.042, -0.002, 0.091)
):
    view = Studio(w, h, full_model(empty)).view(
        eye=eye, up=(0.0, 1.0, 0.0), aim=aim, span=height
    )
    # This model uses a moving bench and a free mesh body, not spring_bench's item.
    view.has_item = False
    return view


class Log:
    def __init__(self, group, name):
        path = CONTACT / group / name
        self.meta = json.loads(path.with_suffix(".json").read_text())
        with np.load(path.with_suffix(".npz")) as f:
            self.q = f["q"]
            self.normal = f["contacts"][:, :6].sum(1)
            self.digit = f["contacts"][:, :6]
            self.opposed = np.minimum(f["contacts"][:, 7], f["contacts"][:, 8])
            self.stops = f["stops"]
            self.spring = f["passive"]
            self.tau = f["tau"]
            self.ref = f["ref"]
            self.a = int(f["start"])
            self.b = int(f["stop"])
        self.empty = self.q.shape[1] == 22
        if not self.empty:
            self.drift = 1000.0 * np.linalg.norm(
                self.q[:, 22:25] - self.q[self.a, 22:25], axis=1
            )

    def frame(self, studio, t):
        if not self.empty:
            studio.d.mocap_pos[0, 1] = -0.072 - 0.218 * ramp(t - 1050, 480.0)
        return studio.frame(self.q[t])


def load_empty():
    return [Log("empty", "flat_firmer_" + k) for k in KEYS]


def load_grip():
    return [Log("bench", "cylinder_" + k + "_cut") for k in KEYS]


def preview():
    BOARD.mkdir(exist_ok=True, parents=True)
    a = load_empty()[-1]
    b = load_grip()[-1]
    im = Image.new("RGB", (4 * 384, 4 * 322))
    for k, eye in enumerate(
        [
            (0.66, 0.25, 0.83),
            (0.92, 0.21, 0.33),
            (0.23, 0.18, 0.91),
            (0.42, -0.23, 0.89),
        ]
    ):
        for n, L in enumerate([a, b]):
            studio = camera(384, 322, L.empty, eye)
            try:
                for i, t in enumerate([0, L.b - 1]):
                    im.paste(L.frame(studio, t), (k * 384, (2 * n + i) * 322))
            finally:
                studio.close()
    im.save(BOARD / "angles.png")


def smooth(signal, n=120):
    total = np.cumsum(signal, axis=0)
    prev = np.zeros_like(total)
    prev[n:] = total[:-n]
    div = np.minimum(np.arange(1, len(signal) + 1), n)
    return (total - prev) / div


def graph(
    im,
    rect,
    curves,
    start,
    end,
    upto,
    lo,
    hi,
    unit,
    tick,
    *,
    step=5,
    reference=None,
    yticks=2,
    rounding=1,
    zero=None,
):
    """Plot SI time-indexed traces without looking ahead to set the value."""
    left, top, right, bottom = rect
    d = ImageDraw.Draw(im)

    def px(u):
        return left + (u - start) * (right - left) / (end - start)

    def py(z):
        return bottom - (z - lo) * (bottom - top) / (hi - lo)

    for y in np.linspace(lo, hi, yticks + 1):
        v = py(y)
        d.line((left, v, right, v), LINE, 2)
        label(
            im, (left - 16, v), f"{y:.{rounding}f}", 19, MUTED, anchor="rm", mono=True
        )
    label(im, (left - 14, top - 32), unit, 19, MUTED, anchor="rm")
    for t in range(start, end + 1, tick):
        x = px(t)
        label(
            im,
            (x, bottom + 29),
            f"{(t - (start if zero is None else zero)) * 0.001:g}s",
            18,
            MUTED,
            anchor="mm",
            mono=True,
        )
    if reference is not None:
        xt = px(reference)
        for y in range(top, bottom, 14):
            d.line((xt, y, xt, y + 6), fill=MUTED, width=2)
    if upto < start:
        return
    item = max(start, min(upto, end))
    xt = px(item)
    d.line((xt, top, xt, bottom), fill="#596a78", width=1)
    for trace, color in curves:
        times = np.r_[np.arange(start, item, step, dtype=int), item]
        y = py(trace[times].clip(lo, hi))
        path = list(zip(px(times).tolist(), y.tolist(), strict=True))
        if len(path) > 1:
            d.line(path, fill=color, width=4, joint="curve")
        x, v = path[-1]
        d.ellipse((x - 6, v - 6, x + 6, v + 6), fill=color)


def thirds(im, studio, demos, t, *, empty=False):
    for left, L, name, color in zip(X, demos, HEADS, COLORS, strict=True):
        panel(im, (left, 160), 584, 595)
        label(im, (left + 28, 206), name, 32, color, "Bold")
        im.paste(L.frame(studio, t), (left + 6, 239))
        value = float(np.mean(L.normal[max(0, t - 149) : t + 1]))
        if not empty and t >= L.a and L.drift[t] > 35.0:
            line = "已脱手"
        else:
            line = f"{value:.1f} N"
        label(im, (left + 28, 703), "指尖压掌" if empty else "手与圆柱接触", 24, MUTED)
        label(im, (left + 555, 701), line, 39, color, "Medium", anchor="rm")


def empty_frame(studio, a, t):
    im = page(
        "空手断电，手指能否压紧手掌",
        "PASSIVE CLOSURE",
        f"从平伸开始     /     断电后  {t * 0.001:05.2f} s",
        1,
    )
    thirds(im, studio, a, t, empty=True)
    label(im, (60, 814), "指尖与手掌之间的法向力", 30, TEXT, "Bold")
    label(im, (60, 870), "单独统计末节与掌面的接触。", 25, MUTED)
    label(im, (60, 918), "关节限位反力不计入握力。", 25, MUTED)
    graph(
        im,
        (720, 808, 1838, 944),
        [(L.filtered, c) for L, c in zip(a, COLORS, strict=True)],
        0,
        a[0].b - 1,
        t,
        0.0,
        20.0,
        "N",
        2000,
        step=10,
        rounding=0,
    )
    footer(
        im,
        "22 个电机全关。食指不装簧片，拇指和其余三指有预紧。空手采用较硬接触参数。",
        "接触力显示 150 ms 均值",
    )
    return im


def hold_frame(studio, a, t, rate):
    b = a[0].b
    if t < CUT:
        note = f"合指并移走托盘     /     {t * 0.001:.2f} s"
    else:
        note = (
            f"电机扭矩为零     /     断电 {(t - CUT) * 0.001:05.2f} s     /     {rate}"
        )
    im = page("圆柱断电持握对照", "GRAVITY HOLD", note, 2)
    thirds(im, studio, a, t)
    label(im, (60, 810), "断电后的法向力总和", 31, TEXT, "Bold")
    label(im, (60, 863), "180 g  圆柱     /     直径 48 mm", 26, MUTED)
    label(im, (60, 910), "独立自由体，标准重力", 25, MUTED)
    graph(
        im,
        (720, 808, 1838, 945),
        [(L.filtered, c) for L, c in zip(a, COLORS, strict=True)],
        CUT,
        b,
        t,
        0.0,
        60.0,
        "N",
        5000,
        rounding=0,
        step=15,
    )
    footer(
        im,
        "颜色表示不同的弹性模型。预紧曲线是待验证的关节力矩要求，三组都显示原手外观。",
        "原生接触   /   150 ms 均值",
    )
    return im


def legend(im, x, y, color, text):
    ImageDraw.Draw(im).line([x, y, x + 30, y], fill=color, width=5)
    label(im, (x + 43, y), text, 24, TEXT, "Medium")


def opening_frame(studio, L, t):
    b = L.b
    z = t - b
    tag = "断电保持" if z < 0 else ("主动克服预紧力" if z < REOPEN else "维持张开")
    im = page(
        "恢复供电，电机克服预紧力张开手指",
        "POWER RESTORED",
        f"{tag}     /     {z * 0.001:+.2f} s",
        3,
    )
    panel(im, (60, 160), 876, 806)
    im.paste(L.frame(studio, t), (66, 190))
    label(im, (94, 854), "22 轴电机力矩平方和", 26, MUTED)
    cost = np.mean((L.tau[max(0, t - 49) : t + 1] ** 2).sum(1))
    label(im, (894, 852), f"{cost:.3f}  N²·m²", 35, TEXT, "Medium", anchor="rm")
    label(im, (94, 913), "断电持握接触力", 26, MUTED)
    label(
        im,
        (894, 913),
        f"{L.meta['final_normal_N']:.1f}  N   ·   末秒",
        28,
        TEAL,
        "Medium",
        anchor="rm",
    )
    panel(im, (965, 160), 895, 806)
    label(im, (1005, 209), "无名指近端指间关节", 31, TEXT, "Bold")
    legend(im, 1008, 266, AMBER, "预紧力矩")
    legend(im, 1276, 266, TEAL, "电机力矩")
    graph(
        im,
        (1090, 339, 1816, 548),
        [(L.tor[0], AMBER), (L.tor[1], TEAL)],
        b - 500,
        b + 2500,
        t,
        -0.35,
        0.35,
        "N·m",
        500,
        reference=b,
        zero=b,
        rounding=2,
        step=2,
    )
    label(im, (1006, 652), "正值使手指弯曲，负值使手指伸展", 25, MUTED)
    graph(
        im,
        (1090, 734, 1816, 884),
        [(L.angle, BLUE)],
        b - 500,
        b + 2500,
        t,
        0.0,
        80.0,
        "关节角 / °",
        500,
        reference=b,
        zero=b,
        rounding=0,
    )
    footer(
        im,
        "虚线为重新供电时刻。圆柱脱手后自由下落。重新张开仅使用关节编码器和本地模型。",
        "力矩曲线显示 10 ms 均值",
    )
    return im


def freeze_data(tag):
    with np.load(BASE / "nominal" / (tag + ".npz")) as src:
        q = src["q"]
        target = src["reference"]
    return q, target


def fine_frame(studio, curves, t):
    q, target = curves["work_local"]
    im = page(
        "保持张开时，检查是否持续摆动",
        "PRECISION TRACKING",
        f"常用行程     /     位置接口     /     {t * 0.001:.2f} s",
        4,
    )
    panel(im, (60, 160), 876, 806)
    im.paste(studio.frame(q[t]), (66, 188))
    label(im, (92, 846), "当前最大跟踪误差", 26, MUTED)
    err = abs(np.rad2deg(q[t] - target[t]))[ASSISTED].max()
    label(im, (900, 844), f"{err:.3f}°", 40, TEAL, "Medium", anchor="rm")
    label(im, (92, 912), "同时检查 16 个有弹性力矩的关节", 25, MUTED)
    panel(im, (965, 160), 895, 806)
    label(im, (1006, 207), "中指近端指间关节", 31, TEXT, "Bold")
    legend(im, 1008, 266, AMBER, "直接给角度")
    legend(im, 1254, 266, TEAL, "补偿后")
    legend(im, 1484, 266, BLUE, "目标")
    j = 11
    raw = curves["work_position"][0]
    measured = np.rad2deg(q[:, j])
    goal = np.rad2deg(target[:, j])
    graph(
        im,
        (1090, 338, 1816, 547),
        [(np.rad2deg(raw[:, j]), AMBER), (goal, BLUE), (measured, TEAL)],
        0,
        5000,
        t,
        0.0,
        90.0,
        "°",
        1000,
        rounding=0,
    )
    label(im, (1006, 646), "补偿后的角度误差放大图", 26, TEXT, "Medium")
    graph(
        im,
        (1090, 734, 1816, 884),
        [(measured - goal, TEAL)],
        0,
        5000,
        t,
        -0.15,
        0.15,
        "°",
        1000,
        rounding=2,
        step=2,
    )
    footer(
        im,
        "同一条目标曲线。控制器在本地计算惯性、摩擦及簧片力矩，再用带时间戳的编码器修正。",
        "物理 1 kHz   /   控制 500 Hz",
    )
    return im


def delay_data():
    pairs = []
    for v in ("v2", "blind"):
        with np.load(ROOT / v / "delay/080_100.npz") as data:
            pairs.append(
                (data["q"], np.rad2deg(data["q"][:, 21] - data["reference"][:, 21]))
            )
    return pairs


def delayed_frame(a, t):
    im = page(
        "延迟增大时，降低过期反馈的权重",
        "STALE ENCODERS",
        f"编码器延迟 80 ms    /    下发延迟 4 ms    /    {t * 0.001:.2f} s",
        5,
    )
    for i, (xy, name, col) in enumerate(
        zip(a, ["持续使用过期误差", "延迟保护开启"], [RED, TEAL], strict=True)
    ):
        err = xy[1]
        y = 170 + 413 * i
        panel(im, (60, y), 1800, 386)
        label(im, (100, y + 70), name, 33, col, "Bold")
        label(im, (100, y + 151), "小指末节角度误差", 26, MUTED)
        if t >= 4479:
            label(im, (100, y + 225), "末段峰峰值", 23, MUTED)
            pp = np.ptp(err[3880:4480])
            label(
                im,
                (100, y + 293),
                f"{pp:.3f}°" if pp >= 0.001 else "< 0.001°",
                43,
                col,
                "Medium",
            )
        else:
            label(im, (100, y + 242), f"{err[t]:+.3f}°", 43, col, "Medium")
        graph(
            im,
            (650, y + 74, 1818, y + 319),
            [(err, col)],
            1480,
            4480,
            t,
            -5.0,
            5.0,
            "°",
            500,
            reference=3880,
            zero=0,
            rounding=0,
            step=1,
        )
    footer(
        im,
        "两图同尺度。虚线后为最后 600 ms。反馈过期时仍保留本地伺服与前馈，误差可能增大。",
        "末节目标 13°",
    )
    return im


def clocked(segments, preview=False):
    for start, end, ratio in segments:
        n = max(1, round((end - start) * 0.001 * FPS / ratio))
        times = np.linspace(start, end, n, endpoint=False).round().astype(int)
        if preview:
            times = list(dict.fromkeys([start, (start + end) // 2, end - 1]))
        for t in times:
            yield int(t), ratio


def build(test=False):
    BOARD.mkdir(exist_ok=True, parents=True)
    film = Movie(BOARD / "preload.mp4", fps=FPS) if not test else None

    def push(im, tag="", repeat=1):
        if film:
            film.add(im, repeat)
        if tag:
            im.save(BOARD / (tag + ".png"))

    a = load_empty()
    for v in a:
        v.filtered = smooth(v.normal, 150)
    studio = camera(572, 425, True, (0.67, 0.18, 0.79), 0.238, (0.037, 0.03, 0.087))
    end = a[-1].b
    try:
        for t, r in clocked([(0, 800, 0.3), (800, end, 8.0)], test):
            im = empty_frame(studio, a, t)
            push(im, "flat" if t == 0 else "", 14 if t == 0 else 1)
        push(empty_frame(studio, a, end - 1), "fist", 39)
    finally:
        studio.close()
    print("empty done", flush=True)
    a = load_grip()
    for v in a:
        v.filtered = smooth(v.normal, 150)
    studio = camera(572, 425, False, (0.62, 0.24, 0.84), 0.226, (0.035, -0.004, 0.091))
    end = a[-1].b
    try:
        for t, r in clocked(
            [(0, CUT, 1.0), (CUT, CUT + 600, 0.45), (CUT + 600, end, 6.0)], test
        ):
            im = hold_frame(studio, a, t, f"{r:g}×")
            push(im, "loaded" if t == CUT else "")
        push(hold_frame(studio, a, end - 1, "末帧"), "hold", 44)
    finally:
        studio.close()
    print("cut done", flush=True)
    sample = a[-1]
    sample.tor = [smooth(row[:, 15], 10) for row in (sample.spring, sample.tau)]
    sample.angle = np.rad2deg(sample.q[:, 15])
    studio = camera(864, 595, False, (0.81, 0.16, 0.67), 0.238, (0.037, 0.004, 0.095))
    try:
        for t, r in clocked([(end - 500, end + 2500, 0.75)], test):
            push(opening_frame(studio, sample, t))
        push(opening_frame(studio, sample, end + 2500), "opened", 28)
    finally:
        studio.close()
    print("open done", flush=True)
    curves = {k: freeze_data(k) for k in ["work_local", "work_position"]}
    studio = camera(864, 595, True, (0.76, 0.26, 0.81), 0.205, (0.043, 0.005, 0.093))
    try:
        for t, r in clocked([(0, 2300, 1.0), (2300, 5000, 1.0)], test):
            push(fine_frame(studio, curves, t), "fine" if t == 2300 else "")
        push(fine_frame(studio, curves, 5000), "precision", 24)
    finally:
        studio.close()
    print("precision done", flush=True)
    a = delay_data()
    for t, r in clocked([(1480, 4480, 1.0)], test):
        push(delayed_frame(a, t))
    push(delayed_frame(a, 4480), "delay", 60)
    if film:
        film.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--angles", action="store_true")
    p.add_argument("--test", action="store_true")
    o = p.parse_args()
    if o.angles:
        preview()
    else:
        build(o.test)
