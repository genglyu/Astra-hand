"""Selected diagnostic examples. Each track comes from a complete physical trial."""

import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from thumb_movie import GREY, ORANGE, TEAL, TOP, WHITE, Camera, font
from thumb_relook_actions import BANK
from thumb_relook_data import jobs
from thumb_relook_rust import MODES, execute

SEED = 6230058
HEADINGS = ("原策略", "重新夹稳，靠局部反馈拨笔", "重新夹稳，松开后补拍")
NOTES = ("启动时笔心偏差超过 2 mm", "复位合格，接笔未通过", "复位合格，转满一圈后接稳")
PHASES = [
    (0, "合指", "三组都预计等待 165 ms，先夹稳笔"),
    (170, "首帧", "三组都在 170 ms 拍摄，等待 168 ms"),
    (338, "松开", "原定复位用时 120 ms"),
    (356, "发现偏差", "右侧两组从首帧和局部反馈判断，按原计划复位的风险较高"),
    (366, "再夹一次", "食指和中指重新夹稳笔，原策略继续松开"),
    (438, "再次松开", "两次夹持的组比原策略晚 100 ms 拨笔"),
    (538, "补拍", "右侧在第二次松开后 100 ms 补拍，10 ms 后改选拨法"),
    (558, "拨笔", "原策略在 458 ms 拨笔，另两组在 558 ms 拨笔"),
    (628, "惯性段", "核对惯性段转角和拇指以外的接触"),
    (980, "接笔", "旋转角度与末段 500 ms 的稳定夹持分别验收"),
    (1598, "全程验收", "左侧复位失败，中间错过接笔，右侧通过全程判据"),
]


def canvas(cam, traces, t):
    im = Image.new("RGB", (1920, 900), "#101821")
    d = ImageDraw.Draw(im)

    def text(x, y, s, n, c=WHITE, a="lm"):
        d.text((x, y), s, font=font(n), fill=c, anchor=a)

    text(22, 42, "松开夹持以后，什么时候再看一眼？", 38)
    text(
        1898,
        42,
        f"织翎 0.2    /    Wave 01    ·    MuJoCo    ·    0.2×      {min(1598, t):04} ms",
        24,
        GREY,
        "rm",
    )
    for j, (r, tr, _) in enumerate(traces):
        x = 18 + 632 * j
        i = min(t, len(tr["q"]) - 1)
        color = (GREY, "#A8C8FF", TEAL)[j]
        text(x, 105, f"0{j + 1}     {HEADINGS[j]}", 26, color)
        im.paste(cam.frame(tr["q"][i], *TOP), (x, 134))
        if t >= len(tr["q"]) - 1:
            tag = NOTES[j]
            color = TEAL if r["ok"] else ORANGE
        elif t < 338:
            tag = "同一起点    ·    混合扰动"
        elif t < r["launch"]:
            tag = "准备拨笔"
        else:
            tag = f"起拨时笔心偏差   {r['dist_mm']:.2f} mm"
        text(x, 656, tag, 23, color)
        lost = i >= tr["escaped"]
        display = r["degrees"] if lost else tr["rotation"][i]
        text(
            x + 614,
            656,
            ("脱手   " if lost else "") + f"{display:.1f}°",
            23,
            ORANGE if lost else WHITE,
            "rm",
        )
        d.line((x, 697, x + 615, 697), fill="#304052", width=4)
        for ts in (170, 338, r["launch"]):
            tx = x + int(ts / 1598 * 615)
            d.line((tx, 688, tx, 706), fill=GREY, width=2)
        d.line((x, 697, x + int(i / 1598 * 615), 697), fill=color, width=4)
        if j == 2 and t >= 538:
            tx = x + int(538 / 1598 * 615)
            d.ellipse((tx - 7, 690, tx + 7, 704), fill=TEAL)
    _, title, note = next(p for p in reversed(PHASES) if t >= p[0])
    text(22, 763, title, 31, TEAL)
    text(285, 763, note, 29)
    d.line((22, 812, 1897, 812), fill="#354555", width=1)
    text(
        22,
        855,
        "特选对照    /    6230058    ·    1 ms 步长    ·    俯视画面供复核，角度累计至脱手或仿真结束",
        23,
        GREY,
    )
    text(1898, 855, "青色为拇指     /     橙色为笔", 22, GREY, "rm")
    return im


def tracks(folder, seed, modes):
    c = next(c for c in jobs("test") if c[0] == seed and c[3] == 1)
    traces = [execute((folder, c, mode), True) for mode in modes]
    for r, tr, _ in traces:
        gone = np.flatnonzero(
            np.linalg.norm(tr["q"][:, 22:25] - tr["pivot"], axis=1) > 0.12
        )
        tr["escaped"] = int(gone[0]) if len(gone) else len(tr["q"])
        assert (
            abs(tr["rotation"][min(tr["escaped"], len(tr["q"]) - 1)] - r["degrees"])
            < 1e-5
        )
    return traces


def save(path, size, frames):
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-s",
        size,
        "-pix_fmt",
        "rgb24",
        "-r",
        "50",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "4",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for frame in frames:
            proc.stdin.write(frame)
    if proc.returncode:
        raise RuntimeError(proc.returncode)


def release(folder, cam):
    traces = tracks(folder, SEED, MODES)
    assert [(r["ok"], r["launch"], r["stamp"]) for r, _, _ in traces] == [
        (0, 458, 0),
        (0, 558, 0),
        (1, 558, 100),
    ]
    for t in range(0, 1600, 4):
        yield canvas(cam, traces, t).tobytes()
    end = canvas(cam, traces, 1598).tobytes()
    for _ in range(60):
        yield end


def matched_frame(cam, traces, example, t):
    im = Image.new("RGB", (1360, 876), "#101821")
    d = ImageDraw.Draw(im)

    def text(x, y, s, n, c=WHITE, a="lm"):
        d.text((x, y), s, font=font(n), fill=c, anchor=a)

    seed = traces[0][0]["seed"]
    text(44, 44, "同样等到拨笔前 10 ms，用这一帧会怎样？", 34)
    text(1316, 44, f"例 {example} / 2    ·    起点 {seed}    ·    0.2×", 23, GREY, "rm")
    for j, (r, tr, _) in enumerate(traces):
        x = 44 + j * 652
        i = r["launch"] + t
        title = ("只用已有反馈", "使用补拍图像")[j]
        text(x, 107, title, 26, (GREY, TEAL)[j])
        if t >= -10:
            arg = BANK[r["action"]][2]
            text(x + 618, 107, f"食指侧摆修正   {arg:+.1f} mrad", 22, WHITE, "rm")
        im.paste(cam.frame(tr["q"][i], *TOP), (x, 139))
        lost = i >= tr["escaped"]
        display = r["degrees"] if lost else tr["rotation"][i]
        text(x, 663, f"笔轴转角   {display:.1f}°", 24, ORANGE if lost else WHITE)
        if t == 1040:
            note = "转完并接稳" if r["ok"] else "未通过"
            text(x + 618, 663, note, 25, TEAL if r["ok"] else ORANGE, "rm")
        elif lost:
            text(x + 618, 663, "已脱手", 24, ORANGE, "rm")
    d.line((44, 703, 1316, 703), fill="#304052", width=4)
    d.line((44, 703, 44 + (t + 120) * 1272 // 1160, 703), fill=TEAL, width=4)
    text(44, 750, f"{t:+d} ms", 24, TEAL)
    if t == 1040:
        note = (
            "补拍让手保留原拨法，挽回了这一次。",
            "补拍让手改用更大的负向修正，原本能接住的笔没接稳。",
        )[example - 1]
    elif t < -20:
        note = "重新夹稳后松开。两边以完全相同的姿势进入拨笔。"
    elif t < 0:
        note = "右边取一帧图。两边都只剩食指拨法可改。"
    elif t < 70:
        note = "开始拨笔。此前的手指位置和笔姿逐拍相同。"
    elif t < 290:
        note = "核对惯性转角和拇指支撑。"
    else:
        note = "接回后还要检查最后 500 ms 的稳定性。"
    text(240, 750, note, 27)
    d.line((44, 800, 1316, 800), fill="#304052", width=1)
    text(
        44,
        835,
        "织翎 0.2    ·    Wave 01    ·    MuJoCo    ·    物理步长 1 ms",
        21,
        GREY,
    )
    text(1316, 835, "时间以拨笔为零点，脱手后停止计角", 21, GREY, "rm")
    return im.tobytes()


def comparisons(folder, cam):
    for example, seed in enumerate((6230376, 6230076), 1):
        traces = tracks(folder, seed, ("matched", "full"))
        (a, ta, sa), (b, tb, sb) = traces
        assert (a["ok"], b["ok"]) == (example - 1, 2 - example)
        assert a["launch"] == b["launch"] and sa.stamp == sb.stamp == 100
        assert (
            not sa.asked and sb.used and a["action"] == 5 and b["action"] == example - 1
        )
        for key in ("q", "v", "ctrl"):
            stop = a["launch"] + (key == "q")
            np.testing.assert_array_equal(ta[key][:stop], tb[key][:stop])
        for t in range(-120, 1040, 4):
            yield matched_frame(cam, traces, example, t)
        end = matched_frame(cam, traces, example, 1040)
        for _ in range(80):
            yield end


def movie(folder):
    cam = Camera()
    try:
        save(folder / "release.mp4", "1920x900", release(folder, cam))
        save(folder / "evidence.mp4", "1360x876", comparisons(folder, cam))
    finally:
        cam.renderer.close()


if __name__ == "__main__":
    movie(Path(sys.argv[1]))
