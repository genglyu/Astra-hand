"""T800 bimanual study. Full-speed continuous exchange and synchronized replays."""

import argparse
import json
from functools import lru_cache

import numpy as np
from lab_movie import LIGHT, MUTED, RULE, encode, layout
from magic_model import OUT
from magic_movie import frame
from PIL import Image
from roundtrip import SCHEDULE

GOLD = "#ffc778"
TEAL = "#6debd4"
BLUE = "#bbd2f2"
SLATE = "#122439"
DARK = "#081420"
WHO = ("右手", "左手")
TINT = (GOLD, TEAL)
SIZE = (1600, 900)


@lru_cache(maxsize=4)
def data(key):
    info = json.loads((OUT / (key + ".json")).read_text())
    assert info["passed"] and info["actuator_checks"]
    with np.load(OUT / (key + ".npz")) as z:
        assert abs(float(z["dt"]) - 0.000125) < 1.0e-10
        images = {k: Image.fromarray(z[k]) for k in z.files if "_rgb_" in k}
        w = z["loads"][:, :, 1:3].min(2)
        q = z["qpos"][:, 75].copy()
    return info, images, w, q


def crop(canvas, source, rect, center=(0.5, 0.5)):
    x, y, width, height = rect
    w, h = source.size
    scale = min(w / width, h / height)
    a, b = width * scale, height * scale
    l, t = (
        np.clip(w * center[0] - a / 2, 0, w - a),
        np.clip(h * center[1] - b / 2, 0, h - b),
    )
    canvas.paste(
        source.resize((width, height), Image.Resampling.LANCZOS, (l, t, l + a, t + b)),
        (x, y),
    )


def header(title, number, sub, t, *, replay=False, pause=False):
    image = Image.new("RGB", SIZE, DARK)
    dr, put = layout(image)
    put(42, 40, "T800 PRO    /    SHARPA WAVE 01   ×   2", 18, TEAL, "mono")
    put(40, 88, title, 38, LIGHT, "bold")
    put(1558, 41, f"0{number}    /    05        MUJOCO", 18, MUTED, "mono", "rm")
    put(1558, 90, f"{t * 0.001:05.3f} s", 27, LIGHT, "mono", "rm")
    speed = "定格" if pause else "四倍慢放" if replay else "原速"
    put(1394, 88, speed, 21, GOLD if replay else TEAL, "regular", "rm")
    put(1246, 88, sub, 22, MUTED, "regular", "rm")
    return image, dr, put


def measured(t):
    info, _, w, _ = data("roundtrip")
    windows = info["shared_windows_ms"]
    if any(a <= t < b for a, b in windows):
        return "双手共夹", LIGHT
    a, b = w[t * 8]
    if a > b:
        return "右手持币", GOLD
    if b > a:
        return "左手持币", TEAL
    return "建立夹持", LIGHT


def full(key, t):
    loop = key == "roundtrip"
    left = key == "dualleft"
    name = (
        "硬币往返" if loop else ("左手留币，右手假取" if left else "右手留币，左手假取")
    )
    tag = "同一枚硬币，连续两次交接" if loop else "独立试验   /   指尖放币，掌心承接"
    out, dr, put = header(name, 1 if loop else 4 if left else 5, tag, t)
    body = frame(key, "body", t)
    close = frame(key, "close", t)
    if loop:
        crop(out, body, (42, 137, 590, 603), (0.492, 0.5))
        crop(out, close, (640, 137, 918, 603))
    else:
        crop(out, body, (42, 151, 522, 560), (0.5, 0.5))
        crop(out, close, (572, 151, 986, 560))
    info = data(key)[0]
    if loop:
        label, tone = measured(t)
        windows = info["head_audit"]
        if t < 1150:
            line = "左手靠近币缘"
        elif t < 1890:
            line = "双腕核对币心，左手合拢"
        elif t < 3460:
            line = "右手松开并撤回"
        elif t < 5120:
            line = "左手单独带走硬币"
        elif t < 6180:
            line = "双手回到交接位置"
        elif t < 6890:
            line = "右腕根据图像微调位置"
        elif t < 7800:
            line = "左手放开，右手接回"
        else:
            line = "币心回到起点附近"
    else:
        windows = [info["head_audit"]]
        label, tone = ("左手", TEAL) if left else ("右手", GOLD)
        if t < info["last_contact_ms"]:
            line = "拇指与食指捏住币缘"
        elif t < info["palm_contact_ms"]:
            line = "硬币自由下落"
        elif t < 2940:
            line = "硬币落入原手掌心"
        elif t < 3420:
            line = "腕部相机复核掌中位置"
        else:
            line = "两掌打开，另一手为空"
    blind = any(v["first_ms"] <= t <= v["last_ms"] for v in windows)
    put(42, 794, "头部双目" if blind else "整机视角", 24, LIGHT, "bold")
    put(
        170,
        795,
        "硬币完全出框" if blind else "与手部特写同步",
        24,
        BLUE if blind else MUTED,
    )
    put(640, 794, label, 26, tone, "bold")
    put(836, 795, line, 24, LIGHT)
    duration = round(info["time_s"] * 1000.0)
    put(1558, 794, f"{duration / 1000:.2f} s", 21, MUTED, "mono", "rm")
    bar = lambda v: 42 + round(1516 * v / duration)
    dr.rectangle((42, 852, 1558, 857), RULE)
    for x in windows:
        dr.rectangle((bar(x["first_ms"]), 852, bar(x["last_ms"]), 857), BLUE)
    if loop:
        for a, b in info["shared_windows_ms"]:
            dr.rectangle((bar(a), 849, bar(b), 860), TEAL)
    dr.line((bar(t), 841, bar(t), 868), LIGHT, width=4)
    return out


@lru_cache(maxsize=20)
def wrist(side, ms):
    return data("roundtrip")[1][side + "_rgb_" + str(ms)].resize(
        (407, 254), Image.Resampling.LANCZOS
    )


def stripe(dr, put, t, start, end, index):
    info, _, w, _ = data("roundtrip")
    a, b = info["shared_windows_ms"][index]
    steps = np.arange(start, end, 5)
    trace = w[8 * start : 8 * end].reshape(-1, 40, 2).mean(axis=1)
    high = max(1.0, np.ceil(10 * trace.max()) / 10)
    X = lambda v: round(57 + (v - start) / (end - start) * 1014)
    Y = lambda v: round(846 - v / high * 109)
    dr.rectangle((X(a), 722, X(b), 847), SLATE)
    dr.line((X(start), 846, X(end), 846), RULE, width=2)
    for k in [0, 1]:
        line = [(X(x), Y(y)) for x, y in zip(steps, trace[:, k], strict=True)]
        dr.line(line, TINT[k], width=4, joint="curve")
        i = (t - start) // 5
        x, y = line[i]
        put(57 + k * 200, 689, WHO[k], 22, TINT[k], "bold")
        put(124 + k * 200, 691, f"{trace[i, k]:.2f} N", 21, LIGHT, "mono")
        dr.ellipse((x - 6, y - 6, x + 6, y + 6), fill=TINT[k])
    dr.line((X(t), 721, X(t), 852), LIGHT, width=2)
    put(
        1070,
        690,
        "两指法向力取较小值   /   5 ms 均值   /   离线",
        19,
        MUTED,
        "regular",
        "rm",
    )
    put(57, 872, f"{start} ms", 17, MUTED, "mono")
    put(1071, 872, f"{end} ms", 17, MUTED, "mono", "rm")
    put((X(a) + X(b)) // 2, 872, f"四指共夹  {b - a:g} ms", 20, TEAL, "regular", "mm")


def slow(t, *, pause=False):
    second = t > 5000
    info, _images, _, _ = data("roundtrip")
    title = "左手递回，右手接稳" if second else "右手递出，左手接稳"
    sub = "回程   /   右腕位置微调" if second else "去程   /   指腹接触币缘"
    out, dr, put = header(title, 3 if second else 2, sub, t, replay=True, pause=pause)
    view = "side" if second else "angle"
    crop(out, frame("roundtrip", view, t), (42, 137, 1046, 518))
    stripe(dr, put, t, 6400 if second else 1400, 7300 if second else 2300, int(second))
    shots = [x for _, window, _ in SCHEDULE for x in window if x <= t]
    latest = max(shots)
    for k, side in enumerate(("right", "left")):
        y = 137 + 321 * k
        put(1144, y + 12, WHO[k][0] + "腕 RGB", 22, TINT[k], "bold")
        put(1550, y + 14, f"{latest} ms", 20, MUTED, "mono", "rm")
        out.paste(wrist(side, latest), (1144, y + 42))
    if second and t < 6800:
        shift = next(
            x["optical_offset_mm"]
            for x in info["observations"]
            if "optical_offset_mm" in x
        )
        line = f"右腕微调   {np.linalg.norm(shift):.2f} mm"
    elif t < (6840 if second else 1840):
        line = "两腕图像按采样时刻更新"
    else:
        event = next(
            x for x in info["observations"] if x["ms"] == (6840 if second else 1840)
        )
        line = f"放手前指距   {event['span_mm']:.2f} mm"
    put(1144, 819, line, 24, LIGHT, "bold")
    put(1144, 861, "原始相机图像   /   保留最近样本", 18, MUTED)
    return out


def falling(t):
    key = "dualleft"
    info, _, _, _ = data(key)
    out, _dr, put = header(
        "左手掌心接住硬币", 4, "独立试验   /   放币回放", t, replay=True
    )
    out.paste(
        frame(key, "tip", t).resize((1276, 718), Image.Resampling.LANCZOS), (42, 137)
    )
    put(1360, 215, "离手时长", 23, MUTED)
    put(1360, 263, f"{info['free_ms']:.1f} ms", 29, LIGHT, "mono")
    put(1360, 389, "自由落差", 23, MUTED)
    put(1360, 437, f"{info['drop_mm']:.2f} mm", 29, LIGHT, "mono")
    put(1360, 564, "右手触币", 23, MUTED)
    put(1360, 612, f"{info['opposite_hand_peak_n']:.2f} N", 29, GOLD, "mono")
    if t < info["last_contact_ms"]:
        label = "左指松开"
    elif t < info["palm_contact_ms"]:
        label = "自由下落"
    else:
        label = "掌心承接"
    put(1360, 773, label, 28, TEAL, "bold")
    return out


def movie():
    with encode(OUT / "dual_hands.mp4") as send:
        for t in range(0, 9000, 20):
            im = full("roundtrip", t)
            if t == 4280:
                im.save(OUT / "dual_hands.png")
            send(im)
        for offset in (0, 5000):
            for t in range(1400 + offset, 2300 + offset, 5):
                send(slow(t))
                if t == 1840 + offset:
                    freeze = slow(t, pause=True)
                    freeze.save(
                        OUT / ("return_wrist.png" if offset else "pass_wrist.png")
                    )
                    send(freeze, 60)
        for key in ("dualleft", "dualright"):
            for t in range(0, 4500, 20):
                im = full(key, t)
                send(im)
                if t == 4320:
                    im.save(OUT / (key + "_open.png"))
            send(im, 30)
            if key == "dualleft":
                for t in range(1060, 1685, 5):
                    send(falling(t))


def render():
    from magic_movie import raw
    from magic_render import draw

    draw("roundtrip", ["close", "body"], spp=34)
    raw("roundtrip")
    draw("roundtrip", ["angle"], list(range(1400, 2300, 5)), spp=36)
    draw("roundtrip", ["side"], list(range(6400, 7300, 5)), spp=36)
    for key in ("dualleft", "dualright"):
        draw(key, ["close", "body"], spp=32)
        raw(key)
    draw("dualleft", ["tip"], list(range(1060, 1685, 5)), spp=32)
    for key in ("passleft", "passright"):
        draw(key, ["close"], spp=32)
        raw(key)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--render",
        action="store_true",
        help="Generate missing frames and continuous close-up films first",
    )
    if p.parse_args().render:
        render()
    movie()
