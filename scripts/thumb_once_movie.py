"""One matched draft case. Re-simulate with live RGB callback before rendering."""

import argparse
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from thumb_movie import GREY, ORANGE, SIDE, TEAL, TOP, WHITE, Camera, font
from thumb_once import decide, features, load
from thumb_once_camera import exposure
from thumb_trials import trial

SEED = 834810


def trajectories(cam):
    actions, rules = load()
    images = []

    def callback(q):
        images.append(exposure(cam, q, SEED))
        return decide(images[-1], actions, rules["C"])

    spec = ("refined", "draft", SEED, 1, -1)
    fail, a = trial(spec, True)
    success, c = trial(spec, True, camera=callback)
    assert len(images) == 1 and not fail["passed"] and success["passed"]
    np.testing.assert_array_equal(a["q"][:361], c["q"][:361])
    np.testing.assert_array_equal(a["ctrl"][:360], c["ctrl"][:360])
    # This exposure selects the +4 ms branch of the policy.
    assert np.array_equal(decide(images[0], actions, rules["C"]), actions[3])
    return a, c, images[0], fail["loss_ms"]


def draw(cam, data, t):
    a, c, rgb, loss = data
    canvas = Image.new("RGB", (1280, 720), "#101821")
    d = ImageDraw.Draw(canvas)

    def label(x, y, text, size, color=WHITE, anchor="lm"):
        d.text((x, y), text, font=font(size), fill=color, anchor=anchor)

    label(18, 39, "一帧图像能改变什么？", 30)
    label(
        1260,
        39,
        f"Wave 01   /   气流扰动   /   种子 {SEED}      {t:04d} ms",
        21,
        GREY,
        "rm",
    )
    for x, path, tag, col in [
        (15, a, "A   原开环", ORANGE),
        (645, c, "C   单帧接笔", TEAL),
    ]:
        snap = t == 350 and path is c
        im = (
            Image.fromarray(rgb)
            if snap
            else cam.frame(path["q"][t], *(TOP if t <= 350 else SIDE))
        )
        canvas.paste(im, (x, 79))
        label(x + 15, 109, tag, 23, col)
        value = "已脱手" if path is a and t >= loss else f"{path['rotation'][t]:.1f}°"
        label(x + 604, 109, value, 24, WHITE, "rm")
        if snap:
            u, v = features(rgb)[:2]
            u, v = u + x, v + 79
            d.line((u - 12, v, u + 12, v), fill=WHITE, width=2)
            d.line((u, v - 12, u, v + 12), fill=WHITE, width=2)
            d.rectangle((x, 79, x + 619, 566), outline=TEAL, width=3)
    note = "两边使用相同的拨笔动作和风速变化。"
    sub = "俯视慢放   ·   只有右侧控制器会接收一帧图像"
    if t == 350:
        u, v = features(rgb)[:2]
        note = f"唯一一次曝光    /    橙色笔身的像素中心为 ({u:.2f}, {v:.2f})"
        sub = "右侧显示相机原始画面，十字标出识别结果。处理延迟设为 10 ms。"
    elif t > 350:
        note = "单帧策略选择把接笔动作推迟 4 ms，此后不再观察。"
        sub = "侧视慢放   ·   拍摄回放的画面不会送入控制器"
        if t >= loss:
            note = "原开环脱手。单帧策略已接回，继续检查夹持是否稳定。"
        if t == 1150:
            note = "单帧策略净转 365.0°，最后半秒持续夹持。"
            sub = "本例展示一次挽回。完整结果包含所有成功和失败场次。"
    label(21, 612, note, 24)
    label(21, 670, sub, 21, GREY)
    return canvas


def movie(out):
    out.parent.mkdir(exist_ok=True, parents=True)
    cam = Camera()
    try:
        data = trajectories(cam)
        cmd = [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-s",
            "1280x720",
            "-pix_fmt",
            "rgb24",
            "-r",
            "50",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out),
        ]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            for t in [
                *range(0, 350, 5),
                350,
                *range(352, 680, 2),
                *range(680, 1150, 5),
                1150,
            ]:
                frame = draw(cam, data, t).tobytes()
                for _ in range(105 if t in (350, 1150) else 1):
                    proc.stdin.write(frame)
        if proc.returncode:
            raise RuntimeError(proc.returncode)
    finally:
        cam.renderer.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    movie(p.parse_args().out)
