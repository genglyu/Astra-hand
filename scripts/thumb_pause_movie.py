"""Two diagnostic views rendered from one continuous online test trajectory."""

import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw
from thumb_movie import GREY, ORANGE, SIDE, TEAL, TOP, WHITE, Camera, font
from thumb_pause_online import jobs, replay


def movie(folder):
    job = next(j for j in jobs(folder) if j[0][0] == 6120065 and j[0][3] == 1)
    row, tr, agent = replay(job, True)
    assert row["status"] == "launched" and int(row["ok"]) and row["shift"] == 0.7
    cam = Camera()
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
        "-threads",
        "4",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(folder / "pause.mp4"),
    ]
    stages = [
        (0, "合指", "第 20 ms 选择夹持   ·   预计等待 512 ms"),
        (170, "夹持等待", "第 170 ms 拍摄一帧   ·   等待视觉建议"),
        (650, "回到拨笔姿势", "第 650 ms 收到建议   ·   食指侧摆目标 +0.7 mrad"),
        (770, "拨笔", "食指和中指松开   ·   拇指独立支撑后启动"),
        (840, "惯性旋转", "原判据要求惯性段转过 210° 以上"),
        (1060, "接回", "检查两端绕行和最后 500 ms 的夹持稳定性"),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        try:
            for t in range(0, len(tr["q"]), 4):
                im = Image.new("RGB", (1280, 720), "#101821")
                draw = ImageDraw.Draw(im)

                def label(x, y, text, size, c=WHITE, anchor="lm", draw=draw):
                    draw.text((x, y), text, font=font(size), fill=c, anchor=anchor)

                _, phase, note = next(p for p in reversed(stages) if t >= p[0])
                label(20, 36, "先夹稳，再转笔    /    " + phase, 29)
                label(
                    1258,
                    36,
                    f"Wave 01    ·    MuJoCo    ·    0.2×      {t:04d} ms",
                    22,
                    GREY,
                    "rm",
                )
                for x, angle in [(16, TOP), (644, SIDE)]:
                    im.paste(cam.frame(tr["q"][t], *angle), (x, 73))
                label(20, 598, note, 23, TEAL)
                label(
                    1260,
                    598,
                    f"笔轴累计转角   {tr['rotation'][t]:.1f}°",
                    23,
                    ORANGE,
                    "rm",
                )
                draw.rounded_rectangle((20, 636, 1260, 643), 3, fill="#394651")
                draw.rectangle((20, 636, 20 + int(1240 * t / 1810), 643), fill=TEAL)
                label(
                    20,
                    681,
                    "仿真回放    /    选取成功样例 6120065    ·    两路画面仅供复核",
                    20,
                    GREY,
                )
                if 170 <= t < 650:
                    label(
                        1260,
                        681,
                        f"模拟触觉    食指 {agent.pad[t, 1]:.2f} N     中指 {agent.pad[t, 2]:.2f} N",
                        21,
                        WHITE,
                        "rm",
                    )
                proc.stdin.write(im.tobytes())
        finally:
            cam.renderer.close()
    if proc.returncode:
        raise RuntimeError(proc.returncode)


if __name__ == "__main__":
    movie(Path(sys.argv[1]))
