"""Lossless frame input and verified atomic H.264 output shared by the experiment clips."""

import subprocess
from contextlib import contextmanager

from movie import LIGHT, font
from PIL import ImageDraw

MINT = "#67efce"
AMBER = "#ffb364"
BG = "#0a1420"
MUTED = "#99b1c4"
PANEL = "#111f2e"
RULE = "#2c4153"


def layout(image):
    draw = ImageDraw.Draw(image)

    def put(x, y, label, size=22, fill=LIGHT, face="regular", anchor="lm"):
        draw.text((x, y), label, font=font(size, face), fill=fill, anchor=anchor)

    return draw, put


@contextmanager
def encode(target, fps=50):
    temp = target.with_suffix(".part.mp4")
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1600x900",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "6",
        "-crf",
        "15",
        "-preset",
        "fast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(temp),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        try:

            def send(im, n=1):
                assert im.size == (1600, 900) and im.mode == "RGB"
                frame = im.tobytes()
                for _ in range(n):
                    proc.stdin.write(frame)

            yield send
        finally:
            proc.stdin.close()
    if proc.returncode:
        raise RuntimeError("Movie encoding failed")
    temp.replace(target)
    print(target, flush=True)
