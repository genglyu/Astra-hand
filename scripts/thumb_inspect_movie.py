"""Render a verified continuous run. Only two frames are sampled by the controller."""

import subprocess
import sys
from pathlib import Path

import mujoco as mj
from PIL import Image, ImageDraw
from thumb_inspect_chain import simulate
from thumb_inspect_live import Monitor, camera
from thumb_movie import font


def render(out):
    trace = []
    control = Monitor(5400001, 1)
    row, views = simulate(("draft", control.seed, 1), trace, control)
    assert row["passed"] and control.decision == "lift" and row["pinch1710"]
    trace.append(views[-1])
    eye = camera()
    cam = mj.MjvCamera()
    cam.azimuth = 185
    cam.elevation = -8
    cam.distance = 0.68
    cam.lookat[:] = [0.13, -0.205, 1.47]
    writer = subprocess.Popen(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1328x720",
            "-r",
            "25",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "3",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out),
        ],
        stdin=subprocess.PIPE,
    )
    try:
        for j, q in enumerate(trace):
            t = 10 * j
            head = eye.frame(q, 1, [7980, control.seed, max(t - 1150, 0)])
            eye.renderer.update_scene(eye.d, camera=cam, scene_option=eye.opt)
            eye.renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
            canvas = Image.new("RGB", (1328, 720), "#101921")
            canvas.paste(Image.fromarray(eye.renderer.render()), (16, 97))
            canvas.paste(Image.fromarray(head), (672, 97))
            draw = ImageDraw.Draw(canvas)

            def label(x, y, text, size, tint="#ebf2f5", anchor="lm", draw=draw):
                draw.text((x, y), text, font=font(size), fill=tint, anchor=anchor)

            label(20, 37, "转笔后，什么时候需要抬手看？", 30)
            label(
                1308,
                36,
                f"T800 Pro   /   MuJoCo     ·     0.25×     ·     {t:04d} ms",
                21,
                "#b0c2cb",
                "rm",
            )
            label(20, 76, "旁观视角", 18, "#93aab6")
            label(676, 76, "头部左眼模拟画面    /    蓝色遮挡仅用于视觉", 18, "#93aab6")
            accent = "#6fe0bc"
            phase = next(
                text
                for end, text in [
                    (110, "拇指支撑"),
                    (180, "拨笔"),
                    (400, "惯性旋转"),
                    (1150, "接住并保持"),
                    (1250, "双指接触复核"),
                    (1750, "先转头看向右手"),
                    (1760, "第 1 帧    视线受阻"),
                    (2860, "抬手 11.5 厘米，头部跟随"),
                    (3000, "第 2 帧    看见笔，双指仍有接触"),
                ]
                if t < end
            )
            label(20, 628, phase, 27, accent)
            label(1308, 628, "控制器仅在 1750 和 2860 ms 采样", 20, "#b0c2cb", "rm")
            draw.rectangle((20, 678, 1308, 684), fill="#34454f")
            draw.rectangle((20, 678, 20 + 1288 * t / 2860, 684), fill=accent)
            for k in [1750, 2860]:
                x = 20 + 1288 * k / 2860
                draw.ellipse((x - 7, 674, x + 7, 688), fill="#ffc269")
            for _ in range(24 if t in (1750, 2860) else 1):
                writer.stdin.write(canvas.tobytes())
    finally:
        eye.renderer.close()
        writer.stdin.close()
        assert writer.wait() == 0


if __name__ == "__main__":
    render(Path(sys.argv[1]))
