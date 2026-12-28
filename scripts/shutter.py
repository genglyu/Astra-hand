"""Compare RGB exposures at the fastest visible blue marker, with the camera position fixed."""

import json

import numpy as np
from cameras import project
from hand import axis
from marker_camera import VIEW
from movie import DIM, LIGHT, font
from PIL import Image, ImageDraw
from rgb_camera import Studio, detect
from weighted import OUTPUT


def main():
    rig = Studio()
    try:
        with np.load(OUTPUT / "weighted.npz") as sample:
            q = sample["qpos"]
        uv = project(q[:, 22:25] - 0.063 * axis(q[:, 25:]))[:, VIEW]
        speeds = np.linalg.norm(np.diff(uv, axis=0), axis=1)
        t = int(speeds.argmax())
        x, y = np.rint(uv[t]).astype(int)
        canvas = Image.new("RGB", (1560, 900), "#0c1726")
        draw = ImageDraw.Draw(canvas)

        def tag(x, y, label, size=23, ink=LIGHT, style="regular", anchor="lm"):
            draw.text((x, y), label, font=font(size, style), fill=ink, anchor=anchor)

        tag(60, 71, "同一时刻，曝光时间如何影响笔端成像", 41, style="bold")
        tag(1500, 72, "SHARPA   /   WAVE 01    +    MuJoCo", 20, DIM, "mono", "rm")
        tag(
            60,
            132,
            f"蓝色标记环运动最快的时段    ·    t = {t} ms    ·    像面速度约 {speeds[t] * 1000:,.0f} 像素/秒",
            23,
            DIM,
        )
        metrics = {
            "substeps": 64,
            "t_ms": t,
            "speed_px_s": float(speeds[t] * 1000),
            "observations": [],
        }
        for j, ms in enumerate([0.2, 8.0]):
            rgb = rig.exposure(q, t, ms, substeps=64)
            im = Image.fromarray(rgb)
            location = detect(rgb)[0, :2]

            # Pixel distance travelled during each shutter window, using recorded linear substeps.
            def at(i):
                return np.array([np.interp(i, np.arange(len(uv)), xy) for xy in uv.T])

            dist = np.linalg.norm(at(t + ms / 2) - at(t - ms / 2))
            metrics["observations"].append(
                {
                    "ms": ms,
                    "path_chord_px": float(dist),
                    "centroid_px": location.tolist(),
                }
            )
            if j == 0:
                crop = im.crop((75, 55, 965, 870)).resize(
                    (704, 645), Image.Resampling.LANCZOS
                )
                canvas.paste(crop, (60, 183))
                cx = 60 + (x - 75) * 704 / 890
                cy = 183 + (y - 55) * 645 / 815
                draw.rectangle(
                    (cx - 72, cy - 48, cx + 72, cy + 48), outline="#6ce5e1", width=3
                )
                tag(76, 211, "模拟相机画面", 20, DIM)
            cy = 183 + 333 * j
            detail = im.crop((x - 90, y - 60, x + 90, y + 60)).resize(
                (465, 310), Image.Resampling.LANCZOS
            )
            canvas.paste(detail, (793, cy))
            col = ("#72dfcc", "#ffc172")[j]
            tag(1290, cy + 68, f"{ms:g} ms", 33, col, "mono")
            tag(1290, cy + 147, "曝光期间位移", 21, DIM)
            tag(1290, cy + 193, f"{dist:.1f} px", 30, LIGHT, "mono")
        tag(
            60,
            863,
            "1280 × 960 全局快门仿真，亮度归一化。放大图截取原始画面的同一片区域。",
            19,
            DIM,
        )
        canvas.save(OUTPUT / "shutter.png")
        (OUTPUT / "shutter.json").write_text(json.dumps(metrics, indent=2) + "\n")
        print(metrics)
    finally:
        rig.close()


if __name__ == "__main__":
    main()
