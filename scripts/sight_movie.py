"""All overlay coordinates and scores come from the held-out asynchronous experiment."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import argparse

import numpy as np
from lab_movie import AMBER, BG, LIGHT, MINT, MUTED, PANEL, RULE, encode, layout
from optics import RIG, Renderer
from PIL import Image
from sight import BLANKS, SETUPS, TICKS, exposures
from sight_data import CACHE
from sight_eval import DEST, angular

SCALE = 1.6
LEFT = np.array([32, 98])
SIZE = (768, 576)


def point(uv):
    return tuple(np.asarray(uv).round().astype(int))


def endpoints(state):
    world = state[:3] + np.array([-0.060, 0.060])[:, None] * state[3:6]
    return RIG[3].project(world) * SCALE + LEFT


def dot(draw, uv, r, c, outline=False):
    x, y = point(uv)
    box = [x - r, y - r, x + r, y + r]
    draw.ellipse(box, outline=c, width=3) if outline else draw.ellipse(box, fill=c)


def overlay(draw, now, past):
    a, b = endpoints(past)
    for k in range(0, 30, 2):
        start, end = point(a + (b - a) * k / 30), point(a + (b - a) * (k + 1) / 30)
        draw.line([start, end], fill=BG, width=6)
        draw.line([start, end], fill=AMBER, width=3)
    for q in (a, b):
        dot(draw, q, 6, AMBER, True)
    a, b = endpoints(now)
    for q in (a, b):
        dot(draw, q, 16, BG, True)
        dot(draw, q, 14, MINT, True)
    mid = (a + b) * 0.5
    for sign in (-1, 1):
        draw.line(
            [point(mid + sign * (a - b) * 0.05), point(mid + sign * (a - b) * 0.43)],
            fill=BG,
            width=5,
        )
        draw.line(
            [point(mid + sign * (a - b) * 0.05), point(mid + sign * (a - b) * 0.43)],
            fill=MINT,
            width=2,
        )
    dot(draw, mid, 8, BG)
    dot(draw, mid, 5, MINT)


class Clip:
    def __init__(self, rig, episode):
        with np.load(DEST / "test.npz") as data:
            self.truth = data["truth"][episode]
            self.held = data["blackout_held"][episode]
            self.pred = data["blackout"][episode]
            self.age = data["blackout_age"]
        with np.load(
            DEST / "sample.npz"
            if episode == 0
            else CACHE / "test" / f"{episode:04d}.npz"
        ) as d:
            self.q = d["qpos"]
        self.mm = [
            np.linalg.norm(z[:, :3] - self.truth[:, :3], axis=1) * 1000
            for z in (self.held, self.pred)
        ]
        self.ang = [
            angular(z[:, 3:6], self.truth[:, 3:6]) for z in (self.held, self.pred)
        ]
        self.rig = rig
        self.images = {}

    def photo(self, c, t):
        if (c, t) not in self.images:
            raw, _ = self.rig.image(self.q[t], c)
            self.images[c, t] = Image.fromarray(raw)
        return self.images[c, t]

    def render(self, i):
        t = TICKS[i]
        lag = self.age[i]
        blind = lag > 20
        im = Image.new("RGB", (1600, 900), BG)
        d, put = layout(im)
        d.rectangle((32, 31, 39, 68), fill=MINT)
        put(58, 47, "偏重笔   /   相机预测与遮挡", 36, LIGHT, "bold")
        put(789, 50, "MuJoCo   ·   0.2× 慢放", 20, MUTED, "regular", "rm")
        put(837, 49, "控制时刻", 21, MUTED)
        put(965, 49, f"{t:4d} ms", 27, LIGHT, "mono")
        put(
            1564,
            48,
            "无新帧，依靠预测" if blind else "正在用图像校正",
            25,
            AMBER if blind else MINT,
            "bold",
            "rm",
        )
        im.paste(self.photo(3, t).resize(SIZE, Image.Resampling.LANCZOS), point(LEFT))
        overlay(d, self.pred[i], self.held[i])
        put(56, 129, "侧面实况   ·   仅供核对", 21, MUTED)
        d.rounded_rectangle((39, 625, 448, 671), radius=8, fill=BG)
        for k, (color, name) in enumerate(
            ((AMBER, "沿用最近一帧"), (MINT, "预测到当前"))
        ):
            x = 53 + k * 222
            d.line([(x, 648), (x + 28, 648)], fill=color, width=3)
            put(x + 39, 647, name, 21, color, "bold")
        times = exposures(SETUPS["blackout"], t)
        for j, label in enumerate(("近腕 A", "近腕 B", "头部 RGB-D")):
            x = 834 + 249 * j
            stamp = times[j][0]
            size = (232, 174)
            im.paste(
                self.photo(j, stamp).resize(size, Image.Resampling.LANCZOS), (x, 98)
            )
            put(x + 3, 296, label, 19, LIGHT, "bold")
            put(
                x + 229,
                296,
                f"−{t - stamp} ms",
                19,
                AMBER if blind else MUTED,
                "regular",
                "rm",
            )
        d.line((834, 325, 1564, 325), fill=RULE, width=2)
        put(836, 358, "笔心误差", 23, MUTED)
        put(836, 417, "笔轴误差", 23, MUTED)
        for j, tone in enumerate((AMBER, MINT)):
            x = 1254 + 306 * j
            put(x, 358, f"{self.mm[j][i]:5.2f} mm", 32, tone, "mono", "rm")
            put(x, 417, f"{self.ang[j][i]:5.1f} ° ", 32, tone, "mono", "rm")
        d.line((834, 454, 1564, 454), fill=RULE, width=2)
        put(836, 485, "图像推断的接触分数", 21, MUTED)
        put(1563, 485, "仿真核对", 19, MUTED, "regular", "rm")
        for j, name in enumerate(("食指", "中指")):
            y = 533 + j * 50
            put(836, y, name, 22, LIGHT, "bold")
            score = self.pred[i, 6 + j]
            truth = self.truth[i, 6 + j]
            d.rounded_rectangle((931, y - 6, 1306, y + 6), radius=6, fill=RULE)
            if score > 0.005:
                d.rounded_rectangle(
                    (931, y - 6, 931 + 375 * score, y + 6), radius=6, fill=MINT
                )
            put(1414, y, f"{score:.2f}", 24, MINT, "mono", "rm")
            put(
                1563,
                y,
                "接触" if truth else "脱离",
                22,
                LIGHT if truth else AMBER,
                "bold",
                "rm",
            )
        d.line((834, 615, 1564, 615), fill=RULE)
        put(836, 649, "绕笔轴自转", 22, MUTED)
        put(1189, 649, f"{self.pred[i, 8]:+.1f} rad/s", 24, MINT, "mono", "rm")
        put(
            1563,
            649,
            f"仿真  {self.truth[i, 8]:+.1f} rad/s",
            21,
            LIGHT,
            "regular",
            "rm",
        )
        d.rectangle((32, 696, 1568, 876), fill=PANEL)
        put(54, 728, "笔心误差", 22, LIGHT, "bold")
        put(54, 763, "单位  mm", 18, MUTED)
        put(54, 822, "阴影表示", 17, MUTED)
        put(54, 846, "图像中断", 17, MUTED)
        x = np.linspace(226, 1532, len(TICKS))
        upper = max(10, int(np.ceil(max(self.mm[0]))))
        yp = lambda a: 842 - 110 * a / upper
        for left, right in BLANKS:
            # The first missing exposure would have arrived 20 ms after capture.
            a, b = np.interp([left + 20, right + 20], TICKS, x)
            d.rectangle((a, 708, b, 843), fill="#3c332c")
        for tick in (0, upper // 2, upper):
            y = yp(tick)
            put(208, y, str(tick), 16, MUTED, "mono", "rm")
            d.line((226, y, 1532, y), fill=RULE)
        for v in np.arange(300, 1600, 200):
            pos = np.interp(v, TICKS, x)
            put(pos, 859, f"{v} ms", 15, MUTED, "mono", "mm")
        for series, tone in zip(self.mm, (AMBER, MINT)):
            pts = [point(pair) for pair in zip(x[: i + 1], yp(series[: i + 1]))]
            if len(pts) > 1:
                d.line(pts, fill=tone, width=3, joint="curve")
            dot(d, pts[-1], 5, tone)
        d.line((x[i], 709, x[i], 843), fill=LIGHT, width=1)
        return im


def compose(episode):
    rig = Renderer()
    try:
        clip = Clip(rig, episode)
        with encode(DEST / "prediction.mp4", fps=20) as send:
            for i, t in enumerate(TICKS):
                im = clip.render(i)
                if t == 1100:
                    im.save(DEST / "prediction.png")
                send(im, 16 if i in (0, len(TICKS) - 1) else 1)
    finally:
        rig.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episode", type=int, default=0)
    args = parser.parse_args()
    compose(args.episode)
