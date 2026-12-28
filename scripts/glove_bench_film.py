"""Two synchronized views of measured, unmodified states of the inert test loads."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from glove_hold191 import LIFT, OUT, motion, signature
from glove_ledger import REPORT
from glove_rig import ramp
from glove_shapes import OUTLINES
from glove_still191 import visual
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
from PIL import ImageDraw

RATE = 25
END = 32700
W, H = 872, 488
EYE = (-1, 0.115, 0.155)
UP = (0, 1, 0)
TITLE = {
    "short92": "92 式短形",
    "short193": "193 式短形",
    "rear05": "05 系列短形",
    "compact171": "171 式紧凑形",
    "long191": "191 式长形",
}
METHOD = {
    "stock": "原手 · 通电",
    "matched": "卷簧 · 通电",
    "transfer": "卷簧 · 减小前馈",
    "stock_cut": "原手 · 2.7 s 断电",
    "spring_cut": "标称卷簧 · 2.7 s 断电",
    "high_cut": "2.5 倍预紧项 · 2.7 s 断电",
}
SCENES = (
    ("short92", 700, "stock_cut", "spring_cut"),
    ("short193", 700, "spring_cut", "high_cut"),
    ("rear05", 2200, "matched", "high_cut"),
    ("compact171", 2800, "matched", "high_cut"),
    ("long191", 3100, "matched", "high_cut"),
)
# Render the recorded hand around release in slow motion. No state interpolation.
CLOCK = np.r_[
    np.arange(0, 1880, 40), np.arange(1880, 3580, 20), np.arange(3580, END, 400), END
]


def read(folder, shape, g, method):
    p = folder / "trials" / f"{shape}_{g:04}_00_{method}.npz"
    row = json.loads(p.with_suffix(".json").read_text())
    if signature(p) != row["archive_sha256"]:
        raise ValueError("Missing or changed trial")
    return row, p


class View:
    def __init__(self, folder, shape, g, method, w=W, h=H):
        self.row, file = read(folder, shape, g, method)
        self.at = self.row["release_ms"] or LIFT
        with np.load(file) as z:
            self.q = z["q"][: END + 1]
            self.effort = np.square(z["tau"][:END]).sum(1)
            self.hand = z["contacts"][:END, :6].sum(1)
            self.external = z["contacts"][:END, 6]
        self.mm, self.deg = motion(self.q, self.at)
        self.maxima = np.column_stack(
            [np.maximum.accumulate(a) for a in (self.mm, self.deg)]
        )
        self.m = visual(self.row)
        self.studio = Studio(w, h, self.m, backdrop=1.45)
        self.studio.has_item = False
        self.m.geom("floor").rgba[:] = [0.22, 0.31, 0.39, 1]
        self.m.geom("floor").size[:2] = 0.0
        self.shape = shape
        self.size = OUTLINES[shape].length
        self.aspect = w / h

    def close(self):
        self.studio.close()

    def render(self, t):
        # Start with the complete profile. Follow a falling load by opening
        # up the view. The hand remains in shot and the zoom is disclosed.
        mid = {
            "short92": 0.039,
            "short193": 0.032,
            "rear05": 0.008,
            "compact171": 0.084,
            "long191": 0.125,
        }[self.shape]
        span = max(
            0.244 if self.size < 200 else 0.32, self.size * 0.00118 / self.aspect
        )
        base = np.array([0.047, 0.013 if self.size < 200 else 0.025, 0.078 + mid])
        offset = self.q[t, 22:25] - self.q[0, 22:25]
        slip = np.linalg.norm(offset)
        turn = self.deg[max(0, t - self.at)]
        extent = min(1.0, max(0.0, turn - 7) / 65) * self.size * 0.001
        aim = base + 0.47 * offset
        aim[1] -= (0.080 if mid > 0.06 else 0.023) * min(1.0, extent / 0.3)
        covered = max(span, extent * 1.11 + 0.16)
        self.studio.view(
            eye=EYE,
            up=UP,
            aim=aim,
            span=min(1.72, covered + 1.15 * slip),
            distance=2.55,
        )
        self.studio.d.mocap_pos[0, 1] = -0.072 - 0.82 * ramp(t - LIFT, 480.0)
        return self.studio.frame(self.q[t])

    def info(self, t):
        k = max(0, t - self.at)
        stop = min(t + 1, END)
        lo = max(0, stop - 100)
        cost = self.effort[lo:stop].mean()
        if t < self.at:
            return "托架撤离前", MUTED, None, None, cost
        a, b = self.maxima[k]
        if np.any(self.external[self.at : stop] > 0.01):
            status, tint = "再次接触外部支撑", RED
        elif a >= 35:
            status, tint = "位移达到 35 mm", RED
        elif np.any(self.hand[self.at : stop] <= 1):
            status, tint = "接触曾不足 1 N", RED
        elif a > 10 or b > 10:
            status, tint = "姿态越界", AMBER
        elif t == END:
            status, tint = (
                ("离托后稳定", TEAL) if self.row["success"] else ("运动检查未过", AMBER)
            )
        else:
            status, tint = "姿态在限值内", TEAL
        return status, tint, a, b, cost


def counts(path):
    with path.open() as f:
        return {
            (r["shape"], int(r["grams"]), r["method"]): int(r["stable"])
            for r in csv.DictReader(f)
            if r["batch"] == "reference"
        }


def frame(views, count, index, t):
    shape, g, *arms = SCENES[index - 1]
    elapsed = f"{t / 1000:05.2f} s"
    speed = "1×" if t < 1880 else ("0.5×" if t < 3580 else "10×")
    if t == END:
        speed = "终点"
    im = page(
        f"{TITLE[shape]}   /   {g / 1000:.2f} kg   ·   {OUTLINES[shape].length} mm",
        "GRAVITY TEST",
        f"样件 00     /     {elapsed}     /     {speed}",
        index,
    )
    for x, view, arm in zip((60, 980), views, arms, strict=True):
        status, tint, mm, deg, cost = view.info(t)
        panel(im, (x, 160), 880, 759)
        label(im, (x + 22, 202), METHOD[arm], 32, TEXT, "Bold")
        label(im, (x + 856, 202), status, 26, tint, "Medium", "rm")
        im.paste(view.render(t), (x + 4, 240))
        label(im, (x + 23, 767), "离托后最大位移与转角", 24, MUTED)
        value = "—" if mm is None else f"{mm:.1f} mm   /   {deg:.1f}°"
        label(im, (x + 855, 767), value, 28, tint, "Medium", "rm")
        label(im, (x + 23, 820), "电机力矩平方和   ·   近 100 ms", 24, MUTED)
        label(im, (x + 855, 820), f"{cost:.4f}  N²·m²", 26, TEXT, "Medium", "rm")
        label(im, (x + 23, 875), "全部 18 只手   /   离托后稳定", 24, MUTED)
        passed = count.get((shape, g, arm))
        label(
            im,
            (x + 855, 875),
            f"{passed} / 18" if passed is not None else "—",
            29,
            BLUE,
            "Bold",
            "rm",
        )
    d = ImageDraw.Draw(im)
    d.line([60, 943, 1860, 943], fill=LINE, width=5)
    d.line([60, 943, 60 + 1800 * t / END, 943], fill=TEAL, width=5)
    label(
        im,
        (60, 975),
        "2.06 s 撤托     /     2.70 s 分组供电     /     32.70 s 结束",
        23,
        MUTED,
    )
    label(
        im, (1860, 975), "判据包括 10 mm、10°、全程无外部支撑", 23, MUTED, anchor="rm"
    )
    footer(
        im,
        "单手固定腕   ·   自由实心配重件   ·   正常重力   ·   下落时视野放宽",
        "1 kHz 物理记录    /    无实物验证",
    )
    return im


def run(o):
    count = {} if o.preview else counts(o.summary)
    movie = None if o.preview else Movie(o.out, fps=RATE)
    for i, (shape, g, *arms) in enumerate(SCENES, 1):
        views = [View(o.folder, shape, g, arm) for arm in arms]
        try:
            for t in [2050, 2650, END] if o.preview else CLOCK:
                image = frame(views, count, i, int(t))
                if o.preview:
                    image.resize((960, 540)).save(o.out.with_name(f"proof_{i}_{t}.png"))
                else:
                    if t == END and i == 2:
                        image.save(o.out.with_suffix(".png"))
                    movie.add(image, RATE + 1 if t == END else 1)
        finally:
            for view in views:
                view.close()
        print(i, shape, flush=True)
    if movie:
        movie.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=OUT / "reference")
    p.add_argument("--summary", type=Path, default=REPORT / "summary.csv")
    p.add_argument("--out", type=Path, default=REPORT.parent / "bench.mp4")
    p.add_argument("--preview", action="store_true")
    run(p.parse_args())
