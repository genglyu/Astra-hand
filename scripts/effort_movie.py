"""Matched physical replays and per-finger positive mechanical work, including grasp and stop."""

import argparse

import numpy as np
from demo import profile
from effort_eval import OUT
from finger_compare import CROP, FRAME, KINDS, TOP
from fruit import FINGER_DOF, motion_args, periodic_digits, play
from hand import ROOT
from inhand_movie import render
from lab_movie import AMBER, BG, LIGHT, MINT, MUTED, RULE, encode, layout
from PIL import Image

DIGITS = dict(zip(FINGER_DOF, ("拇指", "食指", "中指", "无名指", "小指")))
ITEMS = {"apple": "苹果", "ball": "球体"}


class Motion:
    def __init__(self, kind, economy):
        self.key = kind + ("_economy" if economy else "")
        self.tone = MINT if economy else AMBER
        self.title = ITEMS[kind] + (
            "   /   加入动作成本" if economy else "   /   原动作"
        )
        r, d = play(kind, **motion_args(profile(self.key) if economy else None))
        if not r["passed"]:
            raise ValueError("The requested motion did not pass")
        with np.load(
            OUT / f"{kind}.npz" if economy else OUT.parent / f"{kind}.npz"
        ) as source:
            np.testing.assert_allclose(source["qpos"], d["qpos"], rtol=0, atol=1e-9)
        dq = np.diff(d["qpos"][:, :22], axis=0)
        joint = np.maximum(dq * d["torque_nm"], 0.0)
        self.radians = np.r_[0, np.cumsum(np.abs(dq).sum(1))]
        allwork = np.vstack([np.zeros(22), np.cumsum(joint, axis=0)])
        self.work = np.stack(
            [allwork[:, sl].sum(1) for sl in FINGER_DOF.values()], axis=1
        )
        self.on = np.vstack([np.zeros(5, dtype=bool), d["normal_n"][:, 1:] > 0.01])
        self.total = self.work.sum(1)
        self.periodic = periodic_digits(d["ctrl"])
        self.start = int(d["settle_steps"])
        self.stop = int(d["stop_steps"])
        self.angle = d["turns"]
        self.angle[: self.start] = 0.0
        self.q0 = d["qpos"][0]
        np.testing.assert_allclose(self.total[-1], r["effort"]["positive_work_j"])


def frame(records, k):
    t = k * 5
    im = Image.new("RGB", (1600, 900), BG)
    d, put = layout(im)
    for j, r in enumerate(records):
        x = 800 * j
        with Image.open(ROOT / ".cache" / r.key / f"{k:04d}.png") as src:
            im.paste(
                src.convert("RGB").crop(CROP).resize(FRAME, Image.Resampling.LANCZOS),
                (x, TOP),
            )
        c = r.tone
        d.rectangle((x + 30, 27, x + 36, 64), fill=c)
        put(x + 56, 43, r.title, 31, LIGHT, "bold")
        phase = "预握" if t < r.start else "停稳" if t >= r.stop else "旋转"
        put(x + 462, 46, phase, 22, c, "bold", "rm")
        put(x + 586, 46, f"{t * 0.001:.2f} s", 21, MUTED, "mono", "rm")
        put(
            x + 714,
            44,
            f"{r.angle[t]:.2f}" if abs(r.angle[t]) >= 0.005 else "0.00",
            29,
            LIGHT,
            "mono",
            "rm",
        )
        put(x + 727, 45, "圈", 20, LIGHT)
        put(x + 37, 777, "累计正机械功", 21, MUTED)
        put(x + 341, 776, f"{r.total[t]:.2f} J", 29, c, "mono", "rm")
        put(x + 420, 777, "关节总行程", 21, MUTED)
        put(x + 762, 776, f"{r.radians[t]:.1f} rad", 26, LIGHT, "mono", "rm")
        for h, digit in enumerate(DIGITS):
            xx = x + 38 + 148 * h
            q = r.work[t, h]
            d.ellipse((xx, 822, xx + 10, 832), fill=c if r.on[t, h] else RULE)
            put(xx + 18, 826, DIGITS[digit], 19, LIGHT, "bold")
            put(xx + 132, 826, f"{q:.2f}", 17, c, "mono", "rm")
            d.rounded_rectangle((xx, 850, xx + 132, 858), 4, fill=RULE)
            frac = min(q / 6.0, 1.0)
            if frac > 0.01:
                d.rounded_rectangle((xx, 850, xx + 132 * frac, 858), 4, fill=c)
        put(x + 37, 880, "亮点表示接触    ·    各指做功单位为 J", 16, MUTED)
        put(
            x + 760,
            880,
            "周期指令   " + "、".join(DIGITS[n] for n in r.periodic),
            16,
            c,
            "regular",
            "rm",
        )
    d.line((799, 0, 799, 900), fill=RULE, width=2)
    return im


def compose():
    with encode(OUT / "comparison.mp4") as send:
        for kind in KINDS:
            records = [Motion(kind, e) for e in (False, True)]
            a, b = records
            np.testing.assert_array_equal(a.q0, b.q0)
            assert (len(a.angle), a.start, a.stop) == (len(b.angle), b.start, b.stop)
            for k in range(0, len(a.angle) // 5 + 1, 4):
                im = frame(records, k)
                if k == 700:
                    im.save(OUT / (kind + "_preview.png"))
                send(im)
            print(kind, "work J", a.total[-1], b.total[-1], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--render", action="store_true")
    opt = p.parse_args()
    if opt.render:
        for kind in KINDS:
            render(kind)
            render(kind + "_economy")
    compose()
