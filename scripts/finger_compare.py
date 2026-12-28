"""Synchronize two control programs, tracking distal links and measured joint travel."""

import argparse
import subprocess
from functools import lru_cache

import numpy as np
from fruit import FINGER_DOF, specimen
from hand import ROOT, model
from inhand_movie import render
from movie import DIM, LIGHT, font
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation
from weighted import OUTPUT

FOLDER = OUTPUT / "simple"
KINDS = ("apple", "ball")
LABEL = {
    "apple": "苹果",
    "ball": "球体",
    "thumb": "拇指",
    "index": "食指",
    "ring": "无名指",
}
ACCENTS = ("#ffbb79", "#72e6d5")
CROP = (480, 0, 1580, 900)
FRAME = (800, 654)
TOP = 92


def project(key, kind, digits, *, crop=True):
    """Project distal-link centres, using the perspective and rig from studio.py."""
    m = model() if kind == "flip" else specimen(kind)
    with np.load(ROOT / ".cache" / f"{key}_poses.npz") as d:
        poses = d["poses"]
        ids = [m.body("right_" + dig + "_DP").id for dig in digits]
        assert all(d["names"][j] == m.body(j).name for j in ids)
        points = np.array(
            [
                poses[:, j, :3]
                + Rotation.from_quat(poses[:, j, 3:], scalar_first=True).apply(
                    m.body(j).ipos
                )
                for j in ids
            ]
        )
    return project_points(points, crop=crop, flip=kind == "flip")


def project_points(points, *, crop=False, flip=False):
    aim = np.array([-1.24, 0.05, 0.79] if flip else [-0.649, 0.032, 0.413])
    world = points[:, :, [2, 1, 0]] * [-10.0, 10.0, 10.0]
    fwd = np.array([1, 0.51, -0.31] if flip else [0.57, 0.82, -1.22])
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1])
    right /= np.linalg.norm(right)
    top = np.cross(right, fwd)
    v = world - aim
    xy = v @ np.stack((right, -top)).T
    distance, cx = (9.0, 0.638) if flip else (6.06, 0.68)
    uv = xy * (62 * 1600 / 36) / (distance + v @ fwd)[:, :, None] + [1600 * cx, 450]
    if not crop:
        return uv
    return (uv - CROP[:2]) * np.divide(FRAME, CROP[2:] - np.array(CROP[:2])) + [0, TOP]


class Recording:
    def __init__(self, kind, simple):
        self.key = kind + "_simple" if simple else kind
        self.digits = ("thumb", "index") if kind == "apple" else ("index", "ring")
        with np.load((FOLDER if simple else OUTPUT) / f"{kind}.npz") as d:
            self.start, self.stop = int(d["settle_steps"]), int(d["stop_steps"])
            self.turn = d["turns"]
            self.turn[: self.start] = 0
            self.q0 = d["qpos"][0]
            motion = np.abs(np.diff(d["qpos"][:, :22], axis=0))
            motion[: self.start] = 0
            motion[self.stop :] = 0
            travel = np.rad2deg(np.cumsum(motion, axis=0))
            travel = np.vstack([np.zeros(22), travel])
            self.travel = np.stack(
                [travel[:, FINGER_DOF[name]].sum(1) for name in self.digits]
            )
            ids = [d["fingers"].tolist().index(digit) for digit in self.digits]
            self.on = np.vstack([np.zeros(2, bool), d["normal_n"][:, ids] > 0.01])
        self.xy = project(self.key, kind, self.digits)
        assert 5 * (self.xy.shape[1] - 1) + 1 == len(self.turn)


def frame(kind, records, k):
    t = 5 * k
    im = Image.new("RGB", (1600, 900), "#0c1825")
    dr = ImageDraw.Draw(im)

    def tag(x, y, txt, size=22, style="regular", ink=LIGHT, anchor="lm"):
        dr.text((x, y), txt, font=font(size, style), fill=ink, anchor=anchor)

    for j, s in enumerate(records):
        x = 800 * j
        tone = ACCENTS[j]
        with Image.open(ROOT / ".cache" / s.key / f"{k:04d}.png") as raw:
            assert raw.size == (1600, 900)
            im.paste(
                raw.convert("RGB").crop(CROP).resize(FRAME, Image.Resampling.LANCZOS),
                (x, TOP),
            )
        dr.rectangle((x + 36, 27, x + 42, 64), fill=tone)
        tag(x + 61, 44, LABEL[kind] + "   /   " + ("原动作", "三指拨动")[j], 33, "bold")
        phase = "预握" if t < s.start else ("停稳" if t >= s.stop else "旋转")
        tag(x + 472, 47, phase, 23, "bold", tone, "rm")
        tag(x + 615, 47, f"{t / 1000:.2f} s", 23, "mono", DIM, "rm")
        angle = s.turn[t] if abs(s.turn[t]) >= 0.005 else 0
        tag(x + 717, 47, f"{angle:.2f}", 30, "mono", LIGHT, "rm")
        tag(x + 729, 48, "圈", 22)
        tag(x + 39, 776, "旋转阶段的关节累计行程", 21, "bold", DIM)
        tag(x + 761, 776, f"{s.travel[:, t].sum():,.0f}°", 27, "mono", tone, "rm")
        for h, digit in enumerate(s.digits):
            on = s.on[t, h]
            px, py = s.xy[h, k] + [x, 0]
            # Leader lines end at the projected centre of the distal link, not a contact patch.
            lx = x + 33
            ly = TOP + {"index": 229, "thumb": 98, "ring": 518}[digit]
            w = 92 if digit == "ring" else 70
            path = [(lx + w / 2, ly), (px, py)]
            dr.line(path, fill="#223043", width=5)
            dr.line(path, fill=tone, width=2)
            dr.ellipse(
                (px - 7, py - 7, px + 7, py + 7), fill=tone, outline="#182739", width=2
            )
            dr.rounded_rectangle(
                (lx, ly - 21, lx + w, ly + 21), radius=9, fill="#142438"
            )
            tag(lx + w / 2, ly - 1, LABEL[digit], 21, "bold", tone, "mm")
            y = 823 + h * 43
            tag(x + 39, y, LABEL[digit], 21, "bold")
            dr.ellipse((x + 132, y - 5, x + 142, y + 5), fill=tone if on else "#425568")
            tag(
                x + 155,
                y,
                "接触" if on else "离开",
                19,
                "regular",
                tone if on else "#a6b9cb",
            )
            dr.rounded_rectangle(
                (x + 246, y - 5, x + 632, y + 5), radius=4, fill="#2b4155"
            )
            amt = s.travel[h, t]
            if amt > 0:
                dr.rounded_rectangle(
                    (x + 246, y - 5, x + 246 + 386 * amt / 2600, y + 5),
                    radius=4,
                    fill=tone,
                )
            tag(x + 760, y, f"{amt:,.1f}°", 21, "mono", LIGHT, "rm")
    dr.line((799, 0, 799, 900), fill="#253548", width=2)
    return im


def toss_frames():
    from demo import OUT, model
    from roles import pen_contacts

    recs = []
    for folder in (OUT, FOLDER):
        with np.load(folder / "flip.npz") as d:
            m = model()
            m.opt.gravity[:] = d["gravity"]
            q = d["qpos"]
            f = pen_contacts(m, d)[:, 2]
            delta = np.abs(np.diff(q[:, FINGER_DOF["middle"]], axis=0))
            travel = np.r_[0.0, np.rad2deg(delta.sum(1)).cumsum()]
            recs.append((q, d["turns"], f, travel))
    np.testing.assert_allclose(
        recs[0][0][:, 22:], recs[1][0][:, 22:], atol=1e-10, rtol=0
    )
    np.testing.assert_array_equal(recs[0][0][:296], recs[1][0][:296])
    for k in range(len(recs[0][0]) // 5 + 1):
        t = k * 5
        im = Image.new("RGB", (1600, 900), "#0c1825")
        dr = ImageDraw.Draw(im)

        def txt(x, y, label, sz=22, face="regular", ink=LIGHT, align="lm", dr=dr):
            dr.text((x, y), label, fill=ink, font=font(sz, face), anchor=align)

        for j, (_, turns, force, travel) in enumerate(recs):
            key = "flip" if j == 0 or k < 60 else "flip_simple"
            with Image.open(ROOT / ".cache" / key / f"{k:04d}.png") as raw:
                assert raw.size == (1600, 900)
                im.paste(
                    raw.convert("RGB")
                    .crop(CROP)
                    .resize(FRAME, Image.Resampling.LANCZOS),
                    (j * 800, TOP),
                )
            x = 800 * j
            col = ACCENTS[j]
            dr.rectangle((x + 36, 27, x + 42, 64), fill=col)
            txt(x + 61, 44, ("原版抛接", "中指只参与起抛")[j], 32, "bold")
            txt(x + 515, 44, "0.25×", 22, "mono", DIM, "rm")
            txt(x + 646, 44, f"{t * 0.001:5.3f} s", 21, "mono", DIM, "rm")
            txt(
                x + 760,
                44,
                f"{turns[t] if t >= 140 else 0.0:.2f} 圈",
                24,
                "bold",
                LIGHT,
                "rm",
            )
            # Mark only the measured middle finger. Its link position is projected using studio.py.
            px, py = projected_toss(key)[k]
            dr.line((x + 107, TOP + 430, x + px, py), fill="#071527", width=4)
            dr.line((x + 107, TOP + 430, x + px, py), fill=col, width=2)
            dr.ellipse(
                (x + px - 7, py - 7, x + px + 7, py + 7),
                fill=col,
                outline="#081423",
                width=2,
            )
            dr.rounded_rectangle(
                (x + 35, TOP + 407, x + 116, TOP + 453), 9, fill="#142438"
            )
            txt(x + 76, TOP + 429, "中指", 22, "bold", col, "mm")
            txt(x + 39, 782, "中指法向力", 21, "bold")
            txt(
                x + 280,
                782,
                f"{force[t - 1] if t else 0.0:4.2f} N",
                24,
                "mono",
                col,
                "rm",
            )
            txt(x + 420, 782, "中指关节累计行程", 21, "bold")
            txt(x + 760, 782, f"{travel[t]:5.1f}°", 24, "mono", col, "rm")
            txt(x + 39, 849, "起抛", 20, "regular", DIM)
            txt(x + 178, 849, "接回", 20, "regular", DIM)
            ax = x + 320
            for y in (818, 879):
                dr.line((ax, y, x + 760, y), fill="#30485d")
            dr.line(
                (ax + 440 * 295 / 1440, 816, ax + 440 * 295 / 1440, 880), fill="#718192"
            )
            if t:
                dr.line(
                    [
                        (ax + 440 * a / 1440, 879 - 61 * travel[a] / 155)
                        for a in range(0, t + 1, 5)
                    ],
                    fill=col,
                    width=3,
                )
            for a, b in ((140, 295), (295, len(force))):
                xp = x + 109 if a == 140 else x + 245
                count = np.sum(force[a : min(t, b)] > 0.01)
                txt(xp, 850, f"{count} ms", 18, "mono", col, "mm")
        dr.line((799, 0, 799, 900), fill="#253548", width=2)
        yield im


@lru_cache(None)
def projected_toss(key):
    return project(key, "flip", ["middle"])[0]


def compose(toss=False):
    target = FOLDER / ("flip_comparison.mp4" if toss else "comparison.mp4")
    partial = target.with_suffix(".part.mp4")
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        "1600x900",
        "-framerate",
        "50",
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
        str(partial),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        if toss:
            for idx, im in enumerate(toss_frames()):
                if idx == 210:
                    im.save(target.with_suffix(".png"))
                proc.stdin.write(im.tobytes())
        for kind in () if toss else KINDS:
            a, b = [Recording(kind, simple) for simple in (False, True)]
            np.testing.assert_array_equal(a.q0, b.q0)
            assert (len(a.turn), a.start, a.stop) == (len(b.turn), b.start, b.stop)
            for k in range(0, len(a.turn) // 5 + 1, 4):
                im = frame(kind, (a, b), k)
                if k == 700 and kind == "apple":
                    im.save(target.with_suffix(".png"))
                proc.stdin.write(im.tobytes())
            print(kind, "total travel", a.travel[:, -1], b.travel[:, -1], flush=True)
    if proc.returncode:
        raise RuntimeError("Encoding failed")
    partial.replace(target)
    print(target)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--compose", action="store_true", help="Reuse frames from inhand-movie"
    )
    p.add_argument("--toss", action="store_true", help="Compare toss and catch roles")
    args = p.parse_args()
    if not args.compose and args.toss:
        for key in ("flip", "flip_simple"):
            render(key, range(289))
    elif not args.compose:
        for key in KINDS:
            render(key)
            render(key + "_simple")
    compose(args.toss)
