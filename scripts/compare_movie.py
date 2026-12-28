"""Replay a selected same-start pair from the independent noise experiment."""

import argparse
import json
import os
import subprocess

import numpy as np
from demo import OUT, save
from edge import BUNDLE, MIXED, load
from experiment import cases, run_episode, setup
from export import samples
from hand import ROOT, model
from movie import DIM, LIGHT, ORANGE, font
from PIL import Image, ImageDraw

TRIAL = 274
FOLDER = OUT / "edge" / "example"
TASKS = ("edge_fixed", "edge_joint")
SLOW = range(84, 293)
NORMAL = range(0, 518, 4)


def prepare():
    job = list(cases(94032, 512, "noisy"))[TRIAL]
    setup(BUNDLE)
    m = model()
    trials = OUT / "edge" / "noise_trials.json"
    for name, mode, col in zip(TASKS, ["tuned", "joint"], [0, 4]):
        r, d = run_episode(*job[:-1], mode, job[-1], weights=load(MIXED))
        if (
            trials.exists()
            and json.loads((trials.parent / "noise.json").read_text())["seed"] == 94032
        ):
            original = json.loads(trials.read_text())
            if len(original) > TRIAL:
                np.testing.assert_allclose(
                    original[TRIAL][col]["turns"], r["turns"], atol=1e-9
                )
        save(name, r, d, FOLDER)
        samples(name, m, d)
        print(name, r["choices"], r["turns"], flush=True)
    with (
        np.load(FOLDER / "edge_fixed.npz") as a,
        np.load(FOLDER / "edge_joint.npz") as b,
    ):
        assert np.array_equal(a["qpos"][:461], b["qpos"][:461])
        assert np.array_equal(a["gravity"], b["gravity"])


def render():
    options = {**os.environ, "SPP": os.getenv("SPP", "28"), "SCALE": "100"}
    for name in TASKS:
        frames = sorted(set(NORMAL) | set(SLOW))
        with (ROOT / ".cache" / (name + ".log")).open("w") as log:
            subprocess.run(
                [
                    str(ROOT / ".cache/cycles/bin/python"),
                    "scripts/studio.py",
                    name,
                    *map(str, frames),
                ],
                env=options,
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
            )


def compose():
    series = {}
    for task in TASKS:
        with np.load(FOLDER / f"{task}.npz") as d:
            series[task] = d["turns"]
    metrics = json.loads((FOLDER / "edge_joint.json").read_text())
    scorefile = FOLDER.parent / "noise.json"
    scores = json.loads(scorefile.read_text()) if scorefile.exists() else None
    bg = "#101924"
    teal = "#77e1cb"

    def frame(k, phase):
        canvas = Image.new("RGB", (1600, 900), bg)
        for j, name in enumerate(TASKS):
            with Image.open(ROOT / ".cache" / name / f"{k:04d}.png") as view:
                assert view.size == (800, 692)
                canvas.paste(view, (800 * j, 88))
        pen = ImageDraw.Draw(canvas)

        def label(x, y, msg, size, face="regular", fg=LIGHT, anchor="lm"):
            pen.text((x, y), msg, font=font(size, face), fill=fg, anchor=anchor)

        pen.line((799, 22, 799, 780), fill="#435365", width=2)
        i = k * 5
        for j, (task, name, col) in enumerate(
            zip(TASKS, ["优化固定轨迹", "关节反馈模型"], [ORANGE, teal])
        ):
            x = 800 * j
            pen.rectangle((x + 38, 30, x + 44, 60), fill=col)
            label(x + 60, 43, name, 32, "bold")
            vec = series[task]
            label(x + 693, 43, f"{max(vec[i], 0):.2f}", 45, "mono", col, "rm")
            label(x + 710, 44, "圈", 26, "regular", LIGHT)
            if phase == "end" and scores:
                key = "tuned" if j == 0 else "mixed_high"
                label(x + 41, 134, "高噪声组通过次数", 20, "regular", DIM)
                label(
                    x + 41,
                    181,
                    f"{scores['successes'][key]} / {scores['n']}",
                    28,
                    "mono",
                    col,
                )
            elif phase != "end":
                # Cumulative azimuth, drawn only up to the displayed instant.
                l = x + 42

                def pt(n, l=l, vec=vec):
                    return l + 175 * n / 1600, 217 - 43 * vec[n]

                for count in range(3):
                    y = 217 - count * 43
                    pen.line((l, y, l + 175, y), fill="#465365")
                label(l, 112, "累计圈数", 17, "regular", DIM)
                if i:
                    pts = [pt(n) for n in range(0, min(i, 1600) + 1, 5)]
                    pen.line(pts, fill=col, width=3)
                xx, yy = pt(min(i, 1600))
                pen.ellipse((xx - 4, yy - 4, xx + 4, yy + 4), fill=col)
        if phase == "end":
            label(43, 822, "同一初态的单次对照", 27, "bold")
            label(43, 863, "只读关节角  ·  无视觉和触觉输入", 21, "regular", DIM)
            label(1556, 822, "500 Hz 控制  /  MuJoCo 1 kHz", 25, "regular", LIGHT, "rm")
            label(
                1556,
                863,
                "高噪声组  ·  样本 " + str(TRIAL + 1) + "  ·  9.81 m/s²",
                21,
                "regular",
                DIM,
                "rm",
            )
        else:
            label(
                40, 815, "1×   实时" if phase == "live" else "0.25×   慢放", 25, "bold"
            )
            label(40, 860, f"{i * 0.001:.3f} s", 23, "mono", DIM)
            label(
                1558,
                815,
                "指令频率 500 Hz    ·    9.81 m/s²",
                22,
                "regular",
                LIGHT,
                "rm",
            )
            label(
                1558,
                859,
                f"同一支笔    {metrics['mass_g']:.2f} g    ·    μ = {metrics['friction']:.3f}",
                21,
                "regular",
                DIM,
                "rm",
            )
            l, r = 295, 1130
            label(l, 813, "模型决策时刻", 19, "regular", DIM)
            pen.line((l, 848, r, 848), fill="#4d6279", width=3)
            elapsed = l + (r - l) * min(i / 1600, 1)
            pen.line((l, 848, elapsed, 848), fill=teal, width=4)
            for gate in (460, 740, 920, 1100):
                xx = l + (r - l) * gate / 1600
                color = teal if i >= gate else DIM
                pen.ellipse((xx - 7, 841, xx + 7, 855), fill=color)
                label(xx, 874, f"{gate} ms", 16, "mono", color, "mm")
        return canvas

    still = frame(220, "slow")
    still.save(FOLDER.parent / "preview.png")
    dest = FOLDER.parent / "control.mp4"
    temp = dest.with_suffix(".part.mp4")
    options = [
        "ffmpeg",
        "-v",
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
        "-crf",
        "16",
        "-preset",
        "fast",
        "-threads",
        "6",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(temp),
    ]
    with subprocess.Popen(options, stdin=subprocess.PIPE) as pipe:
        for frames, speed in [(NORMAL, "live"), (SLOW, "slow")]:
            for k in frames:
                pipe.stdin.write(frame(k, speed).tobytes())
        end = frame(NORMAL[-1], "end").tobytes()
        for _ in range(120):
            pipe.stdin.write(end)
    if pipe.returncode:
        raise RuntimeError("ffmpeg failed")
    temp.replace(dest)
    print(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--compose-only", action="store_true")
    opt = parser.parse_args()
    if not opt.compose_only:
        prepare()
        render()
    compose()
