"""Replay the first large, cleanly recovered undershoot in the paired yaw trials."""

import argparse
import json
import os
import subprocess

import mujoco as mj
import numpy as np
from export import samples
from fruit import orientation, play, specimen
from hand import ROOT
from movie import DIM, LIGHT, font
from PIL import Image, ImageDraw
from weighted import OUTPUT

PAIR = OUTPUT / "comparison"
KEYS = ("apple_timed", "apple_camera")
INDEX = 4


def prepare():
    PAIR.mkdir(parents=True, exist_ok=True)
    a, b = (
        json.loads((OUTPUT / f"apple{x}_orientation.json").read_text())["trials"][INDEX]
        for x in ("", "_camera")
    )
    assert a["yaw_deg"] == b["yaw_deg"] and a["delta_mm"] == b["delta_mm"]
    m = specimen("apple")
    ratio = a["mass_g"] / 116.0
    m.body("item").mass[:] *= ratio
    m.body("item").inertia[:] *= ratio
    m.geom("skin").friction[0] = a["friction"]
    mj.mj_setConst(m, mj.MjData(m))
    ticks = []
    for name, row in zip(KEYS, (a, b)):
        r, data = play(
            "apple",
            m=m,
            delta=np.array(a["delta_mm"]) * 0.001,
            rotation=[np.deg2rad(a["yaw_deg"]), 0.0, 0.0],
            camera_seed=row.get("camera_seed"),
        )
        np.testing.assert_allclose(r["turns"], row["turns"], atol=1e-7)
        q = data["qpos"]
        if name == KEYS[0]:
            # Continue simulating the passive hold to match the longer camera episode.
            sim = mj.MjData(m)
            sim.qpos[:] = q[0]
            for u in data["ctrl"]:
                sim.ctrl[:] = u
                mj.mj_step(m, sim)
            np.testing.assert_allclose(sim.qpos, q[-1], atol=1e-10)
            extension = []
            for _ in range(round(b["duration_s"] * 1000) - len(data["ctrl"])):
                mj.mj_step(m, sim)
                extension.append(sim.qpos.copy())
            q = np.vstack([q, extension])
        ticks.append(q)
        samples(name, m, {"qpos": q})
        target = PAIR / f"{name}.npz"
        np.savez_compressed(
            target,
            qpos=q,
            turns=orientation(q, 600)[0],
            stop=data["stop_steps"],
            estimated=data.get("estimated_turns", []),
            timestamps=data.get("camera_ms", []),
        )
    assert ticks[0].shape == ticks[1].shape
    assert np.array_equal(ticks[0][:4801], ticks[1][:4801])
    (PAIR / "setup.json").write_text(
        json.dumps({"index": INDEX, "blind": a, "camera": b}, indent=2) + "\n"
    )
    print(a["turns"], b["turns"], len(ticks[0]), flush=True)


def render():
    with np.load(PAIR / f"{KEYS[1]}.npz") as data:
        frames = range(0, len(data["turns"]) // 5 + 1, 4)
    for name in KEYS:
        indices = [i for i in frames if name == KEYS[0] or i > 960]
        with (ROOT / ".cache" / (name + ".log")).open("w") as log:
            subprocess.run(
                [
                    str(ROOT / ".cache/cycles/bin/python"),
                    "scripts/studio.py",
                    name,
                    *map(str, indices),
                ],
                cwd=ROOT,
                env={**os.environ, "SPP": os.getenv("SPP", "24"), "SCALE": "100"},
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )


def compose():
    setup = json.loads((PAIR / "setup.json").read_text())
    ui = [setup["blind"], setup["camera"]]
    recordings = []
    for name in KEYS:
        with np.load(PAIR / (name + ".npz")) as d:
            recordings.append(d["turns"])
    frame_count = len(recordings[-1]) // 5
    target = PAIR / "apple_feedback.mp4"
    tmp = target.with_suffix(".part.mp4")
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
        str(tmp),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for k in range(0, frame_count + 1, 4):
            tick = k * 5
            pic = Image.new("RGB", (1600, 900), "#0d1926")
            dr = ImageDraw.Draw(pic)

            def tag(x, y, txt, size=23, style="regular", ink=LIGHT, anchor="lm", dr=dr):
                dr.text((x, y), txt, font=font(size, style), fill=ink, anchor=anchor)

            for j, task in enumerate(KEYS):
                name = KEYS[0] if k <= 960 else task
                with Image.open(ROOT / ".cache" / name / f"{k:04d}.png") as frame:
                    pic.paste(frame, (j * 800, 92))
                x = j * 800 + 45
                tone = ["#ffb581", "#75e7d4"][j]
                dr.rectangle((x, 29, x + 7, 63), fill=tone)
                tag(x + 25, 44, ["固定动作", "视觉收尾"][j], 33, "bold")
                desc = ["预设拨动 10 次", "俯视双标记   ·   50 fps"][j]
                tag(x + 704, 46, desc, 23, "regular", DIM, "rm")
                current = recordings[j][tick]
                step = (tick - 600) // 420
                done = step >= ui[j]["cycles"]
                if tick < 600:
                    state = "抓稳"
                elif done:
                    state = f"完成 {ui[j]['cycles']} 次   ·   保持"
                elif j == 1 and step == 11:
                    state = f"第 12 次   ·   幅度 {100 * ui[1]['cycle_gains'][11]:.0f}%"
                elif j == 1 and step >= 10:
                    state = "第 11 次   ·   继续拨动"
                else:
                    state = f"第 {step + 1} 次拨动"
                tag(
                    x,
                    837,
                    f"{current if tick >= 600 and abs(current) > 0.005 else 0:.2f}",
                    53,
                    "mono",
                    tone,
                )
                tag(x + 150, 844, "圈", 24, "regular", DIM)
                tag(x + 270, 838, state, 24, "bold")
                tag(x + 704, 838, f"{tick / 1000:.2f} s", 21, "mono", DIM, "rm")
                for l in range(12):
                    color = tone if l <= step and l < ui[j]["cycles"] else "#34485b"
                    loc = x + l * 59
                    dr.rounded_rectangle(
                        (loc, 881, loc + 51, 885), radius=2, fill=color
                    )
            dr.rectangle((798, 0, 801, 900), fill="#0b1520")
            if k == 1160:
                pic.save(PAIR / "comparison.png")
            proc.stdin.write(pic.tobytes())
    if proc.returncode:
        raise RuntimeError("Apple comparison encode failed")
    tmp.replace(target)
    print(target, flush=True)


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument(
        "--compose", action="store_true", help="Only encode the existing paired frames"
    )
    if not arg.parse_args().compose:
        prepare()
        render()
    compose()
