"""Re-run a selected pair. Rebuild exposures causally, then compare to the independent log."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import argparse
import json
import subprocess

import mujoco as mj
import numpy as np
from demo import save
from edge import GATES, load
from export import samples
from hand import ROOT
from lab_movie import AMBER, BG, LIGHT, MINT, MUTED, RULE, encode, layout
from optics import Renderer
from scipy.spatial.transform import Rotation
from sight_eval import DEST
from sight_loop import run_feedback
from sight_policy import NET
from weighted import build, trial

KEYS = ("sight_blind", "sight_rig")
FOLDER = DEST / "example"
TICKS = range(0, 2581, 10)


def setup(row):
    m = build()
    p = m.body("pen")
    p.inertia[:] *= row["mass_g"] / 14
    p.mass[:] = row["mass_g"] * 0.001
    m.geom("barrel").friction[0] = row["friction"]
    mj.mj_setConst(m, mj.MjData(m))
    return m


def prepare(case, folder):
    archive = json.loads((DEST / "closed_loop.json").read_text())
    row = archive["trials"][case]
    net = load(NET)
    m = setup(row)
    rig = Renderer()
    try:
        first = None
        for mode, key in zip(("blind", "rig"), KEYS):
            if mode == "blind":
                r, data = trial(m, net, "blind", seed=row["seed"], delta=row["delta"])
                first = data["qpos"]
            else:
                r, data = run_feedback(
                    rig, m, net, mode, np.array(row["delta"]), row["seed"]
                )
                np.testing.assert_array_equal(
                    first[: GATES[0] + 1], data["qpos"][: GATES[0] + 1]
                )
            expected = row["scores"][mode]
            np.testing.assert_allclose(r["turns"], expected["turns"], atol=1e-10)
            assert (
                r["passed"] == expected["passed"]
                and r["choices"] == expected["choices"]
            )
            r.update(
                case=case,
                seed=row["seed"],
                delta=row["delta"],
                sensors_in_model=m.nsensor,
                insert_offset_mm=49,
                com_offset_mm=14,
                task="weighted",
            )
            save(key, r, data, folder)
            # Paint azimuth is independent of the cylinder's physics, just as in CameraArray.
            roll = Rotation.from_euler(
                "z", np.random.default_rng(row["seed"]).uniform(-np.pi, np.pi)
            )
            q = data["qpos"].copy()
            q[:, 25:] = (
                Rotation.from_quat(q[:, 25:], scalar_first=True) * roll
            ).as_quat(scalar_first=True)
            samples(key, m, {"qpos": q})
            print(key, case, r["choices"], r["turns"], r["passed"], flush=True)
            if mode == "rig":
                frames = {}
                for times, views in zip(data["camera_ms"], data["camera_view"]):
                    for c in np.unique(views[views >= 0]):
                        s = times[views == c].max()
                        frames[f"rgb_{c}_{s}"] = rig.image(q[s], c)[0]
                np.savez_compressed(folder / "latest.npz", **frames)
    finally:
        rig.close()


def render():
    for name in KEYS:
        with (ROOT / ".cache" / (name + ".log")).open("w") as log:
            subprocess.run(
                [
                    str(ROOT / ".cache/cycles/bin/python"),
                    "scripts/studio.py",
                    name,
                    *[str(t // 5) for t in TICKS],
                ],
                cwd=ROOT,
                env={**os.environ, "SPP": os.getenv("SPP", "24"), "SCALE": "100"},
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )


def compose(folder):
    from PIL import Image

    traces = []
    scores = []
    for name in KEYS:
        with np.load(folder / f"{name}.npz") as src:
            traces.append(dict(src))
        scores.append(json.loads((folder / f"{name}.json").read_text()))
    with np.load(folder / "latest.npz") as src:
        images = dict(src)
    archive = json.loads((DEST / "closed_loop.json").read_text())
    with encode(folder / "control.mp4", 25) as send:
        for t in TICKS:
            im = Image.new("RGB", (1600, 900), BG)
            d, put = layout(im)
            g = np.searchsorted(GATES, t, side="right") - 1
            for j, key in enumerate(KEYS):
                x = 800 * j
                tone = AMBER if j == 0 else MINT
                with Image.open(ROOT / ".cache" / key / f"{t // 5:04d}.png") as photo:
                    im.paste(photo, (x, 88))
                d.rectangle((x + 31, 25, x + 37, 63), fill=tone)
                put(
                    x + 54,
                    41,
                    ("固定动作", "双近腕与头部相机纠偏")[j],
                    30,
                    LIGHT,
                    "bold",
                )
                turns = traces[j]["turns"][t] if t >= 180 else 0.0
                put(x + 699, 43, f"{turns:.2f}", 35, tone, "mono", "rm")
                put(x + 715, 45, "圈", 23)
            d.line((799, 16, 799, 884), fill=RULE, width=2)
            put(
                35,
                812,
                f"偏重笔   /   同一初态     ·     样本 {scores[0]['case']:03d}",
                23,
                LIGHT,
                "bold",
            )
            put(35, 860, "重放 0.25×    ·    固定手腕    ·    无触觉输入", 20, MUTED)
            put(744, 812, f"{t:4d} ms", 23, LIGHT, "mono", "rm")
            if t >= 1700:
                result = archive["summary"]
                put(
                    837,
                    812,
                    f"本次结果    固定动作{'通过' if scores[0]['passed'] else '未通过'}    ·    相机纠偏{'通过' if scores[1]['passed'] else '未通过'}",
                    25,
                    MINT,
                    "bold",
                )
                put(
                    837,
                    859,
                    f"{archive['n']} 次独立试验    固定动作通过 {result['blind']['passed']} 次    ·    相机纠偏通过 {result['rig']['passed']} 次",
                    20,
                    MUTED,
                )
            else:
                put(836, 810, "纠偏时刻", 22, LIGHT, "bold")
                put(836, 859, "动作编号", 19, MUTED)
                for i, stamp in enumerate(GATES):
                    col = MINT if g >= i else MUTED
                    put(1026 + i * 151, 812, f"{stamp} ms", 22, col, "mono", "mm")
                    put(
                        1026 + i * 151,
                        858,
                        f"{scores[1]['choices'][i]:02d}" if g >= i else "–",
                        23,
                        col,
                        "mono",
                        "mm",
                    )
                if g >= 0 and t - GATES[g] < 270:
                    data = traces[1]
                    times = data["camera_ms"][g]
                    views = data["camera_view"][g]
                    d.rounded_rectangle((813, 105, 957, 512), radius=10, fill=BG)
                    for c, title in enumerate(("近腕 A", "近腕 B", "头部")):
                        s = times[views == c].max()
                        thumb = Image.fromarray(images[f"rgb_{c}_{s}"]).resize(
                            (128, 96), Image.Resampling.LANCZOS
                        )
                        y = 113 + c * 133
                        im.paste(thumb, (820, y))
                        put(821, y + 111, title, 15, LIGHT)
                        put(950, y + 111, f"{s} ms", 14, MUTED, "mono", "rm")
            if t == 1160:
                im.save(folder / "control.png")
            send(im, 18 if t in (0, TICKS[-1]) else 1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--case", type=int, default=172)
    p.add_argument("--render", action="store_true")
    p.add_argument("--compose", action="store_true")
    opt = p.parse_args()
    folder = (
        FOLDER if opt.case == 172 else ROOT / ".cache" / "sight" / f"case_{opt.case}"
    )
    prepare(opt.case, folder)
    if opt.render:
        render()
    if opt.render or opt.compose:
        compose(folder)
