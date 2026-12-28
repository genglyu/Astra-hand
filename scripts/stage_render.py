"""Sample at 200 Hz without object warping; use the recorded MuJoCo rigid transforms."""

import argparse
import os
import subprocess

import numpy as np
from export import samples
from tricks import CACHE, OUT, ROOT, TASKS, specimen


def ticks(key, nt):
    if key == "walk":
        return np.union1d(np.arange(0, nt, 20), np.arange(120, min(nt, 3800), 10))
    if key in ("toss", "prop"):
        return np.union1d(np.arange(0, nt, 20), np.arange(100, min(nt, 780), 5))
    if key.startswith("orbit"):
        return np.arange(0, nt, 20)
    if key == "cards_back":
        return np.arange(500, min(nt, 1250), 5)
    return np.arange(0, nt, 20)


def render(key, stamps, view=0, spp=24, force=False):
    folder = ROOT / ".cache" / key
    folder.mkdir(exist_ok=True, parents=True)
    indices = []
    from PIL import Image

    for t in stamps:
        assert t % 5 == 0
        f = folder / f"{t // 5:04d}.png"
        if not force and f.exists():
            try:
                with Image.open(f) as im:
                    if im.size == (1600, 900):
                        im.verify()
                        continue
            except (ValueError, OSError, SyntaxError):
                pass
        indices.append(str(t // 5))
    if not indices:
        return
    CACHE.mkdir(parents=True, exist_ok=True)
    with (CACHE / f"{key}.blender.log").open("w") as log:
        subprocess.run(
            [
                str(ROOT / ".cache/cycles/bin/python"),
                "scripts/studio.py",
                key,
                *indices,
            ],
            cwd=ROOT,
            env={**os.environ, "SPP": str(spp), "SCALE": "100", "VIEW": str(view)},
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    print("Done", key, len(indices), flush=True)


def build(job, view=0, spp=24, force=False):
    name = "cards" if job.startswith("cards") else job
    with np.load(OUT / f"{name}.npz") as src:
        q = src["qpos"]
    samples(job, specimen(name), {"qpos": q})
    render(job, ticks(job, len(q)), view, spp, force)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tasks", nargs="+", choices=[*TASKS, "cards_back"])
    ap.add_argument("--spp", type=int, default=24)
    ap.add_argument("--force", action="store_true")
    opts = ap.parse_args()
    for k in opts.tasks:
        build(k, int(k == "cards_back"), opts.spp, opts.force)
