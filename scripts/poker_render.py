"""Render three simultaneous views from the same forward simulation."""

import argparse
from pathlib import Path

import numpy as np
from export import samples
from poker import CACHE, OUT
from snap_play import PARAMS, material
from stage_render import render

VIEWS = ("poker", "poker_rear", "poker_side")


def prepare(record):
    with np.load(record) as f:
        q = f["qpos"]
        a = {k: f[k] for k in (*PARAMS, "eye", "R", "c")}
    m = material(a)
    CACHE.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        CACHE / "camera.npz", eye=a["eye"], R=a["R"], c=a["c"], size=a["size"]
    )
    for key in VIEWS:
        samples(key, m, {"qpos": q})
    return len(q)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--file", type=Path, default=OUT / "poker.npz")
    p.add_argument("--force", action="store_true")
    p.add_argument("--spp", type=int, default=24)
    p.add_argument("--times", type=int, nargs="+")
    p.add_argument("--views", nargs="+", default=list(VIEWS), choices=VIEWS)
    a = p.parse_args()
    count = prepare(a.file)
    for key in a.views:
        moments = np.union1d(np.arange(0, count, 20), np.arange(140, 865, 5))
        render(key, a.times or moments, spp=a.spp, force=a.force)
