"""Record the actual transfer, with fixed audience and behind-the-hand cameras."""

import argparse

import numpy as np
from export import samples
from snap import CACHE, OUT
from snap_play import CONTROL, material
from stage_render import render


def prepare():
    with np.load(CONTROL) as f:
        a = dict(f)
    with np.load(OUT / "snap.npz") as f:
        q = f["qpos"]
    m = material(a)
    CACHE.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        CACHE / "camera.npz", eye=a["eye"], R=a["R"], c=a["c"], size=a["size"]
    )
    for scene in ("snap", "snap_rear"):
        samples(scene, m, {"qpos": q})
    return len(q)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true")
    p.add_argument("--spp", type=int, default=24)
    p.add_argument("--prepare", action="store_true")
    a = p.parse_args()
    count = prepare()
    if not a.prepare:
        moments = np.arange(120, 830, 5)
        render(
            "snap",
            np.union1d(np.arange(0, count, 20), moments),
            spp=a.spp,
            force=a.force,
        )
        render("snap_rear", moments, spp=a.spp, force=a.force)
