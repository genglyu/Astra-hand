"""Render the same 1 kHz take at real time, with the moving hand and the actual six bands."""

import argparse

import numpy as np
from export import samples
from spin import DIR, make
from stage_render import render

MOVES = {
    "lower": ("orbit", 0),
    "upper": ("orbit_side", 1),
    "feedback": ("orbit_feedback", 0),
}


def build(key, spp=14, force=False):
    job, view = MOVES[key]
    with np.load(DIR / f"{key}.npz") as f:
        q = f["qpos"]
    samples(job, make(), {"qpos": q})
    render(job, np.arange(0, len(q), 20), view=view, spp=spp, force=force)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("items", nargs="+", choices=list(MOVES))
    p.add_argument("--spp", type=int, default=14)
    p.add_argument("--force", action="store_true")
    opt = p.parse_args()
    for item in opt.items:
        build(item, opt.spp, opt.force)
