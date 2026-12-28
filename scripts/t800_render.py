"""Render rigid link transforms recorded in one full forward simulation."""

import argparse

import numpy as np
from export import samples
from stage_render import render
from t800_model import CACHE, OUT, TASKS, build


def prepare(task, key, src=None):
    m = build(task, False, dual=False)
    with np.load(src or OUT / f"{task}.npz") as z:
        step = round(0.001 / float(z["dt"]))
        q = z["qpos"][::step]
    samples(key, m, {"qpos": q})
    return len(q) - 1


def times(task, view, length):
    if view == "body":
        return [0]
    if view == "wide":
        return np.arange(0, length, 40)
    if task == "poker":
        return np.union1d(np.arange(0, length + 1, 40), np.arange(160, 820, 5))
    if task == "toss":
        return np.union1d(np.arange(0, length, 40), np.arange(100, 780, 5))
    return np.arange(0, length, 20 if task == "walk" else 40)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=TASKS[1:])
    ap.add_argument(
        "--views",
        nargs="+",
        choices=["wide", "close", "body", "rear"],
    )
    ap.add_argument("--spp", type=int, default=16)
    ap.add_argument("--times", nargs="+", type=int)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--test", action="store_true")
    opt = ap.parse_args()
    default_views = (
        ["wide", "close", "rear"] if opt.task == "poker" else ["wide", "close"]
    )
    for view in opt.views or default_views:
        key = f"t800_{opt.task}_{view}"
        src = CACHE / (opt.task + "_good.npz") if opt.test else None
        length = prepare(opt.task, key, src)
        ticks = opt.times if opt.times else times(opt.task, view, length)
        assert min(ticks) >= 0 and max(ticks) <= length
        render(key, ticks, spp=opt.spp, force=opt.force)
