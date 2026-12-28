"""Repeat the pad-free demonstrations. Export optional 200 Hz replay assets."""

import argparse

import numpy as np
from demo import model, profile, save
from fruit import motion_args, play, specimen
from weighted import OUTPUT, build, contrasts

TASKS = ("weighted", "ball", "apple")


def run(task, usd=False, version=""):
    out = OUTPUT / version
    key = task + "_" + version if version else task
    if task == "weighted":
        r = contrasts()[1]
        m = build()
    else:
        m = specimen(task)
        r, data = play(task, m=m, **motion_args(profile(key) if version else None))
        save(task, r, data, out)
    print(
        task,
        "turns",
        round(r["turns"], 6),
        "settled span (mm)",
        round(r["final_center_span_mm_500ms"], 4),
        "OK" if r["passed"] else "FAIL",
        flush=True,
    )
    if usd:
        from export import export

        export(task, m, out, cache_key=key)
    return r["passed"]


def prepare(task):
    from export import samples

    name, _, version = task.partition("_")
    folder = OUTPUT / version
    m = (
        build()
        if name == "weighted"
        else (model() if name == "flip" else specimen(name))
    )
    with np.load(folder / f"{name}.npz") as data:
        _, frames = samples(task, m, data)
    return frames


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", nargs="?", choices=(*TASKS, "all"), default="all")
    p.add_argument(
        "--usd", action="store_true", help="Also export USD playback for Omniverse"
    )
    group = p.add_mutually_exclusive_group()
    group.add_argument("--five", action="store_true", help="Five-finger apple motion")
    group.add_argument(
        "--simple", action="store_true", help="Repeat with three periodic fingers"
    )
    group.add_argument(
        "--economy",
        action="store_true",
        help="Free finger selection with a mechanical effort penalty",
    )
    opt = p.parse_args()
    if opt.economy and opt.task == "weighted":
        p.error("--economy supports ball and apple")
    if opt.simple and opt.task == "weighted":
        p.error("--simple supports ball and apple")
    if opt.five and opt.task not in ("all", "apple"):
        p.error("--five supports apple")
    version = (
        "economy"
        if opt.economy
        else "five"
        if opt.five
        else ("simple" if opt.simple else "")
    )
    tasks = (
        ("apple",) if opt.five else (TASKS[1:] if opt.simple or opt.economy else TASKS)
    )
    results = [
        run(task, opt.usd, version)
        for task in (tasks if opt.task == "all" else [opt.task])
    ]
    raise SystemExit(0 if all(results) else 1)
