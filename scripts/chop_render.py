"""Render the exact poses from the T800 chopstick scene."""

import argparse

import numpy as np
from chop_model import OUT, ROOT, model
from chop_views import PROFILES, VIEWS
from export import samples
from stage_render import render


def prepare(view, profile="standard"):
    key = f"t800_{profile}_{view}"
    with np.load(
        OUT / ("pick.npz" if profile == "standard" else profile + ".npz")
    ) as z:
        if "grid_x" in z:
            from chop_mat_model import PaddedBench

            m = PaddedBench.replay(z).m
        else:
            m = model(True, False, table=z["table"], target=z["center"])
        step = round(0.001 / float(z["dt"]))
        q = z["qpos"][::step]
    samples(key, m, {"qpos": q})
    (ROOT / ".cache/t800").mkdir(exist_ok=True, parents=True)
    return key, len(q) - 1


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("views", nargs="+", choices=list(VIEWS))
    p.add_argument("--spp", type=int, default=26)
    p.add_argument("--force", action="store_true")
    group = p.add_mutually_exclusive_group()
    for name in PROFILES[1:]:
        group.add_argument(
            "--" + name,
            action="store_const",
            dest="profile",
            const=name,
            default="standard",
        )
    p.add_argument("--times", nargs="+", type=int)
    args = p.parse_args()
    for v in args.views:
        key, ms = prepare(v, args.profile)
        times = (
            np.arange(0, ms, 20 if v == "macro" else 40)
            if args.times is None
            else args.times
        )
        if args.times is None and args.profile in ("translate", "align"):
            from chop_turn import stamps

            times = stamps()
        if args.times is None and args.profile in ("slip", "steady"):
            from chop_slip import stamps

            times = stamps()
        assert min(times) >= 0 and max(times) <= ms
        render(key, times, spp=args.spp, force=args.force)
