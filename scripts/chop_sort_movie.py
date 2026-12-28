"""Uncut side-by-side replay, followed by a 1 kHz close-up of the toss."""

import argparse

from chop_model import OUT
from chop_pickup_movie import (
    analysis,
    data,
    pair,
    raw,
    render_slow,
    replay,
)
from chop_sort import NAME
from lab_movie import encode


def render_all(spp, force, details):
    from chop_render import prepare
    from stage_render import render

    info = data(NAME)[0]
    first = int(info["sorting"]["duration_ms"])
    ticks = range(0, round(info["duration_ms"]), 40)
    if not details:
        key, _ = prepare("serve", NAME)
        render(key, ticks, spp=spp, force=force)
    for view, indices in (
        ("edge", [t for t in ticks if t < first + 1400]),
        ("shelf", [t for t in ticks if first + 1400 <= t < first + 3540]),
        ("grasp", [t for t in ticks if first + 3540 <= t]),
    ):
        key, _ = prepare(view, NAME)
        render(key, indices, spp=spp, force=force)
    render_slow(spp, force, NAME)


def story():
    target = OUT / "from_table.mp4"
    end = round(data(NAME)[0]["duration_ms"])
    with encode(target, fps=25) as send:
        for t in range(0, end, 40):
            send(pair(t, NAME))
        for t in replay(NAME):
            send(analysis(t, NAME))
    pair(5160, NAME).save(target.with_suffix(".png"))
    pair(1880, NAME).save(OUT / "separate.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--render", action="store_true")
    g.add_argument("--details", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--spp", type=int, default=32)
    args = p.parse_args()
    if args.render or args.details:
        render_all(args.spp, args.force, args.details)
    if not args.details:
        raw(NAME)
    story()
