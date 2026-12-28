"""Uncut central pickup with the three exact RGB observations, pinch and toss replays."""

import argparse
from functools import lru_cache

import numpy as np
from chop_camera import project
from chop_model import OUT
from chop_pickup_movie import (
    analysis,
    data,
    frame,
    indentation,
    pair,
    raw,
    render_slow,
    replay,
)
from chop_pickup_vision import ORIGIN
from chop_scan import NAME, WIN
from lab_movie import AMBER, BG, LIGHT, MINT, MUTED, RULE, encode, layout
from PIL import Image
from stage_movie import panel

DETAIL = range(5220, 6321, 10)


def exposure(t, info):
    for j, start in enumerate(
        [0, info["registration"]["time_ms"], info["exposure_ms"]]
    ):
        if start <= t < start + 1210:
            return j
    if (
        "confirmation" in info
        and info["confirmation"]["time_ms"]
        <= t
        < info["confirmation"]["time_ms"] + 1180
    ):
        return 3
    return None


@lru_cache
def optical(j):
    info = data(NAME)[0]
    if j == 3:
        from chop_wrist_movie import binocular

        return binocular(info)
    with np.load(OUT / (NAME + ".npz")) as z:
        base = z["table"] + z["B"] @ [0.010, 0.0, 0.004]

        def uv(points, key, offset):
            return (
                project(
                    base + np.array(points) @ z["B"][:, :2].T * 0.001,
                    z[key + "_R"],
                    z[key + "_org"],
                )
                - offset
            )

        if j == 0:
            pic = z["scan"]
            box = (92, 75, 332, 255)
            x = info["scan"]
            xy = x["center_mm"]
            mark = uv([xy], "scan", [WIN[1].start, WIN[0].start])
            note = "圆筷方向  {:+.2f}°     估计中心距  {:.2f} mm".format(
                x["yaw_deg"], x["spacing_mm"]
            )
        elif j == 1:
            pic = z["rim"]
            box = (-34, 15, 366, 315)
            ref = np.array(info["registration"]["delta_mm_deg"])[:, :2]
            mark = uv(ref + [[1.15, -21.0], [1.15, 21.0]], "rim", ORIGIN)
            cmd = info["registration"]["command_mm_deg"]
            note = f"手腕横移  {cmd[1]:+.2f} mm     转向修正  {cmd[2]:+.2f}°"
        else:
            pic = z["photo"]
            x, y, theta = info["camera"]["left_rgb_estimate_mm_deg"]
            mark = project(z["center"] + np.r_[x, y, 0.0] * 0.001, z["R"], z["org"])[
                None
            ]
            a, b = np.round(mark[0]).astype(int)
            box = (a - 112, b - 84, a + 112, b + 84)
            note = f"方块偏移  ({x:+.1f}, {y:+.1f}) mm     偏转  {theta:+.1f}°"
    out = Image.fromarray(pic).crop(box).resize((796, 597), Image.Resampling.LANCZOS)
    dr, put = layout(out)
    for a, b in (mark - np.array(box[:2])) * 796 / (box[2] - box[0]):
        for sign in [-1, 1]:
            dr.line((a, b + sign * 12, a, b + sign * 26), fill=MINT, width=3)
            dr.line((a + sign * 12, b, a + sign * 26, b), fill=MINT, width=3)
        dr.ellipse((a - 7, b - 7, a + 7, b + 7), outline=MINT, width=2)
    panel(out, 22, 20, 365, 70, r=10)
    put(
        42,
        44,
        f"左眼 RGB   {j + 1:02d} / {4 if NAME == 'raised' else 3:02d}     采样帧",
        23,
        LIGHT,
        "bold",
    )
    panel(out, 22, 517, 774, 575, r=11)
    put(398, 545, note, 25, MINT, "regular", "mm")
    return out


def dual(t):
    j = exposure(t, data(NAME)[0])
    return pair(t, NAME, optical(j) if j is not None else None)


@lru_cache
def tiles():
    with np.load(OUT / (NAME + ".npz")) as z:
        n, m = len(z["grid_x"]) - 1, len(z["grid_y"]) - 1
        # Only the fine cells are drawn, in a plan view with the tips up.
        rows = -z["qpos"][:, 79:].reshape(-1, n, m) * 1000
        return rows[:, -2:0:-1], z["pad_load"]


def sinking(t):
    i = 2 * t
    sheet, finger = tiles()
    main = Image.new("RGB", (1600, 900), BG)
    dr, put = layout(main)
    put(40, 57, "指尖怎样探到圆筷两侧", 38, LIGHT, "bold")
    put(493, 58, "4 倍慢放", 24, MINT, "bold")
    put(1556, 58, f"{t / 1000:.3f} s", 25, MUTED, "mono", "rm")
    patch = frame("edge", t, NAME).resize((1016, 572), Image.Resampling.LANCZOS)
    main.paste(patch, (0, 112))
    # Display the central section of the simulated runner. No reconstruction
    # of contact pressure from the fabric rendering is used.
    grid = sheet[i, :10]
    put(1060, 135, "软垫俯视", 27, LIGHT, "bold")
    put(1558, 135, "颜色越亮，下陷越深", 21, MUTED, "regular", "rm")
    for (r, c), depth in np.ndenumerate(grid):
        k = np.clip(depth / 3.65, 0, 1)
        color = tuple(
            np.round((1 - k) * np.r_[24, 48, 63] + k * np.r_[106, 246, 210]).astype(int)
        )
        x, y = 1070 + 40 * c, 184 + 40 * r
        dr.rounded_rectangle((x, y, x + 37, y + 37), 4, fill=color)
    put(1060, 610, "最大下陷", 23, MUTED)
    put(1555, 610, f"{indentation(NAME)[i]:.2f} mm", 30, MINT, "mono", "rm")
    put(1060, 667, "指尖对软垫总压力", 23, MUTED)
    put(1555, 667, f"{finger[i].sum():.2f} N", 30, LIGHT, "mono", "rm")
    note = "手指压入软垫，先从两侧包住筷身。"
    if t >= 5790:
        note = "四指相向合拢，同时捏住两根圆筷。"
    if t >= 5970:
        note = "手腕提起，垫面回弹，圆筷由手指支撑。"
    put(43, 750, note, 28, LIGHT)
    force = data(NAME)[4][i]
    put(1060, 750, "指筷法向力之和", 23, MUTED)
    put(1555, 750, f"{force.sum():.2f} N", 30, AMBER, "mono", "rm")
    dr.rounded_rectangle((42, 842, 1556, 848), radius=3, fill=RULE)
    dr.rounded_rectangle(
        (42, 842, 45 + (t - DETAIL.start) * 1510 / (DETAIL.stop - DETAIL.start), 848),
        radius=3,
        fill=MINT,
    )
    return main


def render_all(spp, force, details):
    from chop_render import prepare
    from stage_render import render

    info = data(NAME)[0]
    first = int(info["sorting"]["duration_ms"])
    ticks = range(0, round(info["duration_ms"]), 40)
    if not details:
        key, _ = prepare("raised" if NAME == "raised" else "serve", NAME)
        render(key, ticks, spp=spp, force=force)
    extras = [t for t in ticks if exposure(t, info) is None]
    turn = (
        info["exposure_ms"] - info["phases"]["turn"]["duration_ms"]
        if NAME == "raised"
        else info["duration_ms"]
    )
    for view, indices in (
        ("edge", sorted(set(DETAIL) | {t for t in extras if t < first + 1400})),
        ("shelf", [t for t in extras if first + 1400 <= t < first + 3540]),
        ("grasp", [t for t in extras if first + 3540 <= t < turn]),
        ("thumb", [t for t in extras if t >= turn]),
    ):
        if not indices:
            continue
        key, _ = prepare(view, NAME)
        render(key, indices, spp=spp, force=force)
    render_slow(spp, force, NAME)


def story():
    target = OUT / ("wrist_control.mp4" if NAME == "raised" else "table_center.mp4")
    end = round(data(NAME)[0]["duration_ms"])
    with encode(target, fps=25) as send:
        for t in range(0, end, 40):
            send(dual(t))
        for t in DETAIL:
            send(sinking(t))
        for t in replay(NAME):
            send(analysis(t, NAME))
        if NAME == "raised":
            from chop_wrist_movie import comparison

            send(comparison(), 110)
    if NAME == "raised":
        dual(17640).save(target.with_suffix(".png"))
        return
    dual(6200).save(target.with_suffix(".png"))
    sinking(5860).save(OUT / "indentation.png")
    dual(480).save(OUT / "first_view.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--render", action="store_true")
    g.add_argument("--details", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--spp", type=int, default=32)
    p.add_argument("--raised", action="store_true")
    args = p.parse_args()
    if args.raised:
        from chop_wrist import NAME
    if args.render or args.details:
        render_all(args.spp, args.force, args.details)
    if not args.details:
        raw(NAME)
    story()
