"""Check concealment for a moving eye, including positions between samples."""

import argparse
import json
from pathlib import Path

import numpy as np
from lab_movie import BG, LIGHT, MINT, MUTED, PANEL, RULE, layout
from PIL import Image
from poker_play import CONTROL, OUT, TARGET, coverage, occlusion, play, read
from poker_robust import CACHE
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation


def basis(a):
    focus = (a["c"] + a["R"] @ TARGET) * 0.001
    ez = a["eye"] - focus
    ez = ez / np.linalg.norm(ez)
    ex = np.cross(a["R"][:, 1], ez)
    ex /= np.linalg.norm(ex)
    ey = np.cross(ez, ex)
    return np.vstack([ex, ey, ez])


def corners(a, half):
    signs = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])
    return a["eye"] + 0.001 * half * (signs @ basis(a)[:2])


def window(a, q, limit=240):
    # In the shown card's frame all eye points are in front and the old box
    # is behind. For a given rear vertex the projection of an eye rectangle
    # is a convex quadrilateral. Projection of the rear box is also convex.
    # Checking all 4 x 8 vertex pairs therefore covers the full eye square.
    n = Rotation.from_quat(q[:, 32:36], scalar_first=True).as_matrix()[:, :, 2]

    def check(half):
        eyes = corners(a, half)
        front = (n[None] * (eyes[:, None] - q[None, :, 29:32])).sum(-1) * 1000.0
        edge, depth = occlusion(q[None], eyes[:, None], a["size"])
        score = np.minimum(np.minimum(edge, depth), front - a["size"][2] * 0.5)
        row, t = np.unravel_index(score.argmin(), score.shape)
        return float(score.min()), int(row), int(t)

    lo, hi = 0, limit + 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if check(mid)[0] > 0:
            lo = mid
        else:
            hi = mid
    gap, row, tick = check(lo)
    return lo, gap, row, tick, check(hi)[0]


def grid(a, q, axis):
    positions = np.stack(np.meshgrid(axis, axis), -1).reshape(-1, 2)
    eyes = a["eye"] + 0.001 * positions @ basis(a)[:2]
    margin = []
    for j in range(0, len(eyes), 100):
        edge, behind = occlusion(q[None], eyes[j : j + 100, None], a["size"])
        margin.append(np.minimum(edge, behind).min(1))
    return np.concatenate(margin).reshape(len(axis), len(axis))


def choose(a, q):
    axis = np.arange(-220, 221, 10)
    margin = grid(a, q[::40], axis)
    choices = []
    for i in range(1, len(axis) - 1):
        for j in range(1, len(axis) - 1):
            if margin[i, j] < 0.05:
                continue
            shift = np.array([axis[j], axis[i]])
            step = np.linalg.norm(shift)
            if step > 130:
                continue
            for n in range(1, min(i, j, len(axis) - 1 - i, len(axis) - 1 - j) + 1):
                if (
                    min(margin[i + v * n, j + u * n] for u in (-1, 1) for v in (-1, 1))
                    <= 0.02
                ):
                    break
                choices.append((n * 10.0 - 0.14 * step + margin[i, j] * 0.7, shift))
    if not choices:
        return a
    _, shift = max(choices, key=lambda x: x[0])
    focus = (a["c"] + a["R"] @ TARGET) * 0.001
    axis = a["eye"] + 0.001 * shift @ basis(a)[:2] - focus
    return {**a, "eye": focus + 0.65 * axis / np.linalg.norm(axis)}


def figure(a, q, summary):
    im = Image.new("RGB", (1600, 900), BG)
    dr, put = layout(im)
    radius = summary["halfwidth_mm"]
    put(46, 55, "旧牌藏在什么位置？", 37, LIGHT, "bold")
    put(1555, 57, "SNAP CHANGE    /    WAVE 01", 21, MUTED, "mono", "rm")
    dr.line((46, 105, 1554, 105), fill=RULE, width=2)
    for x in (46, 814):
        dr.rounded_rectangle((x, 143, x + 740, 745), 20, fill=PANEL)
    put(80, 191, "从正面看两张牌的投影", 26, LIGHT, "bold")
    put(80, 238, "按结束时黑桃 7 的平面展开，忽略手指的遮挡", 20, MUTED)
    w, h, t = a["size"]
    ext = [w, h, t + 0.014]
    pts = coverage(q[-1], a["eye"], ext)[2]
    hull = pts[ConvexHull(pts).vertices]
    center = np.array([415, 471])
    zoom = 6.0
    place = lambda p: tuple(np.asarray(p) * [zoom, -zoom] + center)
    dr.rounded_rectangle(
        (*place([-w / 2, h / 2]), *place([w / 2, -h / 2])),
        round(3.6 * zoom),
        fill="#e0e4df",
        outline="#fff5de",
        width=3,
    )
    dr.polygon([place(p) for p in hull], fill="#e86068", outline="#cb3543", width=3)
    put(140, 701, "浅色为新牌，红色为背后旧牌的投影范围", 21, LIGHT)
    put(848, 191, "观众的眼睛可以移到哪里？", 26, LIGHT, "bold")
    put(848, 237, "距参考点 650 mm   /   绿色范围内未露出旧牌", 20, MUTED)
    axis = np.arange(-200, 201, 10)
    m = grid(a, q[::20], axis)
    cx, cy = 1160, 465
    ratio = 0.93
    for i, y in enumerate(axis):
        for j, x in enumerate(axis):
            xy = (round(cx + x * ratio), round(cy - y * ratio))
            color = "#508f89" if m[i, j] > 0 else "#344560"
            dr.rectangle((xy[0] - 4, xy[1] - 4, xy[0] + 4, xy[1] + 4), fill=color)
    for k in [-200, -100, 0, 100, 200]:
        put(cx + k * ratio, 678, str(k), 17, MUTED, "mono", "mm")
        put(948, cy - k * ratio, str(k), 17, MUTED, "mono", "rm")
    r = radius * ratio
    dr.rectangle((cx - r, cy - r, cx + r, cy + r), outline=MINT, width=4)
    dr.ellipse((cx - 5, cy - 5, cx + 5, cy + 5), fill=LIGHT)
    put(1382, 357, "眼位偏移", 20, MUTED)
    put(1382, 400, "单位 mm", 19, MUTED)
    put(1382, 486, "连续方框", 20, MINT, "bold")
    put(1382, 537, f"±{radius} mm", 26, MINT, "mono")
    put(848, 709, "方框内每个位置均检查了整个保持阶段的遮挡关系", 19, LIGHT)
    put(
        49,
        805,
        "650 ms 起逐个物理步检查方框四角与旧牌的八个顶点，时间间隔 0.25 ms。",
        23,
        LIGHT,
    )
    put(
        49,
        850,
        "背景网格每 5 ms、每 10 mm 取样。灰点未通过完整遮挡判据，实际也可能被手指挡住。",
        20,
        MUTED,
    )
    im.save(OUT / "sight.png")


def main(path, adjust):
    a = read(path)
    if adjust:
        r, data = play(a, observe=False)
        if not r["motion_passed"]:
            raise ValueError("Unstable pinch")
    else:
        with np.load(OUT / "poker.npz") as data:
            for k, v in a.items():
                np.testing.assert_array_equal(data[k], v)
            data = {"substep_q": data["substep_q"]}
    start = round(0.65 / float(a["dt"]))
    q = data["substep_q"][start:]
    if adjust:
        a = choose(a, q)
        CACHE.mkdir(exist_ok=True, parents=True)
        np.savez_compressed(CACHE / f"eye_{path.stem}.npz", **a)
    r, gap, corner, tick, out = window(a, q)
    record = {
        "halfwidth_mm": r,
        "minimum_mm": gap,
        "corner": corner,
        "worst_ms": 650.0 + tick * float(a["dt"]) * 1e3,
        "plus_one_mm_margin": out,
        "samples": len(q),
        "interval_ms": float(a["dt"]) * 1e3,
        "start_ms": 650,
        "eye_m": a["eye"].tolist(),
        "corners_m": corners(a, r).tolist(),
    }
    print(json.dumps(record, indent=2))
    if not adjust:
        assert gap > 0 and out <= 0
        (OUT / "sight.json").write_text(json.dumps(record, indent=2) + "\n")
        figure(a, q, record)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--adjust", action="store_true")
    p.add_argument("--path", type=Path, default=CONTROL)
    main(**vars(p.parse_args()))
