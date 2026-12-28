"""Five physical tosses without re-placement. Single-rollout and matched-seed views."""

import argparse
import json

import numpy as np
from hand_film import (
    AMBER,
    BLUE,
    LINE,
    MUTED,
    RED,
    TEAL,
    TEXT,
    Movie,
    Studio,
    footer,
    label,
    page,
    panel,
)
from pen_judge import digest
from pen_lab import BASE, axis
from pen_protocol import checksum, dump
from PIL import ImageDraw
from toss_film import COLS, WIDTH
from toss_policy import LEN, PRE

TITLES = ("仅看本次起手", "记住首次起点")
SERIES = ("series", "anchor")
COLORS = (AMBER, TEAL)


def record(folder, sign):
    root = BASE / folder / "adaptive"
    name = f"opposite_0_{sign:+}.npz"
    sample = dict(np.load(root / name))
    rows = json.loads((root / "result.json").read_text())["records"]
    row = next(
        r
        for r in rows
        if r["group"] == "opposite" and r["pair"] == 0 and r["sign"] == sign
    )
    assert row["action_hash"] == digest(sample["commands"])
    q = sample["qpos"]
    metrics = json.loads((root.parent / "metrics.json").read_text())["adaptive"]["all"]
    return {
        "path": str((root / name).relative_to(BASE)),
        "checksum": checksum(root / name),
        "q": q,
        "height": q[:, 22] * 1e3 + row["z"][1] * axis(q[:, 25:29])[:, 0],
        "free": sample["free"],
        "shots": row["throws"],
        "median": metrics["distance_mm_p50"][-1],
        "p90": metrics["distance_mm_p90"][-1],
        "total": metrics["count"],
        "stable": metrics["home_consecutive"][-1],
    }


def drawtrace(im, x, k, t, info, tint):
    """Height since first launch, shaded flight intervals, per-cycle signed-off distance."""
    d = ImageDraw.Draw(im)
    l = x + 30
    w = (WIDTH - 60) / 5
    y = 859
    z = info["height"][PRE:]
    n = len(z) - 1

    def point(ms):
        return (round(l + w * (ms / LEN)), round(y - 4.5 * (z[ms] - z[0])))

    for i, b in enumerate(info["shots"]):
        a = i * LEN
        dx = l + i * w
        d.rectangle(
            [point(a + b["start_ms"])[0], y - 95, point(a + b["end_ms"])[0], y + 25],
            fill="#203842",
        )
        d.line([dx, y - 98, dx, y + 26], LINE, width=2)
        label(
            im,
            (dx + w * 0.5, 928),
            f"{b['distance_mm']:.1f} mm" if t >= a + LEN else f"第 {i + 1} 次",
            23,
            (tint if b["home"] else RED) if t >= a + LEN else MUTED,
            anchor="mm",
        )
    d.line([l, y, l + w * 5, y], LINE, 2)
    current = int(np.clip(t, 0, n))
    if current:
        d.line(
            [point(i) for i in range(0, current + 1, 2)],
            fill=tint,
            width=3,
            joint="curve",
        )
    a, b = point(current)
    d.ellipse([a - 6, b - 6, a + 6, b + 6], fill=BLUE)
    label(im, (l, 732), "质心高度变化", 22, MUTED)
    label(
        im,
        (l + w * 5, 732),
        "下方标注每次接稳后相对首次起点的距离",
        21,
        MUTED,
        anchor="rm",
    )


def frame(studio, runs, t, sign, speed=1, results=False):
    k = max(0, min(t // LEN, 4))
    side = "蓝端" if sign < 0 else "黄端"
    rate = f"1/{speed} 慢放" if speed > 1 else "原速"
    note = f"配重靠{side}    /    {rate}    /    {t / 1000:5.2f} s"
    if results:
        note = "同一组 288 次放笔    /    每次连抛 5 次"
    im = page("连续五次抛接，笔会越接越偏吗", "REPEATED CATCH", note, 4)
    for i, (info, x, tint) in enumerate(zip(runs, COLS, COLORS, strict=True)):
        panel(im, (x, 157), WIDTH, 818)
        label(im, (x + 26, 199), TITLES[i], 31, tint, "Bold")
        b = info["shots"][k]
        sub = t - k * LEN
        if results:
            status = f"五次均回到起点附近   {info['stable']} / {info['total']}"
        else:
            state = (
                "准备"
                if t < 0
                else "完成"
                if t >= 5 * LEN
                else "上抛"
                if sub < b["start_ms"]
                else "腾空"
                if sub <= b["end_ms"]
                else "再接触"
                if sub < 295
                else "稳定"
            )
            status = f"{k + 1} / 5     {state}"
        label(im, (x + WIDTH - 28, 199), status, 26, TEXT, anchor="rm")
        im.paste(studio.frame(info["q"][PRE + t]), (x + 6, 236))
        drawtrace(im, x, k, t, info, tint)
        if results:
            d = ImageDraw.Draw(im)
            d.rounded_rectangle(
                [x + 33, 259, x + WIDTH - 33, 334],
                12,
                fill="#101e29",
                outline=LINE,
                width=2,
            )
            label(im, (x + 60, 294), "第 5 次偏移", 24, MUTED)
            label(
                im,
                (x + WIDTH - 53, 294),
                f"中位数  {info['median']:.2f} mm      P90  {info['p90']:.2f} mm",
                26,
                tint,
                anchor="rm",
            )
    footer(
        im,
        (
            "合格要求每次腾空并接稳，笔身中点距首次起点小于 12 mm，轴向误差小于 12°。下图为本次样本。"
            if results
            else "手腕固定。一次放笔后连续抛接，全程没有复位。阴影为无接触期，质心高度只用于回放。"
        ),
        "单目 25 Hz   /   14 g",
    )
    return im


def build(still):
    studio = Studio(WIDTH - 12, 466).view(
        eye=(0.26, -0.26, 0.93),
        up=(1, 0, 0),
        aim=(0.026, 0, 0.11),
        span=0.146,
        distance=0.52,
    )
    video = None if still else Movie(BASE / "repeat.mp4")
    sources = []
    try:
        for sign in (-1, 1):
            runs = [record(base, sign) for base in SERIES]
            assert np.array_equal(runs[0]["q"][: PRE + 1], runs[1]["q"][: PRE + 1])
            sources.extend([{k: r[k] for k in ("path", "checksum")} for r in runs])

            def show(t, speed=1, results=False, runs=runs, sign=sign):
                return frame(studio, runs, t, sign, speed, results)

            if sign < 0:
                show(4 * LEN + 88, 10).save(BASE / "repeat.png")
                show(5 * LEN, 1, True).save(BASE / "repeat_result.png")
            if still:
                break
            video.add(show(-PRE), 40)
            for t in range(-PRE, 5 * LEN, 20):
                video.add(show(t))
            video.add(show(5 * LEN), 38)
            for t in range(4 * LEN, 4 * LEN + 282, 2):
                video.add(show(t, 10))
            for t in range(4 * LEN + 300, 5 * LEN, 20):
                video.add(show(t))
            video.add(show(5 * LEN, 1, True), 121)
    finally:
        studio.close()
    if video is not None:
        video.close()
        dump(
            BASE / "repeat_source.json",
            {
                "recordings": sources,
                "render": "Original speed, then fifth throw in slow motion. Same trajectory.",
            },
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--still", action="store_true")
    build(p.parse_args().still)
