"""Plot every paired return and every stage of the separate three-transfer cohort."""

import argparse
from dataclasses import asdict
from pathlib import Path

from lab_movie import AMBER, BG, MINT, MUTED, RULE
from movie import LIGHT, font
from PIL import Image, ImageDraw
from skill_coins import conditions
from skill_cycles import COUNT, FOLLOW_SEED, SEED, check, compare
from skill_world import OUT

PAIRED = (
    ("原回传", {}),
    ("单目重试", {"refine": True}),
    ("切换持币预载", {"balance": True}),
    ("双腕联合重试", {"fusion": True}),
    ("联合重试与转腕", {"fusion": True, "orient": True}),
)
STAGES = ("右手取币", "交给左手", "回到右手起姿", "再次交给左手")
COLORS = (MINT, "#82afd7", AMBER, "#405569")


def states(row):
    """A stop is attributed once, even if later motion ran before offline scoring."""
    flags = [row["pickup_passed"], row["handoff_passed"]]
    drops = [False, row["right_released"], row["left_released"]]
    if "third" in row:
        flags.append(row["third"]["start_passed"])
        drops.append(row["third"]["released"])
    flags.append(row["score"]["passed"])
    result = []
    for i, (ok, released) in enumerate(zip(flags, drops, strict=True)):
        if not all(flags[:i]):
            assert not ok
            result.append(3)
        elif ok:
            result.append(0)
        else:
            result.append(2 if released else 1)
    return result


def groups(root):
    paired = [check(root, **kw) for _, kw in PAIRED]
    fresh = check(root, follow="brake", fusion=True, orient=True)
    for batch, seed in ((paired[0], SEED), (fresh, FOLLOW_SEED)):
        assert len(batch) == 32
        assert [(r["id"], r["sample"]) for r in batch] == [
            (key, asdict(sample)) for key, sample in conditions(seed, COUNT)
        ]
    assert not any(f["sample"] == s["sample"] for f in fresh for s in paired[0])
    for previous, current in zip((0, 0, 0, 3), range(1, 5), strict=True):
        compare(paired[previous], paired[current])
    a = [
        (name, [states(r)[2] for r in rows])
        for (name, _), rows in zip(PAIRED, paired, strict=True)
    ]
    b = [(name, [states(r)[i] for r in fresh]) for i, name in enumerate(STAGES)]
    return a, b


def draw_table(sets, dest):
    im = Image.new("RGB", (3360, 2180), BG)
    draw = ImageDraw.Draw(im)

    def put(x, y, text, size=21, c=LIGHT, face="regular", anchor="lm"):
        draw.text(
            (2 * x, 2 * y), text, font=font(2 * size, face), fill=c, anchor=anchor
        )

    def line(points, c=RULE, width=1):
        draw.line(
            [(2 * x, 2 * y) for x, y in points], fill=c, width=2 * width, joint="curve"
        )

    def state(x, y, n):
        draw.rounded_rectangle(
            (2 * x - 29, 2 * y - 29, 2 * x + 29, 2 * y + 29), radius=8, fill=COLORS[n]
        )
        if n == 0:
            line([(x - 8, y), (x - 2, y + 6), (x + 8, y - 6)], BG, 3)
        elif n == 1:
            draw.ellipse(
                (2 * x - 12, 2 * y - 12, 2 * x + 12, 2 * y + 12), outline=BG, width=5
            )
        elif n == 2:
            line([(x - 6, y - 6), (x + 6, y + 6)], BG, 3)
            line([(x - 6, y + 6), (x + 6, y - 6)], BG, 3)
        else:
            line([(x - 6, y), (x + 6, y)], MUTED, 2)

    put(44, 51, "从桌面取币到第三次交接", 40, face="bold")
    put(
        1636, 53, "T800 PRO    /    2 × WAVE 01    /    125 μs", 22, MUTED, "mono", "rm"
    )
    for x, (n, name) in zip(
        (59, 303, 649, 1119),
        enumerate(
            ("通过", "本段停止，未交出", "本段松手后仍未通过", "前一阶段已经失败")
        ),
        strict=True,
    ):
        state(x, 118, n)
        put(x + 30, 118, name, 22)
    for idx, rows in enumerate(sets):
        top = (196, 636)[idx]
        title = ("双向交接的配对对照", "新初态连续交接")[idx]
        hint = (
            "每列为同一初态下的五次独立运行，均统计到右手起姿",
            "每列为一条连续轨迹，按阶段显示累计通过数",
        )[idx]
        put(44, top, title, 29, face="bold")
        put(376, top + 3, hint, 20, MUTED)
        put(1636, top + 3, f"seed  {(SEED, FOLLOW_SEED)[idx]}", 19, MUTED, "mono", "rm")
        for j, name in enumerate(("常规", "低抓力")):
            x = (274, 990)[j]
            put(x - 12, top + 59, name, 22, face="bold")
            put(x + 632, top + 59, "通过", 20, MUTED, anchor="mm")
            for k in range(16):
                put(x + 36 * k, top + 104, f"{k:02d}", 17, MUTED, "mono", "mm")
            for i, (label, all_states) in enumerate(rows):
                y = top + 149 + 49 * i
                if not j:
                    put(
                        44,
                        y,
                        label,
                        22,
                        face="bold" if i == len(rows) - 1 else "regular",
                    )
                subset = all_states[j * 16 : (j + 1) * 16]
                for k, n in enumerate(subset):
                    state(x + 36 * k, y, n)
                put(
                    x + 632,
                    y,
                    f"{subset.count(0):2d}/16",
                    24,
                    MINT if i == len(rows) - 1 else LIGHT,
                    "mono",
                    "mm",
                )
    line([(44, 585), (1636, 585)])
    put(
        44,
        1037,
        "两批各 32 个独立初态，编号仅在各批内对应。每个阶段的分母包括提前停止和事后判定失败的样本。",
        20,
        MUTED,
    )
    dest.parent.mkdir(exist_ok=True, parents=True)
    im.resize((1680, 1090), Image.Resampling.LANCZOS).save(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", type=Path, default=Path("reports/skills"))
    p.add_argument("--out", type=Path, default=OUT / "film/outcomes.png")
    args = p.parse_args()
    draw_table(groups(args.report), args.out)
