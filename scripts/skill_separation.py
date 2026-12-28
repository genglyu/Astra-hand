"""Compare the first two trials of each fresh cohort at the last release check."""

import argparse
import json
from pathlib import Path

import numpy as np
from dual_pass import aperture
from dual_vision import observe
from lab_movie import AMBER, BG, MINT, MUTED, PANEL, RULE
from movie import LIGHT, font
from PIL import Image, ImageDraw
from skill_cycles import FOLLOW_SEED, title
from skill_drive import Frame
from skill_entry import sha
from skill_receive import kinematic
from skill_return import unpack
from skill_world import OUT
from wrist_profile import DIAMETER
from wrist_review import pair

CASES = ("random_coin_00", "random_coin_01", "slippery_coin_00", "slippery_coin_01")
SHOTS = (290, 370)
STOP = 410
BLUE = "#84baf1"


def measure(root, case):
    """Regenerate both readings from the robot and the actual camera packets."""
    source = root / case
    r = json.loads(source.with_suffix(".json").read_text())
    stamps = r["times_ms"]
    start = stamps["demo_open"]
    logged = [f for f in r["policy"]["demo"] if f["stage"] == "demo_open"]
    with np.load(source.with_suffix(".npz")) as z:
        n = round(0.001 / float(z["dt"]))
        f, q, rgb = z["force"], z["qpos"], z["rgb"]
        assert n == 8 and sha(q) == r["score"]["state_sha256"]
        assert sha(rgb) == r["score"]["camera_sha256"]
        times = z["camera_ms"].tolist()
    views = []
    for shot, event in zip(SHOTS, logged, strict=True):
        stamp = start + shot
        frame = Frame(stamp, q[stamp * n, :73], rgb[times.index(stamp)])
        view = unpack(frame)["left"]
        views.append(view)
        assert observe(view, "left") == event["reading"]["left"]
        assert aperture(kinematic(), frame.q, "left") == event["gap_mm"]
        assert stamp == event["ms"] and event["used_ms"] == start + STOP
    assert not np.array_equal(*views)
    trace = f[start * n : (start + STOP) * n]
    left = trace[:, 5:7].min(1)
    right = trace[:, 1:3].max(1)
    # The minimum left load and maximum right load bound every 125 μs step.
    item = {
        "case": case,
        "start_ms": start,
        "force_sha256": sha(f),
        "second_left_rgb_sha256": sha(views[1]),
        "camera_sha256": r["score"]["camera_sha256"],
        "min_left_n": left.reshape(STOP, n).min(1).round(6).tolist(),
        "max_right_n": right.reshape(STOP, n).max(1).round(6).tolist(),
        "last_right_ms": float(np.flatnonzero(right > 0)[-1] / n),
        "gap_mm": [event["gap_mm"] for event in logged],
        "visual": pair(*(e["reading"]["left"] for e in logged), "pinch"),
        "continued": "demo_show" in stamps,
    }
    return item, views[1].copy(), r


def check(items, reports):
    """Cross-check the chart against the independently replayed physical records."""
    for case, item, report in zip(CASES, items, reports, strict=True):
        audit = report.get("audit")
        if audit:
            assert audit["reconstructed"]["force"] == item["force_sha256"]
        r = report["report"]
        s, t = r["score"], r["times_ms"]
        assert case == item["case"] and t["demo_open"] == item["start_ms"]
        assert s["camera_sha256"] == item["camera_sha256"]
        rows = [e for e in r["policy"]["demo"] if e["stage"] == "demo_open"]
        assert [e["gap_mm"] for e in rows] == item["gap_mm"]
        assert [e["ms"] - t["demo_open"] for e in rows] == list(SHOTS)
        assert pair(*(e["reading"]["left"] for e in rows), "pinch") == item["visual"]
        width_ok = all(abs(g - DIAMETER) < 0.25 for g in item["gap_mm"])
        assert item["continued"] == ("demo_show" in t) == (item["visual"] and width_ok)
        if item["continued"]:
            assert t["demo_show"] == t["demo_open"] + STOP
        else:
            assert t["end"] == t["demo_open"] + STOP
            assert s["failures"] == [
                "demo_open_gap" if item["visual"] else "demo_open_rgb"
            ]
        right = np.array(item["max_right_n"])
        left = np.array(item["min_left_n"])
        assert left.shape == right.shape == (STOP,)
        assert int(item["last_right_ms"]) == np.flatnonzero(right > 0)[-1]
        assert left.min() > 0.05 and right[SHOTS[0] :].max() == 0
        assert max(left.max(), right.max()) <= 0.65
        assert left[330:].min() + 5.1e-7 >= s["left_min_n"] and s["right_max_n"] == 0
        if not item["continued"]:
            assert abs(left[330:].min() - s["left_min_n"]) < 5.1e-7
        print(
            case,
            "left min",
            left.min(),
            "last right",
            item["last_right_ms"],
            s["failures"],
        )


def draw(items, photos, path):
    image = Image.new("RGB", (3360, 2200), BG)
    brush = ImageDraw.Draw(image)

    def put(x, y, label, size=21, ink=LIGHT, face="regular", anchor="lm"):
        brush.text(
            (2 * x, 2 * y), label, font=font(2 * size, face), fill=ink, anchor=anchor
        )

    def line(points, ink=RULE, width=1):
        brush.line(
            [(round(2 * x), round(2 * y)) for x, y in points],
            fill=ink,
            width=round(2 * width),
            joint="curve",
        )

    put(42, 49, "第三次交接时，左手为什么停下", 38, face="bold")
    put(
        1638,
        52,
        f"独立试验前两组  /  seed {FOLLOW_SEED}  /  125 μs",
        21,
        MUTED,
        anchor="rm",
    )
    put(
        42,
        108,
        "右手开始松开后的 410 ms。控制器同时检查左腕图像和关节读数，只有两项都通过才会把币带走。",
        22,
    )
    put(42, 177, "初态", 20, MUTED)
    put(206, 177, "左腕画面  /  +370 ms", 20, MUTED)
    put(552, 177, "法向力  /  N", 20, MUTED)
    for x, ink, title_ in ((763, MINT, "左手两指最小"), (954, BLUE, "右手两指最大")):
        line([(x - 40, 177), (x - 10, 177)], ink, 3)
        put(x, 177, title_, 18, ink)
    put(1164, 177, "两次指距  /  mm", 20, MUTED)
    put(1415, 177, "松开后复核", 20, MUTED)
    for i, (item, photo) in enumerate(zip(items, photos, strict=True)):
        top = 218 + i * 189
        line([(42, top - 13), (1638, top - 13)])
        tag = ("常规", "低抓力")[i // 2]
        put(42, top + 47, tag, 23, face="bold")
        put(42, top + 93, f"第 {i % 2} 组", 21, MUTED)
        # Same crop for all four input frames. No chart graphics touch the RGB.
        crop = Image.fromarray(photo).crop((34, 124, 322, 286))
        image.paste(crop.resize((576, 324), Image.Resampling.LANCZOS), (412, 2 * top))

        def y(v, t=top):
            return t + 129 - 185 * v

        def x(v):
            return 572 + 1.24 * v

        brush.rectangle((2 * x(0), 2 * y(0.65), 2 * x(STOP), 2 * y(0)), fill=PANEL)
        for tick in (0, 0.3, 0.6):
            line([(x(0), y(tick)), (x(STOP), y(tick))])
            put(558, y(tick), f"{tick:.1f}", 16, MUTED, "mono", "rm")
        for ms in (0, 100, 200, *SHOTS):
            line([(x(ms), y(0.65)), (x(ms), y(0))], MUTED if ms in SHOTS else RULE)
            put(
                x(ms),
                top + 151,
                str(ms),
                16,
                LIGHT if ms in SHOTS else MUTED,
                "mono",
                "mm",
            )
        put(x(STOP) + 20, top + 151, "ms", 16, MUTED, "mono", "mm")
        for channel, ink in (("max_right_n", BLUE), ("min_left_n", MINT)):
            line([(x(k + 0.5), y(v)) for k, v in enumerate(item[channel])], ink, 2.5)
        for j, (ms, gap) in enumerate(zip(SHOTS, item["gap_mm"], strict=True)):
            ink = LIGHT if abs(gap - DIAMETER) < 0.25 else AMBER
            put(1164, top + 42 + 56 * j, f"+{ms}", 17, MUTED, "mono")
            put(1236, top + 42 + 56 * j, f"{gap:.3f}", 25, ink, "mono")
        ok = item["continued"]
        result = "左手带走" if ok else "指距不足" if item["visual"] else "图像未通过"
        put(1415, top + 46, result, 25, MINT if ok else AMBER, "bold")
        put(1415, top + 99, "进入下一段" if ok else "停止后续动作", 19, MUTED)
    line([(42, 961), (1638, 961)])
    put(
        42,
        1004,
        "灰线标出两次曝光。两次指距均须在 27.75–28.25 mm 内。接触力取每毫秒内 8 个积分步的极值，仅用于事后复核。",
        20,
    )
    put(
        42,
        1056,
        "相机画面统一裁取同一区域。两次拒绝均发生在发出松开指令后 410 ms，主试验在这里停止。",
        19,
        MUTED,
    )
    image.resize((1680, 1100), Image.Resampling.LANCZOS).save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=OUT / title(False, True, False, "brake", True)
    )
    parser.add_argument("--out", type=Path, default=OUT / "film/separation.png")
    args = parser.parse_args()
    rows, images, reports = zip(
        *(measure(args.source, case) for case in CASES), strict=True
    )
    check(rows, [{"report": r} for r in reports])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(
        json.dumps(rows, separators=(",", ":"), allow_nan=False) + "\n"
    )
    draw(rows, images, args.out)


if __name__ == "__main__":
    main()
