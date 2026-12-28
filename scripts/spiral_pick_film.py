"""First two calibrated T800 desk runs. No restaging, retiming or re-grasp edits."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from desk_film import (
    AQUA,
    BG,
    INK,
    LINE,
    SUB,
    Cameras,
    Clip,
    episode_row,
    grip_note,
    text,
)
from hand_audit import initialize
from hand_film import Movie
from pen_protocol import checksum, dump
from pick_device import Audit
from PIL import Image, ImageDraw
from spiral_desk import CHECK, audit_fingerprint, units, world
from spiral_drive import equipped
from spiral_film import REPORT
from spiral_spin import OUT, tag


def verify(folder, case):
    mode = "calibrated"
    key = tag(case, case["sign"], mode)
    tape = folder / (key + ".npz")
    row = json.loads((folder / (key + ".json")).read_text())
    assert row["case"] == case and row["units"] == units(case) and row["mode"] == mode
    assert checksum(tape) == row["tape"]
    m, d, base = world()
    initialize(m, d, case, base)
    audit = Audit(m)
    audit.start(d)
    with np.load(tape) as z:
        with equipped(m, d, mode, units(case), case["noise"]):
            for u in z["u"]:
                d.ctrl[:] = u
                mj.mj_step(m, d)
                dep, _ = audit.collect_contacts(m, d)
                mj.mj_step(m, d)
                audit.after(m, d, -1.0, dep)
        assert audit_fingerprint(audit) == row["hashes"]
        assert not any(w.number for w in d.warning)
        assert not d.xfrc_applied.any() and not d.qfrc_applied.any()
        error = {}
        for field in CHECK:
            a, b = z[field], np.asarray(getattr(audit, field))
            np.testing.assert_array_equal(a, b)
            error[field] = float(np.max(np.abs(a.astype(float) - b)))
    return tape, row, {"max_error": error, "sha256": row["tape"]}


def compose(clips, cameras, t, end):
    image = Image.new("RGB", (1920, 1080), BG)
    d = ImageDraw.Draw(image)
    text(
        image,
        40,
        34,
        "ASTRA HAND   /   T800   /   WAVE 01    ×    2",
        21,
        AQUA,
        mono=True,
    )
    text(image, 40, 84, "双手卷簧补偿    /    自主取笔", 41, INK, bold=True)
    text(
        image,
        730,
        36,
        "14 g    ·    外观相同    ·    重心反向    ·    桌面初始位置与朝向相同",
        23,
        SUB,
    )
    text(image, 730, 85, "从桌面拿起，双手交接，转五圈并停稳", 27, INK, bold=True)
    text(
        image,
        1878,
        36,
        "结束定格" if t == end else "1× 原速    ·    连续仿真",
        22,
        AQUA,
        right=True,
    )
    text(
        image,
        1878,
        84,
        f"{t * 0.001:06.3f} / {end * 0.001:06.3f} s",
        27,
        INK,
        right=True,
        mono=True,
    )
    for j, y in enumerate((133, 539)):
        episode_row(image, y, clips[j], t, j, cameras)
    d.line((40, 951, 1880, 951), LINE, 5)
    d.line((40, 951, 40 + 1840 * t / end, 951), AQUA, 5)
    for e in [clips[0].give, *clips[0].spins]:
        x = 40 + round(1840 * e["t"] / end)
        d.line((x, 944, x, 958), INK, 2)
    text(image, 40, 993, grip_note(clips, t, t == end), 24, INK, bold=True)
    text(
        image,
        40,
        1040,
        "左侧整机与特写为回放机位    /    右侧为控制输入和独立评分    /    各关节使用本轴标定",
        21,
        SUB,
    )
    text(
        image,
        1878,
        1040,
        "物理步长 0.5 ms    /    伺服补偿 500 Hz",
        21,
        SUB,
        right=True,
    )
    return image


def run(o):
    plan = json.loads((o.folder / "protocol.json").read_text())
    cases = plan["cases"][:2]
    assert [c["sign"] for c in cases] == [-1, 1]
    assert all(c["pair"] == 0 and c["group"] == "opposite" for c in cases)
    assert cases[0] | {"sign": 1, "z": [14.0, 14.0, 0.7]} == cases[1]
    records = [verify(o.folder / "trials", c) for c in cases]
    o.out.mkdir(exist_ok=True, parents=True)
    cameras = Cameras(False)
    try:
        clips = [
            Clip(path, row, audit, cameras, plan["delta"][0])
            for path, row, audit in records
        ]
        np.testing.assert_array_equal(clips[0].q[0], clips[1].q[0])
        end = max(c.end for c in clips)
        if o.preview:
            for stamp in (2400, 6400, 9380, end):
                compose(clips, cameras, stamp, end).resize((960, 540)).save(
                    o.out / f"desk_{stamp}.png"
                )
            return
        times = [*range(0, end, 20), end]
        movie = Movie(o.out / "desk.mp4")
        for t in times:
            im = compose(clips, cameras, t, end)
            if t in (6400, 9380, end):
                im.save(o.out / f"desk_{t}.jpg", quality=94)
            movie.add(im, 150 if t == end else 1)
            if t % 1000 == 0:
                print(t, end, flush=True)
        movie.close()
        dump(
            o.out / "desk_film.json",
            {
                "pair": 0,
                "group": "opposite",
                "mode": "calibrated",
                "source_ms": times,
                "last_frame_repeats": 150,
                "sources": [
                    dict(audit, archive=path.name, confirmed=row["confirmed_success"])
                    for path, row, audit in records
                ],
            },
        )
    finally:
        cameras.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=OUT / "desk")
    p.add_argument("--out", type=Path, default=REPORT)
    p.add_argument("--preview", action="store_true")
    run(p.parse_args())
