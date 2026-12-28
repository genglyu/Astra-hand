"""Dual view of an uninterrupted series. Display real sensor arrivals, including rejects."""

import argparse

import numpy as np
from hand_film import (
    AMBER,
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
from pen_audit import load, read
from pen_crosscheck import Verify
from pen_judge import digest
from pen_lab import BASE
from pen_protocol import checksum, dump
from PIL import Image, ImageDraw
from toss_field import WEIGHT
from toss_hold import LAND_GATES, TIMES, replay
from toss_lab import return_errors
from toss_policy import LEN, PRE, from_image

FOLDER = BASE / "toss_endurance" / "partial"
SOURCE = FOLDER / "opposite_-1.npz"
NAME = "occlusion"


def capture(still):
    data = load(SOURCE)
    net = load(WEIGHT)
    cmd = replay(net, data["rgb"], data["encoders"], delay=True)
    assert np.array_equal(cmd, data["commands"])
    p = np.array([[from_image(a) for a in part] for part in data["rgb"]])
    assert np.array_equal(p, data["pixels"], equal_nan=True)
    ok = np.isfinite(p).all((2, 3))
    q = data["qpos"][PRE:]
    dist, angle = return_errors(q[0], q[LEN::LEN])
    assert len(dist) == 20
    record = read(BASE / "field/partial/rows.json")["records"][0]
    doc = {
        "take": "opposite, pair 0, negative end, uncut 20 launches followed by one slowed replay of the first",
        "driver": checksum(WEIGHT),
        "record": checksum(SOURCE),
        "commands": digest(cmd),
        "sensor_accepted": ok.tolist(),
        "distance_mm": dist.tolist(),
        "angle_deg": angle.tolist(),
    }
    Verify().physics(data, "combined", record["seed"])
    present = (FOLDER / "rows.json").exists()
    valid = np.zeros(20, dtype=bool)
    if present:
        row = read(FOLDER / "rows.json")["records"][0]
        assert row["action_hash"] == digest(cmd)
        assert row["throws"][:5] == record["throws"]
        valid = np.array([r["home"] for r in row["throws"]])
        assert np.allclose(dist, [r["distance_mm"] for r in row["throws"]])
        doc["all_home"] = bool(valid.all())
    elif not still:
        raise RuntimeError("Run toss-channels for all 20 throws first")
    return (q, data["rgb"], ok, dist, valid, data["free"][PRE:]), doc


def card(studio, session, t, slow=False, result=False):
    q, rgb, ok, dist, valid, free = session
    k = min(len(dist) - 1, t // LEN)
    local = t - k * LEN
    # Show the last arrived sample, not the future image at a later control gate.
    j = int(np.searchsorted(TIMES + 20, local, side="right") - 1)
    i = int(np.searchsorted(LAND_GATES, local, side="right") - 1)
    phase = ["抬指起抛", "调整承接", "第一次纠偏", "第二次纠偏"][i]
    hue = TEAL if ok[k, j] else AMBER
    state = "定位通过" if ok[k, j] else "弃用此帧"
    if result:
        top = f"完成 {int(valid.sum())} / 20 次归位"
        phase = "接稳归位" if valid[k] else "超出范围"
    else:
        top = f"第 {k + 1:02} 抛    /    {local:03} ms"
    rate = "1/10 慢放" if slow else "原速"
    im = page(
        "色环暂时被挡住，手还能接回笔吗？", "OCCLUSION", f"{rate}    /    {top}", 8
    )
    draw = ImageDraw.Draw(im)
    panel(im, (60, 157), 1068, 627)
    panel(im, (1152, 157), 708, 627)
    label(im, (88, 201), "固定腕    /    侧面回放", 29, TEAL, "Bold")
    flight = "已离手" if local and free[t - 1] else "接触中"
    label(im, (1099, 201), f"{phase}    ·    {flight}", 26, TEXT, anchor="rm")
    im.paste(studio.frame(q[t]), (66, 243))
    label(im, (1181, 201), "控制输入    /    单目 RGB", 28, TEXT, "Bold")
    label(
        im,
        (1834, 201),
        f"{int(TIMES[j]):+d} ms    ·    {state}",
        24,
        hue,
        "Medium",
        "rm",
    )
    raw = Image.fromarray(rgb[k, j]).resize((688, 516), Image.Resampling.NEAREST)
    im.paste(raw, (1162, 243))
    draw.rectangle([1162, 243, 1849, 758], outline=hue, width=2)
    if ok[k, j]:
        # Small brackets outside the two estimates. Never on a rejected frame.
        pts = from_image(rgb[k, j])
        for x, y in pts:
            u = 1162 + x * 688 / 480
            v = 243 + y * 516 / 360
            draw.line([u, v - 46, u, v - 29], fill=TEAL, width=4)
            draw.ellipse((u - 4, v - 48, u + 4, v - 40), fill=TEAL)
    panel(im, (60, 800), 1800, 178)
    label(im, (88, 839), "每次接稳后，笔身中点离首次起点的距离", 25, TEXT, "Medium")
    label(im, (1099, 839), "单位 mm", 22, MUTED, anchor="rm")
    done = t // LEN
    for u, x in enumerate(np.linspace(112, 1078, 20)):
        past = u < done
        active = not past and u == k
        c = TEAL if past and valid[u] else RED if past else TEXT if active else LINE
        draw.rounded_rectangle([x - 21, 883, x + 21, 890], radius=3, fill=c)
        label(
            im,
            (x, 921),
            f"{dist[u]:.1f}" if past else "·",
            20,
            c,
            anchor="mm",
            mono=True,
        )
    draw.line([1141, 825, 1141, 952], fill=LINE, width=2)
    label(im, (1181, 839), "本次曝光", 25, TEXT, "Medium")
    label(im, (1830, 839), "图像延迟 20 ms", 22, MUTED, anchor="rm")
    for n, x in enumerate(np.linspace(1216, 1794, len(TIMES))):
        col = LINE if n > j else TEAL if ok[k, n] else AMBER
        draw.rounded_rectangle([x - 39, 883, x + 39, 890], radius=3, fill=col)
        label(
            im,
            (x, 921),
            f"{int(TIMES[n]):+d}",
            21,
            col if n <= j else MUTED,
            anchor="mm",
            mono=True,
        )
    footer(
        im,
        "灰条遮挡每次的第 60、100、140 ms 曝光。橙色表示定位未通过几何检查，接下来的动作仍按时执行。",
        "蓝端较重    /    14 g    /    倾斜 5°",
    )
    return im


def build(still):
    frames, doc = capture(still)
    studio = Studio(1056, 516).view(
        eye=(0.35, -0.08, 0.92),
        up=(1, 0, 0),
        aim=(0.028, 0, 0.119),
        span=0.128,
        distance=0.5,
    )
    n = len(frames[0]) - 1
    try:
        card(studio, frames, 92, True).save(BASE / (NAME + ".png"))
        if still:
            return
        result = card(studio, frames, n, result=True)
        result.save(BASE / (NAME + "_result.png"))
        movie = Movie(BASE / (NAME + ".mp4"))
        movie.add(card(studio, frames, 0), 38)
        for t in range(0, n, 20):
            movie.add(card(studio, frames, t))
        movie.add(result, 112)
        for t in range(0, LEN, 2):
            movie.add(card(studio, frames, t, True))
        movie.add(card(studio, frames, LEN - 1, True), 20)
        movie.close()
        dump(BASE / (NAME + "_source.json"), doc)
    finally:
        studio.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--still", action="store_true")
    build(p.parse_args().still)
