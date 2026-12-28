"""A matched rescue, preserving identical launch, free flight and first impact."""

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
from pen_lab import BASE, plant
from pen_protocol import checksum, dump
from PIL import ImageDraw
from toss_eval import Palm, scenarios
from toss_film import COLS, WIDTH
from toss_hold import replay
from toss_policy import LEN, PRE
from toss_recheck import DST, LAND, run_trial
from toss_shift import WithMount

MODES = ("combined_base", "combined_feedback")
NAMES = ("只在腾空时调整", "落回手中后再调整两次")
COLORS = (AMBER, TEAL)


def capture():
    plan = read(DST / "protocol.json")
    assert plan["model"] == checksum(LAND)
    entries = [read(DST / test / "rows.json")["records"] for test in MODES]
    idx = next(
        j
        for j, (a, b) in enumerate(zip(*entries, strict=True))
        if not a["throws"][0]["home"] and all(k["home"] for k in b["throws"])
    )
    pair = entries[0][idx]["pair"]
    assert idx % 2 == 0
    raw = list(scenarios(plan["pairs"], plan["seed"]))
    lab = Palm()
    lab.rig = WithMount(lab.rig)
    orig = plant()
    verify = Verify()
    net = load(LAND)
    out = []
    saved = []
    try:
        for j in [idx, idx + 1]:
            group, i, z, x, seed = raw[j]
            assert group == "opposite" and i == pair
            clips = []
            for test, rows in zip(MODES, entries, strict=True):
                row, d = run_trial(lab, orig, net, z, x, seed, test, True)
                assert all(rows[j][k] == val for k, val in row.items())
                assert np.array_equal(
                    d["commands"],
                    replay(net, d["rgb"], d["encoders"], test.split("_")[1], True),
                )
                verify.physics(d, "combined", seed)
                q = d["qpos"][PRE : PRE + LEN + 1]
                clips.append((q, 1000 * (q[:, 24] - q[0, 24]), row["throws"][0]))
                saved.append(
                    {
                        "group": group,
                        "pair": i,
                        "z": z,
                        "seed": seed,
                        "test": test,
                        "command_hash": row["action_hash"],
                        "sample": row["throws"][0],
                        "all_home": all(b["home"] for b in row["throws"]),
                    }
                )
            assert np.array_equal(clips[0][0][:161], clips[1][0][:161])
            a = clips[0][-1]
            assert a["end_ms"] < 160 and a["toss"] and not a["home"]
            assert clips[1][-1]["home"]
            out.append(clips)
    finally:
        lab.close()
    return out, {
        "selection": "First matched combined-error case in which the original missed the first return and the feedback controller passed all five returns, plus its mirror. Movie shows first throw only.",
        "examples": saved,
        "verified": verify.runs,
    }


def plot(im, x, z, t, hit, adjust, color):
    d = ImageDraw.Draw(im)
    left = x + 81
    right = x + WIDTH - 33

    def px(ms):
        return round(left + (right - left) * ms / LEN)

    def py(z):
        return round(789 - 2.65 * z)

    d.rectangle([left, py(6), right, py(-12)], fill="#1b353b")
    for y in [0, -20, -40]:
        label(im, (left - 14, py(y)), str(y), 19, MUTED, anchor="rm", mono=True)
        d.line([left, py(y), right, py(y)], LINE, width=2)
    for ms in [0, 160, 320, 520, 760]:
        active = adjust and ms in (160, 320) and ms <= t
        d.line([px(ms), py(5), px(ms), py(-45)], TEAL if active else LINE, width=2)
        label(
            im,
            (px(ms), 938),
            str(ms),
            21,
            TEAL if active else MUTED,
            anchor="mm",
            mono=True,
        )
    if t:
        d.line([(px(i), py(z[i])) for i in range(t + 1)], color, 4, joint="curve")
    a, b = px(t), py(z[t])
    d.ellipse((a - 6, b - 6, a + 6, b + 6), fill=TEXT)
    if t >= hit:
        a, b = px(hit), py(z[hit])
        d.ellipse((a - 4, b - 4, a + 4, b + 4), fill=TEXT)
        label(im, (a - 9, b + 21), "落手", 18, MUTED, anchor="rm")
    label(im, (x + 29, 732), "沿手掌的位移    /    负值向腕部", 23, MUTED)
    label(
        im, (x + WIDTH - 25, 732), f"{z[t]:+.1f} mm", 25, color, anchor="rm", mono=True
    )


def frame(studio, clips, sign, t, slow, result=False):
    side = "蓝端" if sign < 0 else "黄端"
    rate = "1/10 慢放" if slow else "原速"
    note = f"{side}较重    /    {rate}    /    {t:3d} ms"
    if result:
        note = "同一支笔    /    同一次起抛    /    比较接稳后的姿态"
    im = page("笔落手以后，还会继续滚向手腕", "LANDING", note, 6)
    for k, (x, clip, hue) in enumerate(zip(COLS, clips, COLORS, strict=True)):
        q, z, r = clip
        panel(im, (x, 157), WIDTH, 818)
        label(im, (x + 27, 199), NAMES[k], 30, hue, "Bold")
        when = (
            "上抛"
            if t < r["start_ms"]
            else "腾空中"
            if t <= r["end_ms"]
            else "已落手"
            if t < 160
            else "执行原计划"
            if not k
            else "第一次纠偏"
            if t < 320
            else "第二次纠偏"
        )
        if t == LEN:
            when = "回到起手区" if r["home"] else "偏离起手区"
        label(
            im,
            (x + WIDTH - 27, 199),
            when,
            26,
            (RED if t == LEN and not k else TEXT),
            anchor="rm",
        )
        img = studio.frame(q[t])
        im.paste(img, (x + 6, 236))
        draw = ImageDraw.Draw(im)
        ref = studio.project(q[0, 22:25]) + [x + 6, 236]
        cur = studio.project(q[t, 22:25]) + [x + 6, 236]
        a, b = ref
        c, d = cur
        draw.ellipse((a - 9, b - 9, a + 9, b + 9), outline=TEXT, width=3)
        draw.line((a, b, c, d), fill=hue, width=2)
        draw.ellipse((c - 5, d - 5, c + 5, d + 5), fill=hue)
        if result:
            draw.rounded_rectangle(
                [x + 31, 251, x + WIDTH - 31, 319],
                13,
                fill="#101e29",
                outline=LINE,
                width=2,
            )
            label(im, (x + 54, 283), "相对起抛位置", 24, MUTED)
            label(
                im,
                (x + WIDTH - 54, 283),
                f"中点距离  {r['distance_mm']:.1f} mm     轴向差  {r['angle_deg']:.1f}°",
                25,
                hue,
                anchor="rm",
            )
        plot(im, x, z, t, r["end_ms"], k, hue)
    if result:
        msg = "只展示第 1 抛。合格需腾空、接稳且中点偏移小于 12 mm、笔轴方向误差小于 12°。"
    elif t < 160:
        msg = "两边的前 160 ms 完全相同。白圈是起抛时的笔身中点，彩点是当前中点，均为回放标注。"
    else:
        msg = "右边在第 160 与 320 ms 使用单目图像和关节角修正指令。横轴单位为毫秒。"
    footer(im, msg, "固定腕    /    倾斜 5°    /    驱动延迟 6 ms")
    return im


def build(still):
    runs, doc = capture()
    studio = Studio(WIDTH - 12, 466).view(
        eye=(0.96, -0.08, 0.40),
        up=(0, 0, 1),
        aim=(0.033, 0, 0.112),
        span=0.142,
        distance=0.54,
    )
    movie = None if still else Movie(BASE / "landing.mp4")
    try:
        for sign, clips in zip((-1, 1), runs, strict=True):
            if sign < 0:
                frame(studio, clips, sign, 512, True).save(BASE / "landing.png")
                frame(studio, clips, sign, LEN, False, True).save(
                    BASE / "landing_result.png"
                )
            if still:
                continue
            movie.add(frame(studio, clips, sign, 0, False), 46)
            for t in range(0, LEN, 20):
                movie.add(frame(studio, clips, sign, t, False))
            movie.add(frame(studio, clips, sign, LEN, False), 28)
            for t in range(0, LEN, 2):
                movie.add(frame(studio, clips, sign, t, True))
            movie.add(frame(studio, clips, sign, LEN, False, True), 128)
    finally:
        studio.close()
    if movie:
        movie.close()
        dump(BASE / "landing_source.json", doc)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--still", action="store_true")
    build(p.parse_args().still)
