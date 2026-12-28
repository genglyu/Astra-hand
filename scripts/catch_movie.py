"""A real input timeline, followed by the effect of changing only optical height."""

import argparse
import json

import mujoco as mj
import numpy as np
from catch_arm import NAME as HIGH
from lab_movie import AMBER, BG, LIGHT, MINT, MUTED, PANEL, RULE, encode, layout
from magic_coin import model
from magic_model import OUT
from magic_movie import frame
from PIL import Image
from t800_model import PALM
from wrist_mount import NAME as SWEEP
from wrist_mount import X
from wrist_peek import LOW_NAME as LOW
from wrist_peek import PHOTOS
from wrist_sensor import LOW as LOWER
from wrist_sensor import P as UPPER


def smaller(img, w, h):
    return img.resize((w, h), Image.Resampling.LANCZOS)


def heading(name, label):
    img = Image.new("RGB", (1600, 900), BG)
    d, put = layout(img)
    put(38, 54, name, 37, LIGHT, "bold")
    put(1558, 56, label, 23, MUTED, "regular", "rm")
    return img, d, put


def still():
    frame(LOW, "plate", 4340).save(OUT / "low_mount.png")
    data = json.loads((OUT / (SWEEP + ".json")).read_text())
    with np.load(OUT / (SWEEP + ".npz")) as z:
        rgb = z["rgb"]
    img, d, put = heading(
        "同一握姿，镜头向掌面移近 17 mm", "固定关节与币的位置    /    3.00 s"
    )
    for i, p in enumerate((UPPER, LOWER)):
        origin = int(p[0])
        col = (AMBER, MINT)[i]
        x = 38 + i * 773
        im = Image.fromarray(rgb[X.index(origin), PHOTOS.index(3000)])
        img.paste(smaller(im, 748, 468), (x, 105))
        put(x, 613, ("指尖挡住币缘", "从指尖下方看见完整轮廓")[i], 27, col, "bold")
        put(x + 748, 613, f"x = {origin} mm", 22, MUTED, "mono", "rm")
    d.line((38, 674, 1559, 674), RULE, 2)
    put(38, 720, "腕部单目", 23, LIGHT)
    put(38, 766, "光心位置  mm", 21, MUTED)
    for j, x in enumerate(X):
        l = 247 + j * 47
        ok = data["sweep"][str(x)]["pairs"]
        for k, v in enumerate(ok):
            d.rectangle((l, 708 + k * 21, l + 41, 724 + k * 21), MINT if v else RULE)
        put(l + 21, 795, str(x), 18, LIGHT if all(ok) else MUTED, "mono", "mm")
    put(38, 856, "每列由上到下分别核对指尖夹持、收指后的第一次和第二次复核", 21, MUTED)
    ok = data["all_pairs_at_mm"]
    assert ok == list(range(ok[0], ok[-1] + 1))
    put(1559, 856, f"三次都通过    {ok[0]} 至 {ok[-1]} mm", 24, MINT, "bold", "rm")
    img.save(OUT / "catch.png")
    return img


def read(name):
    from wrist_sensor import Reader

    data = json.loads((OUT / (name + ".json")).read_text())
    m = model(wrist=True, low=name == LOW)
    d = mj.MjData(m)
    with np.load(OUT / (name + ".npz")) as src:
        q = src["qpos"]
        photos = {t: Image.fromarray(src["wrist_" + str(t)]) for t in PHOTOS}
        n = round(0.001 / float(src["dt"]))
    # Tilt comes from measured joint angles only. No target trajectory or
    # object center is used to draw this trace.
    tilt = []
    for pos in q[::n]:
        d.qpos[:58] = pos[:58]
        mj.mj_kinematics(m, d)
        tilt.append(np.degrees(np.arccos(np.clip(d.body(PALM).xmat[6], -1.0, 1.0))))
    tilt = np.asarray(tilt)
    assert abs(tilt[1800] - data["palm_tilt_deg"]["settling"]) < 0.001
    phases = {f["ms"]: f["phase"] for f in data["wrist"]}
    assert (data["decision"]["peek_ms"] is None) == (name == LOW)
    # Give the viewer the missing part of the story. These images come from
    # replay after the controller has run to completion, never from its tape.
    cam = Reader(model(True, wrist=True, low=name == LOW))
    try:
        replay = {t: Image.fromarray(cam.read(q[t * n])) for t in range(1240, 2940, 20)}
    finally:
        cam.close()
    return data, photos, tilt, phases, replay


def stage(t, low):
    if t < 1020:
        return "指尖对捏", "左手靠近，头部转向一侧"
    if t < 1160:
        return "第一次取样", "等待第二张夹持照片"
    if t < 1200:
        return "确认指尖有币", "等待释放指令生效"
    if t < 1320:
        return "左手掩护", "右手放松拇指和食指"
    if t < 1440:
        return "离手下落", "右臂迎接，掌面开始转平"
    if t < 1810:
        return "右掌承接", "腕部没有取样，交给预设的接币动作"
    if t < 2940:
        return "手指收拢", "左手亮空，右手保持握姿"
    if t < 3040:
        return (
            ("看见币缘", "继续保持，等下一次复核")
            if low
            else ("币缘被挡", "位置未知，暂缓亮币")
        )
    if t < 3280:
        return (
            ("保持握姿", "无需调整中指和无名指")
            if low
            else ("让开视线", "中指和无名指各放松 8°")
        )
    if t < 3340:
        return "再次取样", "等待第二张掌心照片"
    if t < 3420:
        return "两帧都通过", "币心估计相差小于 1 mm"
    return "亮出硬币", "硬币留在右掌，左手没有接触硬币"


def trace(d, put, t, tilt):
    left, right = 323, 1557

    def x(v):
        return left + round((right - left) * v / 4500)

    def y(v):
        return 833 - round(2.12 * v)

    put(38, 778, "掌面倾角", 22, MUTED)
    put(38, 830, f"{tilt[t]:4.1f}°", 31, LIGHT, "mono")
    d.rectangle((x(1080), 743, x(3380), 833), PANEL)
    for a in [0, 30]:
        d.line((left, y(a), right, y(a)), RULE, 1)
        put(left - 16, y(a), str(a) + "°", 18, MUTED, "mono", "rm")
    pts = [(x(ms), y(tilt[ms])) for ms in range(0, t + 1, 5)]
    if len(pts) > 1:
        d.line(pts, MINT, 4)
    d.ellipse((x(t) - 6, y(tilt[t]) - 6, x(t) + 6, y(tilt[t]) + 6), MINT)
    for a in [0, 1080, 3380, 4500]:
        put(
            x(a),
            865,
            f"{a / 1e3:.2f} s",
            18,
            MUTED,
            "mono",
            "rm" if a == 4500 else "lm" if a == 0 else "mm",
        )
    put(
        (x(1080) + x(3380)) // 2,
        865,
        "硬币在两只头部相机的画面外",
        20,
        MUTED,
        "regular",
        "mm",
    )


def scene(key, t, tape, slower):
    _, photos, tilt, phases, replay = tape
    low = key == LOW
    label = "低位镜头，保持握姿" if low else "转头落币，两指让开视线"
    rate = "原速" if slower == 1 else f"1/{slower} 倍速"
    img, d, put = heading(label, f"仿真回放    /    {rate}     {t * 0.001:.2f} s")
    full = frame(key, "body", t)
    img.paste(smaller(full.crop((290, 0, 1460, 885)), 815, 617), (38, 95))
    put(
        917,
        120,
        "腕部单目    /    低位  30 mm" if low else "腕部单目    /    原位  47 mm",
        22,
        MUTED,
    )
    prev = max((s for s in PHOTOS if s <= t), default=None)
    if t in replay:
        img.paste(replay[t], (917, 154))
        put(1557, 120, "腕部回放    /    未用于控制", 21, AMBER, "regular", "rm")
    elif prev is None or t >= 3680:
        crop = frame(key, "close", t).crop((80, 0, 1520, 900))
        img.paste(smaller(crop, 640, 400), (917, 154))
        put(1557, 120, "外部近景回放", 21, LIGHT, "regular", "rm")
    else:
        color = MINT if phases[prev] != "unknown" else AMBER
        img.paste(photos[prev], (917, 154))
        put(1557, 120, f"最近取样    {prev} ms", 21, color, "regular", "rm")
        if t - prev < 60:
            d.rectangle((916, 153, 1557, 554), outline=color, width=3)
    for j, ms in enumerate(PHOTOS):
        x = 917 + j * 108
        col = (MINT if phases[ms] != "unknown" else AMBER) if ms <= t else RULE
        d.rectangle((x, 574, x + 99, 579), col)
        put(x + 50, 603, str(ms), 18, LIGHT if ms <= t else MUTED, "mono", "mm")
    a, b = stage(t, low)
    put(917, 651, a, 28, AMBER if a == "币缘被挡" else LIGHT, "bold")
    put(917, 697, b, 22, MUTED)
    trace(d, put, t, tilt)
    return img


def slow(key, t):
    if key == HIGH:
        if 1140 <= t < 1760:
            return 4
        if 2920 <= t < 3460:
            return 5
    elif 2900 <= t < 3460:
        return 3
    return 1


def run(stills=False):
    summary = still()
    if stills:
        return
    show = read(HIGH)
    other = read(LOW)
    with encode(OUT / "catch_views.mp4") as send:
        for key, track in [(HIGH, show), (LOW, other)]:
            for t in range(0, 4500, 20):
                n = slow(key, t)
                img = scene(key, t, track, n)
                send(img, n)
                if key == HIGH and t == 3000:
                    img.save(OUT / "catch_body.png")
            send(img, 26)
            if key == HIGH:
                send(summary, 165)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stills", action="store_true")
    run(**vars(ap.parse_args()))
