"""Uncut synchronized views and a measured slow replay of the tiny toss."""

import argparse
import json
from functools import lru_cache

import numpy as np
from chop_model import OUT, model
from hand import axis
from lab_movie import BG, LIGHT, MINT, MUTED, RULE, encode, layout
from PIL import Image
from stage_movie import clean, panel

# 1 ms between frames in the replay, all from the 0.5 ms recording.
REPLAY = range(6500, 6741)
LOWER = "#66ebcb"
UPPER = "#ffbf75"


def replay(name):
    if name in ("centered", "raised"):
        return range(12700, 12941)
    if name == "sorted":
        return range(11600, 11841)
    if name == "runner":
        return range(7740, 7981)
    return REPLAY


def render_slow(spp=32, force=False, name="flick"):
    from export import samples
    from stage_render import render

    key = f"t800_{name}_slow"
    with np.load(OUT / (name + ".npz")) as z:
        if "grid_x" in z:
            from chop_mat_model import PaddedBench

            m = PaddedBench.replay(z).m
        else:
            m = model(True, False, table=z["table"], target=z["center"])
        q = z["qpos"][np.asarray(replay(name)) * 2]
    # samples() takes one pose per five input rows, so replicate rather than
    # interpolate. Each exported transform corresponds to one exact time.
    samples(key, m, {"qpos": q.repeat(5, axis=0)})
    render(key, np.arange(len(q)) * 5, spp=spp, force=force)


def render_views(name, spp, force):
    from chop_render import prepare
    from stage_render import render

    for view in ("serve", "grasp"):
        key, end = prepare(view, name)
        render(key, range(0, end, 40), spp=spp, force=force)
    if name == "flick":
        render_slow(spp, force)


def frame(view, t, name="selfserve"):
    return clean(f"t800_{name}_{view}", t)


@lru_cache
def data(name):
    info = json.loads((OUT / (name + ".json")).read_text())
    with np.load(OUT / (name + ".npz")) as z:
        q = z["qpos"]
        g = z["finger_force"][:, :2].sum(2)
        touch = z["in_contact"][:, :2]
        pos = q[:, 58:72].reshape(-1, 2, 7)
        end = pos[:, :, :3] - 0.098 * axis(pos[:, :, 3:])
        over = 4.0 - (end - z["table"]) @ z["B"][:, 0] * 1e3
        height = (pos[:, :, 2] - pos[0, :, 2]) * 1000
        block = q[:, 74] * 1000 - z["table"][2] * 1000 - 12.0
    return info, over, height, block, g, touch


def raw(name="selfserve"):
    end = round(data(name)[0]["duration_ms"])
    with encode(OUT / (name + ".mp4"), fps=25) as send:
        for t in range(0, end, 40):
            send(frame("raised" if name == "raised" else "serve", t, name))


def seconds(x):
    return f"{x / 1000:05.2f} s"


@lru_cache
def indentation(name="runner"):
    with np.load(OUT / (name + ".npz")) as z:
        return -1000.0 * z["qpos"][:, 79:].min(1)


@lru_cache
def spread(name):
    with np.load(OUT / (name + ".npz")) as z:
        q = z["qpos"]
        return (q[:, 65:68] - q[:, 58:61]) @ z["B"][:, 1] * 1000


@lru_cache
def tilt(name):
    import mujoco as mj
    from chop_mat_model import PaddedBench
    from t800_model import PALM

    with np.load(OUT / (name + ".npz")) as z:
        b = PaddedBench.replay(z)
        q = z["qpos"][::2, :58]
    d = mj.MjData(b.m)
    p = d.body(PALM)
    y = np.zeros(len(q))
    for i, a in enumerate(q):
        d.qpos[:58] = a
        mj.mj_kinematics(b.m, d)
        y[i] = p.xmat[7]
    return np.rad2deg(np.arcsin(np.clip(y, -1.0, 1.0)))


def pair(t, name, optical=None):
    info, over, rise, block, forces, _ = data(name)
    when = int(info["exposure_ms"])
    dt = t - when
    i = t * 2
    mat = "runner" in info
    prefix = int(info.get("sorting", {}).get("duration_ms", 0))
    first = prefix + (3540 if mat else 2300)
    entry = info["phases"].get("reach", {}).get("duration_ms", 0)
    if t < prefix:
        if t < entry:
            title = "从桌中央取筷"
            caption = "让开视野，左眼先看两根圆筷，再决定食指从哪里落下。"
        elif t < entry + 1260:
            title = "食指滚开第一根筷子"
            caption = "两根圆筷直径 8 毫米，起初只有 0.2 毫米的间隙。"
        elif t < entry + 2720:
            title = "换一侧，滚开第二根"
            caption = "抬起食指，绕到另一根筷子上方，再向反方向拨动。"
        else:
            title = "张开四指，对准筷身"
            caption = "两根筷子留在桌上，中间的空间足够放下中指和无名指。"
        label = "两根筷子的中心距"
        value = f"{spread(name)[i]:.2f} mm"
    elif mat and t < info["temporary_grip"]["first_pickup_ms"]:
        title = "在软垫上捏住两根圆筷"
        caption = "中指和无名指伸进间隙，食指和小指从外侧合拢。"
        label = "垫面最大下陷"
        value = f"{max(0.0, indentation(name)[i]):.2f} mm"
    elif mat and t < info["temporary_grip"]["return_to_edge_ms"]:
        title = "提起圆筷，移向桌沿"
        caption = "两根筷子同时离开软垫，暂时用四个指尖承托。"
        label = "筷身平均抬升"
        value = f"{rise[i].mean():.1f} mm"
    elif mat and t < first:
        title = "放到桌沿，留出握筷空间"
        caption = "等两根筷子都得到支撑，再松开手指。"
        label = "筷尾伸出桌沿"
        value = f"{over[i].mean():.1f} mm"
    elif t < 2180:
        title = "把两根筷子带到桌沿"
        caption = "食指和无名指各压住一根，沿筷身方向回拉。"
        label = "筷尾伸出桌沿" if over[i].mean() >= 0 else "筷尾距桌沿"
        value = f"{abs(over[i].mean()):.1f} mm"
    elif t < first + 1700:
        title = "松手，绕到筷尾下方"
        caption = "筷子依靠桌面支撑，手指完全松开，拇指转到下方。"
        label = "手与筷子的接触力"
        value = f"{forces[i].sum():.2f} N"
    elif t < first + 3240:
        title = "让筷尾进入指间"
        caption = "拇指托住下筷，食指弯向上筷，随后逐渐收紧。"
        if "registration" in info and t < first + 2530:
            title = "左眼确认两根筷子的位置"
            caption = "分别匹配两根筷子的轮廓，修正右手的靠近方向。"
        label = "手与筷子的接触力"
        value = f"{forces[i].sum():.2f} N"
    elif t < first + 4160:
        title = "两根筷子一起离桌"
        caption = "无名指和拇指根部稳住下筷，食指和中指控制上筷。"
        label = "筷身平均抬升"
        value = f"{rise[i].mean():.1f} mm"
    elif t < when - info["phases"]["turn"]["duration_ms"]:
        title = "轻抛，再握紧"
        caption = "手腕上提，手指短暂张开。片尾有慢放和接触力记录。"
        label = "同时离手"
        value = f"{info['flick']['free_ms']:.1f} ms"
    elif t < when:
        title = "调整握姿，转向方块"
        caption = "手腕旋转到夹取角度，筷尖避开方块，给左眼留出视野。"
        label = "转腕角度"
        value = f"{info['pickup']['wrist_reorientation_deg']:.1f}°"
    elif dt < 1300:
        title = "单目定位，合拢筷尖"
        caption = "左眼拍一张图，估计方块在桌面上的位置和朝向。"
        label = "筷子与方块的接触力"
        value = f"{load(name)[i, :2].sum():.2f} N"
    elif dt < 3000:
        title = "夹起方块，移向目标"
        caption = "下筷保持支撑，上筷施压。指尖始终没有碰到方块。"
        label = "方块中心抬升"
        value = f"{max(0.0, block[i]):.1f} mm"
    else:
        title = "放稳后再松筷"
        caption = "方块接触桌面后，筷尖张开，手腕带着两根筷子撤离。"
        label = "筷子与方块的接触力"
        value = f"{load(name)[i, :2].sum():.2f} N"
    if "confirmation" in info and t >= when - info["phases"]["turn"]["duration_ms"]:
        if dt < 0:
            title = "把虎口转到斜上方"
            caption = "以掌部朝向拇指一侧的轴为准，测量它与水平面的夹角。"
            label = "接近前目标"
            value = "45°"
        elif dt < 1300:
            title = "下探时，虎口再上翻"
            caption = "左眼定位，手腕绕筷尖调姿，两根筷尖在同一高度合拢。"
            label = "虎口仰角"
            value = f"{tilt(name)[t]:.1f}°"
        elif dt < 1820:
            title = "提起方块，暂缓横移"
            caption = "下筷稳住方块，上筷保持压力，等待头部双目确认。"
            label = "方块中心抬升"
            value = f"{max(0.0, block[i]):.1f} mm"
        elif dt < 3000:
            title = "双目确认后再横移"
            caption = (
                "两眼都要看清方块。估计抬升不足，或两条视线偏差过大，动作就会停下。"
            )
            label = "仿真实际抬升"
            value = f"{info['confirmation']['actual_rise_mm']:.1f} mm"
    img = Image.new("RGB", (1600, 900), BG)
    dr, put = layout(img)
    put(38, 56, title, 39, LIGHT, "bold")
    put(
        1558,
        56,
        "T800 PRO   /   WAVE 01      ·      MUJOCO    1×",
        22,
        MUTED,
        "mono",
        "rm",
    )
    for v, x, offset, tag in (
        ("serve", 0, 148, "手背侧"),
        ("grasp", 804, 247, "掌心侧"),
    ):
        if x and optical is not None:
            img.paste(optical, (x, 112))
            continue
        if mat and x and t < prefix + 1400:
            v, offset, tag = "edge", 200, "筷尖侧"
        elif mat and x and t < first:
            v, offset, tag = "shelf", 225, "桌沿侧"
        if name == "raised":
            if not x:
                v, offset, tag = "raised", 120, "侧前方"
            elif t >= when - info["phases"]["turn"]["duration_ms"]:
                v, offset, tag = "thumb", 150, "拇指侧"
        src = frame(v, t, name)
        patch = src.crop((offset, 0, offset + 1200, 900)).resize(
            (796, 597), Image.Resampling.LANCZOS
        )
        img.paste(patch, (x, 112))
        panel(img, x + 24, 134, x + 134, 182, r=10)
        put(x + 79, 157, tag, 22, LIGHT, "regular", "mm")
    put(40, 767, caption, 28, LIGHT)
    put(1264, 768, label, 21, MUTED, "regular", "rm")
    put(1555, 767, value, 35, MINT, "mono", "rm")
    dr.rounded_rectangle((42, 844, 1378, 850), radius=3, fill=RULE)
    dr.rounded_rectangle(
        (42, 844, 44 + 1334 * t / info["duration_ms"], 850), radius=3, fill=MINT
    )
    put(1555, 844, seconds(t), 24, MUTED, "mono", "rm")
    return img


@lru_cache
def load(name):
    with np.load(OUT / (name + ".npz")) as z:
        return z["contact_force"]


def analysis(t, name="flick"):
    info, _, _, _, forces, touch = data(name)
    slow = replay(name)
    f = info["flick"]
    origin = info["exposure_ms"] - info["phases"]["turn"]["duration_ms"] - 550
    left, right = origin + f["start_ms"], origin + f["end_ms"]
    state = (
        "双筷腾空"
        if not touch[t * 2].any()
        else ("向上发力" if t < left else "重新接住")
    )
    img = Image.new("RGB", (1600, 900), BG)
    dr, put = layout(img)
    put(40, 57, "轻抛换握", 38, LIGHT, "bold")
    put(267, 59, "40 倍慢放", 24, MINT, "bold")
    put(1550, 59, "每帧 1 毫秒   /   同一次仿真", 23, MUTED, "regular", "rm")
    patch = frame("slow", 5 * (t - slow.start), name).resize(
        (1016, 572), Image.Resampling.LANCZOS
    )
    img.paste(patch, (0, 112))
    put(1065, 160, state, 36, MINT if state == "双筷腾空" else LIGHT, "bold")
    put(1554, 160, f"{t / 1000:.3f} s", 25, MUTED, "mono", "rm")
    dr.line((1065, 210, 1556, 210), fill=RULE, width=2)
    put(1065, 257, "各根筷子所受法向力大小之和", 23, MUTED)
    for j, (color, tag) in enumerate([(LOWER, "下筷"), (UPPER, "上筷")]):
        y = 322 + j * 64
        dr.ellipse((1067, y - 6, 1079, y + 6), fill=color)
        put(1100, y, tag, 26, LIGHT, "bold")
        put(1554, y, f"{forces[t * 2, j]:.3f} N", 31, color, "mono", "rm")
    dr.line((1065, 443, 1556, 443), fill=RULE, width=2)
    put(1065, 491, "同时离手", 23, MUTED)
    put(1554, 490, f"{f['free_ms']:.1f} ms", 30, LIGHT, "mono", "rm")
    if t < right:
        put(1065, 554, "共同腾空期间的重心上升量", 22, MUTED)
        put(
            1065,
            617,
            "下筷 {:.1f} 毫米     上筷 {:.1f} 毫米".format(*tuple(f["common_rise_mm"])),
            25,
            LIGHT,
            "bold",
        )
    else:
        put(1065, 554, "接稳后，沿筷身方向的握点偏差", 22, MUTED)
        a, b = np.mean(np.abs(f["axial_before_after_mm"]), axis=1)
        put(1065, 617, f"平均从 {a:.2f} 减至 {b:.2f} 毫米", 25, LIGHT, "bold")
    x0, x1 = 43, 1557

    def xpos(tick):
        return x0 + (tick - slow.start) / (slow.stop - 1 - slow.start) * (x1 - x0)

    dr.rectangle((xpos(left), 708, xpos(right), 844), fill="#133639")
    for y in [744, 795, 844]:
        dr.line((x0, y, x1, y), fill=RULE, width=1)
    for j, color in enumerate((LOWER, UPPER)):
        path = [
            (xpos(i * 0.5), 844 - min(v, 7.0) * 18.0)
            for i, v in enumerate(
                forces[slow.start * 2 : (slow.stop - 1) * 2 + 1, j],
                slow.start * 2,
            )
        ]
        dr.line(path, fill=color, width=3)
    x = xpos(t)
    dr.line((x, 705, x, 848), fill=LIGHT, width=3)
    put(x0, 872, "起抛", 21, MUTED)
    put((xpos(left) + xpos(right)) * 0.5, 872, "无接触", 21, MINT, "bold", "mm")
    put(x1, 872, "接回", 21, MUTED, "regular", "rm")
    return img


def story(name):
    target = OUT / ("regrip.mp4" if name == "flick" else "pickup.mp4")
    end = round(data(name)[0]["duration_ms"])
    with encode(target, fps=25) as send:
        for t in range(0, end, 40):
            send(pair(t, name))
        if name == "flick":
            for t in REPLAY:
                send(analysis(t))
    pair(6040 if name == "selfserve" else 10400, name).save(target.with_suffix(".png"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--flick", action="store_true")
    p.add_argument("--render", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--spp", type=int, default=30)
    args = p.parse_args()
    name = "flick" if args.flick else "selfserve"
    if args.render:
        render_views(name, args.spp, args.force)
    raw(name)
    story(name)
