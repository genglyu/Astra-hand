"""Synchronized desk episodes from the audited 1 kHz trajectory and RGB packets.

Rendering is entirely offline. The wide and detail cameras observe one state at
the same simulation timestamp. Only the explicitly labelled RGB panel is a
control input. No interpolation of body poses or reconstructed pen motion.
"""

import argparse
import json
import os
import subprocess
from pathlib import Path

import mujoco as mj
import numpy as np
from hand_film import element, label, unit
from optics import paint
from pass_judge import views
from pass_path import pose
from pass_policy import END, LAG
from pen_policy import PERIOD, SETTLE
from pen_protocol import checksum, dump
from pick_world import ARMS, MOTORS, NQ, OUT, build
from PIL import Image, ImageDraw
from spin import FWD
from table_track import DELAY
from table_vision import DECK

W, H = 1920, 1080
BODY = (372, 382)
DETAIL = (694, 382)
BG = "#0c131b"
PANE = "#141f2b"
LINE = "#31404e"
INK = "#f3f6fc"
SUB = "#a9bdcb"
AQUA = "#69ead0"
AMBER = "#ffc56b"
BLUE = "#8abfff"
RED = "#ff9083"
COMPARISONS = ("mixed", "drop", "opposite", "random")


def smooth(value):
    x = np.clip(value, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def mix(a, b, amt):
    return np.asarray(a) * (1.0 - amt) + np.asarray(b) * amt


def read(path):
    return json.loads(path.read_text())


class Cameras:
    """Two spectator views. The state and sensor traces are opened read-only."""

    def __init__(self, moving):
        m = self.m = build(visual=True, moving=moving)
        self.d = mj.MjData(m)
        self.cam = mj.MjvCamera()
        self.opt = mj.MjvOption()
        self.opt.geomgroup[3:] = 0
        self.opt.sitegroup[:] = 0
        m.vis.global_.offwidth, m.vis.global_.offheight = DETAIL
        m.vis.quality.offsamples = 4
        m.vis.headlight.ambient[:] = [0.43, 0.46, 0.48]
        m.vis.headlight.diffuse[:] = [0.62, 0.65, 0.65]
        m.vis.headlight.specular[:] = 0.2
        m.geom("floor").rgba[:] = [0.28, 0.34, 0.39, 1]
        m.geom("table").rgba[:] = [0.47, 0.54, 0.61, 1]
        self.r = mj.Renderer(m, height=DETAIL[1], width=DETAIL[0])
        self.buffers = {w: np.empty((h, w, 3), np.uint8) for w, h in (BODY, DETAIL)}

    def close(self):
        self.r.close()

    def prepare(self, q):
        self.d.qpos[:] = q
        mj.mj_fwdPosition(self.m, self.d)
        self.r.update_scene(self.d, camera=self.cam, scene_option=self.opt)
        sc = self.r.scene
        sc.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        paint(sc, q[NQ - 22 : NQ + 7], dense=True)

    def take(self, shape, eye, aim, span, distance, up=(0, 0, 1)):
        forward = -unit(eye)
        right = unit(np.cross(forward, up))
        vertical = np.cross(right, forward)
        view = np.stack([right, vertical, -forward], 1)
        position = aim - distance * forward
        r = self.r
        sc = r.scene
        if sc.nlight:
            key = sc.lights[0]
            key.pos[:] = position
            key.dir[:] = unit(forward + 0.18 * right - 0.27 * vertical)
        for camera in sc.camera:
            camera.pos[:] = position
            camera.forward[:] = forward
            camera.up[:] = vertical
            camera.frustum_near = 0.01
            camera.frustum_far = 12.0
            camera.frustum_bottom = -0.005 * span / distance
            camera.frustum_top = 0.005 * span / distance
            camera.frustum_width = camera.frustum_center = 0.0
        # An untextured studio backdrop behind the entire mechanism.
        element(
            sc,
            mj.mjtGeom.mjGEOM_BOX,
            [8.0, 8.0, 0.005],
            aim + 3.2 * forward,
            view,
            [0.106, 0.160, 0.207],
            0.0,
            0.08,
        )
        if r._gl_context:
            r._gl_context.make_current()
        viewport = mj.MjrRect(0, 0, *shape)
        pixels = self.buffers[shape[0]]
        mj.mjr_render(viewport, sc, r._mjr_context)
        mj.mjr_readPixels(pixels, None, viewport, r._mjr_context)
        sc.ngeom -= 1
        return Image.fromarray(pixels[::-1].copy())

    def frame(self, clip, t):
        self.prepare(clip.q[t])
        body = self.take(BODY, (1, 0.26, 0.31), np.r_[0.135, 0, 0.865], 2.11, 3.2)
        side = 1 - 2 * clip.spins[0]["side"]
        spin = clip.spins[0]["t"]
        if t < spin + 130:
            lift = smooth((t - clip.give["t"]) / 2600)
            eye = mix([1, -0.38 * side, 1.15], [1, -0.33 * side, 0.58], lift)
            center = clip.q[t, NQ : NQ + 3]
            still = np.r_[clip.q[0, NQ : NQ + 2], DECK + 0.055]
            aim = mix(still, center, smooth((t - clip.give["t"] + 250) / 650))
            detail = self.take(DETAIL, eye, aim, 0.26 + lift * 0.07, 0.67)
        else:
            # Camera remains locked to the original wrist frame throughout
            # all three attempts. It does not track subsequent wrist movement.
            p, R = clip.palm
            detail = self.take(
                DETAIL,
                R @ np.r_[0.98, 0.12 * side, -0.12],
                p + R @ np.r_[0.018, -0.023 * side, 0.130],
                0.214,
                0.26,
                R @ FWD,
            )
        return body, detail


class Clip:
    def __init__(self, path, row, audit, cameras, variation=None):
        self.row = row
        self.variation = variation
        self.last_frame = None
        self.cfg = row["case"]
        self.end = row["elapsed_ms"]
        self.events = row["events"]
        self.spins = [e for e in self.events if e["state"] == "spin"]
        self.give = next(
            e for e in self.events if e["state"] == "transfer" and e["approved"]
        )
        self.donor = 1 - self.give["side"]
        self.file = path
        self.sha = checksum(path)
        if self.sha != audit["sha256"] or max(audit["max_error"].values()) > 1e-9:
            raise ValueError("Motor replay missing or archive does not match")
        with np.load(path, allow_pickle=False) as z:
            self.q = z["q"]
            self.enc = z["encoders"][:, MOTORS[self.donor]]
            self.request = z["demand"][:, MOTORS[self.donor]]
            self.snap = z["camera_t"]
            self.wide = z["rgb"]
            self.windows = z["windows"][:, 0]
            self.crop = z["roi"]
            self.close = z["close_t"]
            self.near = z["close_rgb"]
        if len(self.q) != self.end + 1 or not 1 <= len(self.spins) <= 3:
            raise ValueError("Expected a continuous record with one to three attempts")
        if self.variation is None and len(self.spins) != 3:
            raise ValueError("The scheduled examples require three attempts")
        if self.variation is not None and (
            self.spins[-1]["t"] + self.spins[-1]["probe_ms"] + END != self.end
            or any(e["probe_ms"] for e in self.spins[1:])
            or sum(e["state"] == "transfer" for e in self.events) != 1
        ):
            raise ValueError("Expected a single transfer and contiguous attempts")
        d = cameras.d
        d.qpos[:] = self.q[self.spins[0]["t"]]
        mj.mj_kinematics(cameras.m, d)
        self.palm = pose(d, self.spins[0]["side"])
        self.trace = []
        for e, score in zip(self.spins, row["spin"], strict=True):
            t = e["t"] + e["probe_ms"]
            a = self.q[t : t + END + 1]
            _, _, radius, phase = views(cameras.m, a, e["side"], e["direction"])
            wrist = np.r_[12, ARMS[e["side"]]]
            drift = np.abs(a[:, wrist] - a[:1, wrist]).max(1) * 1000
            self.trace.append(
                (phase, np.minimum.accumulate(radius), np.maximum.accumulate(drift))
            )
            np.testing.assert_allclose(
                [phase[-1], radius.min(), drift.max()],
                [score["net"], score["min_radius"], score["wrist_mrad"]],
                rtol=0,
                atol=1e-10,
            )


def selection(root, group, pair):
    cfg = read(root / "protocol.json")
    rows = [json.loads(s) for s in (root / "results.jsonl").read_text().splitlines()]
    picked = [
        r for r in rows if r["case"]["group"] == group and r["case"]["pair"] == pair
    ]
    a, b = [r["case"] for r in picked]
    assert (
        a["sign"] == -1 and dict(a, sign=1, z=[a["z"][0], -a["z"][1], a["z"][2]]) == b
    )
    assert all(cfg["cases"][r["id"]] == r["case"] for r in picked)
    check = read(root / "audit.json")
    assert check["protocol_sha256"] == checksum(root / "protocol.json")
    return cfg, picked, {v["id"]: v for v in check["cases"]}


def text(im, x, y, content, size=23, color=INK, *, bold=False, right=False, mono=False):
    label(
        im,
        (x, y),
        content,
        size,
        color,
        "Bold" if bold else "Regular",
        anchor="rm" if right else "lm",
        mono=mono,
    )


def header(im, group, pair, case, t, end, freeze):
    title = {
        "drop": "松指掉笔后，重新从桌面拿起",
        "random": "随机交接，模型判断何时停",
    }.get(group, "同一外形，反向配重")
    mass, _, mu = case["z"]
    d = ImageDraw.Draw(im)
    d.rectangle((40, 29, 65, 35), fill=AQUA)
    text(
        im,
        79,
        31,
        f"ASTRA HAND   /   {group.upper()} {pair:02d}   /   MUJOCO",
        19,
        AQUA,
        mono=True,
    )
    text(im, 38, 85, title, 41, bold=True)
    text(
        im,
        744,
        38,
        f"两支笔同为 {mass:.2f} g   ·   摩擦系数 {mu:.3f}   ·   初始位置和方向相同",
        22,
        SUB,
    )
    text(
        im,
        744,
        84,
        "桌面起步   /   双手交接   /   固定手腕   /   连续五圈后停稳",
        25,
        INK,
        bold=True,
    )
    text(
        im,
        1878,
        34,
        "结束定格" if freeze else "1× 原速    ·    连续仿真",
        22,
        AMBER if freeze else AQUA,
        right=True,
    )
    text(
        im,
        1878,
        83,
        f"{t / 1000:06.3f} / {end / 1000:06.3f} s",
        28,
        mono=True,
        right=True,
    )


def sensor(im, left, top, clip, t, tint):
    """The most recent frame that had arrived at this controller tick."""
    clock = min(t, clip.end - 1)
    close = np.searchsorted(clip.close, clock - LAG, side="right") - 1
    crop = np.searchsorted(clip.windows, clock - DELAY, side="right") - 1
    wide = np.searchsorted(clip.snap, clock - DELAY, side="right") - 1
    d = ImageDraw.Draw(im)
    d.rectangle((left, top, left + 361, top + BODY[1] - 1), fill=PANE)
    if close >= 0:
        title = "交接区 RGB"
        stamp = int(clip.close[close])
        image = clip.near[close]
    elif crop >= 0 and clock - clip.windows[crop] <= 80:
        title = "桌面 RGB 裁剪"
        stamp = int(clip.windows[crop])
        image = clip.crop[crop]
    elif wide >= 0 and clock - clip.snap[wide] <= 80:
        title = "桌面 RGB"
        stamp = int(clip.snap[wide])
        image = clip.wide[wide]
    else:
        image = None
    if image is not None:
        text(im, left + 16, top + 27, title, 22, INK, bold=True)
        text(im, left + 346, top + 27, f"帧龄 {clock - stamp} ms", 20, tint, right=True)
        pic = Image.fromarray(image)
        pic.thumbnail((360, 270), Image.Resampling.LANCZOS)
        im.paste(pic, (left + (362 - pic.width) // 2, top + (382 - pic.height) // 2))
        text(im, left + 16, top + 351, "曝光时刻", 20, SUB)
        text(
            im,
            left + 346,
            top + 351,
            f"{stamp / 1000:.3f} s",
            22,
            INK,
            mono=True,
            right=True,
        )
        return
    hand = "左手" if clip.donor else "右手"
    text(im, left + 16, top + 27, hand + "编码器", 22, INK, bold=True)
    text(im, left + 346, top + 27, "1 kHz", 21, tint, mono=True, right=True)
    if clock == 0:
        text(im, left + 19, top + 191, "等待首个指令包", 20, SUB)
        return
    error = (clip.request[clock - 1] - clip.enc[clock]) * 1e3
    x = left + 31
    d.line((x - 4, top + 194, x + 300, top + 194), LINE, 2)
    scale = max(1.0, float(np.max(np.abs(error))))
    for j, e in enumerate(error):
        h = int(e * 94 / scale)
        x0 = x + j * 14
        y = top + 194
        d.rectangle(
            (x0, min(y, y - h), x0 + 8, max(y, y - h)), fill=tint if e > 0 else BLUE
        )
    text(im, left + 18, top + 72, "角差 · 按最大绝对值缩放", 20, SUB)
    text(im, left + 18, top + 308, "最大绝对值", 20, SUB)
    text(
        im,
        left + 346,
        top + 308,
        f"{np.abs(error).max():.1f} mrad",
        22,
        INK,
        right=True,
        mono=True,
    )
    text(im, left + 18, top + 350, "当前无新图像", 20, SUB)


def phase_name(clip, t):
    if t == clip.end:
        if clip.variation is not None:
            return f"结束定格  ·  {t / 1000:.3f} s"
        return "本场结束"
    if clip.row["drop_ms"] is not None and 0 <= t - clip.row["drop_ms"] < 320:
        return "注入故障 · 手指松开"
    active = [e for e in clip.events if e["t"] <= t]
    state = active[-1]["state"] if active else "seek"
    names = {
        "seek": "重新观察桌面" if t > 1000 else "观察桌面",
        "approach": "再次接近"
        if len([e for e in active if e["state"] == "approach"]) > 1
        else "接近笔身",
        "close": "合拢手指",
        "probe": "试提 8.5 mm",
        "lift": "抬起并检查夹持",
        "recover": "失握 · 撤手",
        "transfer": "送往交接区"
        if t < clip.give["let_go"] - clip.give["tighten_ms"]
        else "接收手合拢"
        if t < clip.give["let_go"]
        else "确认接稳 · 送笔手松开",
    }
    if state != "spin":
        return names.get(state, "检查是否仍握住")
    e = active[-1]
    d = t - e["t"] - e["probe_ms"]
    if d < 0:
        return "探测笔的响应"
    idx = 1 + clip.spins.index(e)
    if d < SETTLE:
        step = "调整起姿"
    elif d < SETTLE + 5 * PERIOD:
        step = f"第 {1 + (d - SETTLE) // PERIOD} 圈"
    else:
        step = "刹停"
    return f"尝试 {idx}  ·  {step}"


def metrics(im, left, top, clip, t, tint):
    d = ImageDraw.Draw(im)
    right = 1874
    text(im, left, top + 25, phase_name(clip, t), 25, tint, bold=True)
    d.line((left, top + 52, right, top + 52), LINE, 1)
    spins = [e for e in clip.spins if e["t"] <= t]
    j = len(spins) - 1
    settled = sum(t >= e["t"] + e["probe_ms"] + END for e in spins)
    if spins:
        e = spins[-1]
        dms = t - e["t"] - e["probe_ms"]
        if dms >= 0:
            estimate = (
                e["after" if dms >= SETTLE + PERIOD else "before"][1] * e["direction"]
            )
        else:
            estimate = None
        phase, radius, drift = (
            (x[dms] for x in clip.trace[j]) if dms >= 0 else (0, 0, 0)
        )
        values = [
            (
                "估计重心偏移",
                "待估计"
                if estimate is None
                else "未判断"
                if clip.variation is not None and estimate == 0
                else f"{estimate:+.2f} mm",
                INK,
            ),
            ("净转角", f"{phase:z.2f} 圈" if dms >= 0 else "待起转", INK),
            (
                "最小投影半径",
                f"{radius:.3f}" if dms >= 0 else "待起转",
                RED if dms >= 0 and radius <= 0.08 else INK,
            ),
            ("腰臂最大偏移", f"{drift:.2f} mrad" if dms >= 0 else "待起转", INK),
        ]
    else:
        height = (clip.q[t, NQ + 2] - DECK - 0.006) * 1000
        hand = "左 → 右" if clip.donor else "右 → 左"
        off = np.linalg.norm(clip.q[t, NQ : NQ + 2] - clip.q[0, NQ : NQ + 2]) * 1000
        values = [
            ("笔身升高", f"{height:z.1f} mm", INK),
            ("桌面方向位移", f"{off:.1f} mm", INK),
            ("交接方向", hand, INK),
            ("估计重心偏移", "待探测", SUB),
        ]
    for k, (title, value, color) in enumerate(values):
        y = top + 82 + 44 * k
        text(im, left, y, title, 21, SUB)
        text(im, right, y, value, 23, color, right=True)
    text(im, left, top + 268, "独立物理评分", 20, SUB)
    for k in range(3):
        x = left + k * 122
        done = k < settled
        ok = done and clip.row["spin"][k]["success"]
        color = (AQUA if ok else RED) if done else (INK if k == j else SUB)
        result = ("通过" if ok else "失败") if done else "进行" if k == j else "等待"
        if t == clip.end and not done:
            result = "未用"
        d.line((x, top + 296, x + 103, top + 296), color, 3)
        text(im, x, top + 326, f"{k + 1}  {result}", 22, color, bold=done)
    if settled:
        e = clip.spins[settled - 1]
        vote = e["forecast"]["approved"] and e["retained"]
        detail = f"第 {settled} 次观测器" + ("允许结束" if vote else "未确认成功")
    else:
        detail = "模型未见真实配重"
    text(im, left, top + 365, detail, 19, SUB)


def episode_row(im, y, clip, t, index, cameras):
    tint = (AQUA, AMBER)[index]
    t = min(t, clip.end)
    if t == clip.end and clip.last_frame is not None:
        body, detail = clip.last_frame
    else:
        body, detail = cameras.frame(clip, t)
        if t == clip.end:
            clip.last_frame = body, detail
    im.paste(body, (40, y))
    im.paste(detail, (422, y))
    d = ImageDraw.Draw(im)
    d.rectangle((40, y, 92, y + 42), fill=tint)
    text(im, 58, y + 20, ("A", "B")[index], 26, BG, bold=True, mono=True)
    value = clip.cfg["z"][1]
    d.rectangle((40, y + BODY[1] - 38, 412 - 1, y + BODY[1] - 1), fill=PANE)
    text(im, 53, y + BODY[1] - 19, "重心真值 · 蓝负黄正", 20, SUB)
    text(im, 397, y + BODY[1] - 19, f"{value:+.2f} mm", 22, tint, right=True, mono=True)
    sensor(im, 1126, y, clip, t, tint)
    metrics(im, 1512, y, clip, t, tint)


def grip_note(clips, t, finished):
    if finished:
        result = []
        for name, item in zip(("A", "B"), clips, strict=True):
            if item.row["confirmed_success"]:
                result.append(f"{name} 第 {len(item.spins)} 次转稳并获传感确认")
            else:
                result.append(
                    name
                    + (" 转稳，未获完整确认" if item.row["success"] else " 整场未通过")
                )
        return "，".join(result) + "。三次预算内，未重置手指和笔。"
    a, b = clips
    if t < a.give["t"]:
        return "两场从相同桌面位置开始。内部重心分别偏向蓝端和黄端，控制器只能看到图像与关节反馈。"
    if t < a.spins[0]["t"]:
        x, y, z, pitch, yaw = a.variation
        return f"两场共用随机交接目标。三轴偏移 {x:+.2f}、{y:+.2f}、{z:+.2f} mm，倾角 {pitch:+.2f}°、{yaw:+.2f}°。"
    if t < min(a.end, b.end):
        if t < a.spins[0]["t"] + 800:
            return "交接后探测 80 ms。若三帧中少于两帧可见完整端点，暂不判断配重方向。"
        return "首圈结束后更新重心估计。即使净转角接近五圈，每圈中笔轴投影半径仍须始终大于 0.08。"
    first, other, label = (a, b, "A") if a.end <= b.end else (b, a, "B")
    done = sum(t >= e["t"] + e["probe_ms"] + END for e in other.spins)
    later = "B" if label == "A" else "A"
    message = f"{label} 在 {first.end / 1000:.3f} s 结束并定格。"
    if done:
        prior = other.row["spin"][done - 1]
        if prior["min_radius"] <= 0.08:
            return (
                message
                + f"{later} 第 {done} 次最小投影半径 {prior['min_radius']:.3f}，低于 0.08，继续持笔重试。"
            )
    return message + f"{later} 仍在原握姿上继续，沿用上次估计。"


def note(clips, t, finished):
    clip = clips[0]
    if clip.variation is not None:
        return grip_note(clips, t, finished)
    if finished:
        result = []
        for name, item in zip(("A", "B"), clips, strict=True):
            passed = [
                str(i + 1) for i, v in enumerate(item.row["spin"]) if v["success"]
            ]
            if not item.row["safe"]:
                result.append(name + " 全程有越界")
            elif passed:
                result.append(name + " 第 " + "、".join(passed) + " 次通过")
            else:
                result.append(name + " 三次均未通过")
        approved = [
            str(i + 1)
            for i in range(3)
            if all(
                c.spins[i]["retained"] and c.spins[i]["forecast"]["approved"]
                for c in clips
            )
        ]
        extra = (
            "两支笔均获结束许可的轮次为第 " + "、".join(approved) + " 次。"
            if approved
            else "没有同时获得传感结束许可的轮次。"
        )
        return "，".join(result) + "。" + extra
    if t < clip.give["t"]:
        if clip.row["drop_ms"] and t >= clip.row["drop_ms"]:
            return "电机端强制松指 320 ms。笔自由落回桌面，机器人撤手、重拍、重新抓取。"
        return "上下两场只改变内部配重方向。真实重心仅用于此处对照，控制器只看图像与关节反馈。"
    if t < clip.spins[0]["t"]:
        return "接收手两侧连续受载至少 12 ms，另有两帧稳定近景，送笔手才允许松开。"
    if t < clip.spins[1]["t"]:
        return "净转角接近五圈仍可能失败。任一圈转角不足或单位笔轴的投影半径降至 0.08 都不通过。"
    if t < clip.spins[2]["t"]:
        return (
            "在上一轮结束的握姿上继续，保留第一圈更新的估计。没有放回桌面或重设手指。"
        )
    return "只要还握着笔，本组就继续测试重复表现。传感器给出的结束许可仅作记录。"


def compose(clips, cameras, t, end, freeze=False):
    im = Image.new("RGB", (W, H), BG)
    case = clips[0].cfg
    group = "random" if clips[0].variation is not None else case["group"]
    header(im, group, case["pair"], case, t, end, freeze)
    for k, y in enumerate((133, 539)):
        episode_row(im, y, clips[k], t, k, cameras)
    d = ImageDraw.Draw(im)
    x = 40 + round(1840 * t / end)
    d.rectangle((40, 949, 1879, 953), fill=LINE)
    d.rectangle((40, 949, x, 953), fill=AQUA)
    markers = max(clips, key=lambda c: len(c.spins))
    for e in (markers.give, *markers.spins):
        x = 40 + round(1840 * e["t"] / end)
        d.line((x, 944, x, 957), INK, 2)
    text(im, 40, 993, note(clips, t, freeze), 24, INK, bold=True)
    text(
        im,
        40,
        1040,
        "整机与特写为离线观察机位    /    右侧显示控制器收到的图像或关节角差",
        21,
        SUB,
    )
    text(im, 1879, 1040, "物理步长 0.5 ms    /    指令包 1 ms", 21, SUB, right=True)
    return im


def render(clips, cameras, out, fps, group, preview):
    end = max(v.end for v in clips)
    if preview:
        for stamp in preview:
            im = compose(clips, cameras, min(stamp, end), end, stamp > end)
            im.save(out / f"preview_{group}_{stamp}.jpg", quality=94)
        return
    target = out / f"desk_{group}.mp4"
    partial = target.with_suffix(".partial.mp4")
    times = [*range(0, end, 1000 // fps), end]
    tail = fps * 3
    command = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-threads",
        "1",
        "-filter_threads",
        "1",
        "-preset",
        "fast",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-an",
        str(partial),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as stream:
        try:
            for j, t in enumerate(times):
                result = compose(clips, cameras, t, end, t == end)
                raw = result.tobytes()
                stream.stdin.write(raw)
                if j % 50 == 0:
                    print(group, j, len(times), t, flush=True)
                if 0 <= t - clips[0].spins[0]["t"] - 1640 < 1000 // fps:
                    result.save(out / f"desk_{group}.jpg", quality=93)
            for _ in range(tail - 1):
                stream.stdin.write(raw)
        finally:
            stream.stdin.close()
        if stream.wait():
            raise RuntimeError("ffmpeg failed")
    os.replace(partial, target)
    dump(
        target.with_suffix(".json"),
        {
            "group": group,
            **(
                {
                    "study": "grips/random",
                    "case_group": "opposite",
                    "grip_delta_mm_deg": clips[0].variation,
                    "clock": "Each row shows min(source_ms, end_ms). The earlier finish is labelled and held.",
                }
                if group == "random"
                else {}
            ),
            "selection": "First recorded opposite-ballast pair in this group. No retakes.",
            "speed": 1,
            "fps": fps,
            "source_ms": times,
            "end_hold_frames": tail,
            "frames": len(times) + tail - 1,
            "sources": [
                {
                    "id": c.row["id"],
                    "archive": c.file.name,
                    "sha256": c.sha,
                    "end_ms": c.end,
                    **(
                        {
                            "sensor_ended": c.row["sensor_stop"],
                            "confirmed_success": c.row["confirmed_success"],
                            "min_radius": [s["min_radius"] for s in c.row["spin"]],
                            "first_probe_frames": c.spins[0]["probe_valid"],
                        }
                        if group == "random"
                        else {}
                    ),
                    "pass": [s["success"] for s in c.row["spin"]],
                    "sensor_stop": [
                        e["retained"] and e["forecast"]["approved"] for e in c.spins
                    ],
                }
                for c in clips
            ],
            "sha256": checksum(target),
        },
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--desk", type=Path, default=OUT / "desk")
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--group", choices=COMPARISONS, default="mixed")
    p.add_argument("--fps", type=int, choices=(25, 50), default=50)
    p.add_argument("--preview", type=int, nargs="+")
    opt = p.parse_args()
    opt.out.mkdir(parents=True, exist_ok=True)
    random = opt.group == "random"
    cfg, rows, checks = selection(opt.desk, "opposite" if random else opt.group, 0)
    delta = None
    if random:
        assert cfg["seed"] == 39102853 and cfg["grip_seed"] == 39102854
        assert cfg["stop_on_confidence"]
        delta = cfg["grip_delta_mm_deg"][0]
    cameras = Cameras(cfg["moving"])
    try:
        clips = [
            Clip(
                opt.desk / checks[r["id"]]["archive"],
                r,
                checks[r["id"]],
                cameras,
                delta,
            )
            for r in rows
        ]
        render(clips, cameras, opt.out, opt.fps, opt.group, opt.preview)
    finally:
        cameras.close()


if __name__ == "__main__":
    main()
