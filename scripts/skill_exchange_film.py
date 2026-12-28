"""Film the full desk-to-rim motion at simulation speed, using raw dynamics."""

import argparse
import json
from pathlib import Path

import numpy as np
from lab_movie import AMBER, BG, MINT, MUTED, PANEL, RULE, layout
from PIL import Image
from skill_entry import sha
from skill_film import Studio, encode, ramp
from skill_handoff import crop
from skill_world import OUT, Sample, desk
from t800_dual import NQ


class Record:
    dual = True

    def __init__(self, source):
        self.report = report = json.loads(source.with_suffix(".json").read_text())
        self.times = report["times_ms"]
        self.score = report["score"]
        self.sample = Sample(**report["sample"])
        self.policy = report["policy"]
        self.entry = self.policy["pickup"]
        with np.load(source.with_suffix(".npz")) as data:
            self.n = round(0.001 / float(data["dt"]))
            self.q = data["qpos"]
            self.rgb = data["rgb"]
            self.ms = data["camera_ms"]
            self.force = data["force"]
        assert self.q.shape == (self.n * self.times["end"] + 1, NQ + 7)
        assert self.force.shape == (len(self.q) - 1, 7)
        assert sha(self.q) == self.score["state_sha256"]
        assert sha(self.rgb) == self.score["camera_sha256"]
        self.cycle = self.score.get("return", self.score)
        self.first = self.cycle.get("handoff", self.cycle)
        self.photos = (
            self.entry["images"]
            + self.policy["wrist"]
            + self.policy.get("return", [])
            + self.policy.get("demo", [])
        )
        assert [p["ms"] for p in self.photos] == self.ms.tolist()
        self.center = desk(self.q[:: self.n, NQ : NQ + 3]) - [0, 0, self.sample.height]

    def verify_audit(self, path):
        audit = json.loads(path.read_text())
        assert self.report == audit["report"]
        digests = audit["audit"]["reconstructed"]
        for key, values in (("qpos", self.q), ("rgb", self.rgb), ("force", self.force)):
            assert sha(values) == digests[key]

    def latest(self, ms):
        return next(
            (
                j
                for j in reversed(range(len(self.photos)))
                if self.photos[j]["used_ms"] <= ms
            ),
            None,
        )


def angle(rec, ms):
    t = rec.times
    here = rec.center[ms]
    x, y, _ = rec.center[0]
    if ms < 1080:
        return [0.35 * x, 0.45 * y, 20], -70, 47, 260
    if ms < t.get("withdraw", np.inf) + 150:
        return [x * 0.49, y, 16], 30, 45, 110 + 0.5 * x
    if ms < t.get("pinch", np.inf) + 520:
        return [-36, y * 0.5, 16], -71, 32, 180
    if ms < t.get("present", np.inf):
        return here + [-9, 0, 1], -83, 7, 62
    if ms < t.get("transfer", np.inf):
        return here + [-22, 0, -3], -66, 30, 125
    if ms < t.get("align_left", np.inf) + 330:
        return [28, 155, 184], -18, 9, 487
    if ms < t.get("rim", np.inf) + 100:
        return here + [0, 0, 10], -1, 36, 166
    if ms < t.get("back", np.inf) + 175:
        a = ramp(ms, t["rim"] + 480, t.get("back", t["end"]))
        return here + [0, 0, 1], 2 + 19 * a, 15 - 13 * a, 78
    if ms < t.get("restore", np.inf) + 320:
        return here + [0, 0, 26], 13, 11, 213
    if ms < t.get("ret_wait", np.inf):
        return here + [0, 0, 8], -96, -24, 116
    if ms < t.get("ret_aim", np.inf):
        a = ramp(ms, t["ret_wait"], t.get("ret_aim", t["end"]))
        return here + [0, 0, 6], -92, 6 - 22 * a, 206 - 55 * a
    if ms < t.get("ret_away", np.inf):
        a = ramp(ms, t["ret_aim"], t.get("ret_open", t["end"]))
        return here + [0, 0, 2], 66 - 3 * a, 12, 110 - 34 * a
    if ms < t.get("ret_back", np.inf):
        return here + [0, 0, 5], -92, 12, 184
    if ms < t.get("demo_align", np.inf):
        return here + [0, 0, 6], -92, -20, 114
    if ms < t.get("demo_rim", np.inf):
        return here + [0, 0, 6], -92, 12, 193
    if ms < t.get("demo_show", np.inf):
        return here + [0, 0, 2], 64, 12, 86
    return here + [0, 0, 8], -96, -24, 142


def stage(rec, ms):
    t = rec.times
    log = rec.policy
    if not rec.score["passed"] and ms >= t["end"] - 460:
        return "未通过", rec.score["failures"][0]
    if ms < t.get("reach", np.inf):
        return "定位", "由桌边和币缘估计初始位置"
    if ms < t.get("align", np.inf):
        return "靠近", "右手食指和中指接近硬币后缘"
    if ms < t.get("withdraw", np.inf):
        if t.get("uncover", np.inf) <= ms < t.get("reseat", np.inf):
            return "重新观察", "抬起手指，重新测量币心位置"
        return "推进", "由俯视图和手指关节回读修正动作"
    if ms < t.get("turn", np.inf):
        return "松手", "卸力后退出桌沿"
    if ms < t.get("pinch", np.inf):
        return "转腕", "先看清币心距桌沿的距离"
    if ms < t.get("proof", np.inf):
        return "右手夹面", "食指伸到硬币下方，拇指从上方闭合"
    if ms < t.get("present", np.inf):
        return "试提", "向外和向上各移动 12 mm，检查硬币是否跟随"
    if ms < t.get("transfer", np.inf):
        return "右手持币", "继续上移 63 mm，横移到中线并保持"
    if ms < t.get("align_left", np.inf):
        return "送到左手", "右手保持夹持，左手张开等待"
    if ms < t.get("trim", np.inf):
        return "左手靠近", "两指对准币缘，从左腕观察部分遮挡的轮廓"
    if ms < t.get("rim", np.inf):
        shift = np.linalg.norm(log["shift_mm"])
        return "对准", f"左腕估计币心偏差 {shift:.2f} mm，修正左臂" if log[
            "correct"
        ] else "保持左臂，重拍两帧"
    if ms < t.get("open", np.inf):
        return "左手夹边", "闭合后核对两帧币缘轮廓和拇食指间距"
    if ms < t.get("back", np.inf):
        return "右手松开", "左手接稳后，右手拇指和食指分开"
    if ms < t.get("restore", np.inf):
        return "左手持币", "右手完全撤开，左腕再次识别币面"
    if ms < t.get("ret_wait", t["end"]) - 560:
        return "回到交接点", "左臂移到原双手演示的交接位置"
    if ms < t.get("ret_wait", np.inf):
        return (
            "左手持稳",
            f"币心距交接点 {rec.first['error_mm']:.2f} mm，法向偏差 {rec.first['normal_deg']:.2f}°",
        )
    if ms < t.get("ret_align", np.inf):
        return "换指位", "左手保持夹边，右手张开并换到另一条直径"
    if ms < t.get("ret_aim", np.inf):
        return "右手接近", "用双腕同一时刻的画面估计右手夹点偏移"
    if ms < t.get("ret_rim", np.inf):
        shift = np.linalg.norm(log["return_shift_mm"])
        tilt = log.get("tilt", {}).get("applied_deg", 0)
        if tilt:
            return "双目校正", f"移动夹点 {shift:.2f} mm，绕估计币心转腕 {tilt:+.2f}°"
        return "双目校正", f"右臂按估计的 {shift:.2f} mm 偏移调整，再看两帧"
    if ms < t.get("ret_open", np.inf):
        return "右手夹边", "检查双腕图像和右手指距，左手继续承重"
    if ms < t.get("ret_away", np.inf):
        return "左手松开", "确认右手夹稳，左手拇指和食指分开"
    if ms < t.get("ret_back", np.inf):
        return "左手退回", "左手退出，回到原演示中的等候位置"
    if ms < t.get("ready", np.inf):
        return "恢复起姿", "右手夹着币缘回到原演示的发币位置"
    if ms < t.get("demo_align", np.inf):
        return "起姿复核", "保持 200 ms，核对右腕图像和关节读数"
    if ms < t.get("demo_rim", np.inf):
        if ms >= t.get("demo_fit", np.inf):
            shift = np.linalg.norm(log["demo_align_mm"])
            return "双目校正", f"按测得的 {shift:.2f} mm 偏移调整左臂，再看两帧"
        return "再次接近", "从原演示右手起姿继续，左手再次接近"
    if ms < t.get("demo_open", np.inf):
        if ms >= t.get("demo_settle", np.inf):
            return "复查指距", "保持四指夹紧，等待 150 ms 并重拍"
        if "left_brake" in log:
            lead = log["left_brake"]["lead_ms"]
            return "左手再夹", f"用关节读数预估 {lead:g} ms 后的指距，临近币缘时减力"
        return "左手再夹", "双腕分别观察，左手沿币缘合拢"
    if ms < t.get("demo_show", np.inf):
        return "右手松开", "左手接稳后，再次松开右手"
    return "左手展示", "右手撤回，左手将同一枚硬币带离交接点"


def frame(view, ms):
    rec = view.rec
    t = rec.times
    im = Image.new("RGB", (1600, 900), BG)
    draw, put = layout(im)
    title = "从桌面到币缘交接"
    if "return" in rec.policy:
        title = "从桌面取币再回传" if "demo" not in rec.policy else "取币与三次交接"
    put(36, 54, title, 39, face="bold")
    subject = "从桌面取币" if "demo" in rec.policy else "一枚自由硬币"
    if "left_brake" in rec.policy and rec.policy.get("orient"):
        subject = "转腕与闭合制动"
    put(404, 60, subject + "    /    连续动力学    /    实速", 24, MUTED)
    put(1564, 58, "T800 PRO   /   2 × WAVE 01    ·    MuJoCo", 22, MUTED, "mono", "rm")
    im.paste(view.image(ms, *angle(rec, ms)), (36, 110))
    left, right = 1136, 1564
    idx = rec.latest(ms)
    wrist = idx is not None and "stage" in rec.photos[idx]
    photo = rec.photos[idx] if idx is not None else None
    dual = wrist and (
        photo["stage"].startswith(("ret_", "demo_")) or photo["stage"] == "ready"
    )
    stereo = dual and len(photo["reading"]) == 2
    right_hand = dual and not photo["stage"].startswith("demo_")
    label = "俯视最近一帧"
    if wrist:
        label = "右腕最近一帧" if right_hand else "左腕最近一帧"
    if stereo:
        label = "双腕同步图像"
    put(left, 126, label, 23, face="bold")
    draw.rectangle((left, 162, right, 504), PANEL)
    if idx is None:
        put(1350, 323, "等待首组图像", 22, MUTED, anchor="mm")
    else:
        put(
            right,
            126,
            f"RGB  {rec.ms[idx] / 1000:.2f} s",
            20,
            AMBER if wrist else MINT,
            "mono",
            "rm",
        )
        rgb = rec.rgb[idx]
        if dual:
            a, b = np.split(rgb.transpose(1, 0, 2), 2, axis=0)
        if stereo:
            for j, (image, side, color) in enumerate(
                ((a, "左腕", AMBER), (b, "右腕", MINT))
            ):
                x = left + j * 218
                im.paste(
                    Image.fromarray(image).resize((210, 131), Image.Resampling.LANCZOS),
                    (x, 162),
                )
                put(x + 105, 320, side, 21, color, anchor="mm")
            if "fit" in photo and photo["fit"]["accepted"]:
                side = "right" if right_hand else "left"
                distance = np.linalg.norm(photo["fit"]["slot_error_mm"][side])
                put(left + 15, 384, "币心与夹点偏差", 21)
                put(right - 15, 385, f"{distance:.2f} mm", 25, MINT, "mono", "rm")
            elif photo["comparison"]["accepted"]:
                put(left + 15, 384, "双腕币心估计之差", 21)
                put(
                    right - 15,
                    385,
                    f"{photo['comparison']['center_difference_mm']:.2f} mm",
                    25,
                    MINT,
                    "mono",
                    "rm",
                )
        else:
            if dual:
                rgb = b if right_hand else a
            small = Image.fromarray(crop(rgb) if wrist else rgb)
            im.paste(
                small.resize((428, 268 if wrist else 342), Image.Resampling.LANCZOS),
                (left, 162),
            )
        if wrist:
            put(left + 15, 466, "右手指距" if right_hand else "左手指距", 22)
            put(
                right - 15,
                467,
                f"{photo['gap_mm']:.2f} mm",
                25,
                MINT if right_hand else AMBER,
                "mono",
                "rm",
            )
    put(left, 545, "指腹法向力", 23, face="bold")
    put(right, 545, "离线核算", 20, MUTED, anchor="rm")
    k = ms * rec.n
    values = rec.force[max(0, k - 5 * rec.n) : k].mean(0) if k else np.zeros(7)
    hand = [("右拇指", 1, MINT), ("右食指", 2, MINT)]
    if ms < t.get("turn", np.inf):
        hand += [("右中指", 4, MINT), ("桌面", 0, MUTED)]
    else:
        hand += [("左拇指", 5, AMBER), ("左食指", 6, AMBER)]
    for j, (label, channel, color) in enumerate(hand):
        y = 594 + j * 44
        force = values[channel]
        put(left, y, label, 21)
        x = left + 87
        draw.rectangle((x, y - 4, x + 217, y + 4), RULE)
        if force > 0.005:
            draw.rectangle(
                (x, y - 4, x + round(217 * min(force / 1.6, 1)), y + 4), color
            )
        put(right, y, f"{force:4.2f} N", 22, color, "mono", "rm")
    draw.line((left, 766, right, 766), fill=RULE, width=2)
    if ms < t.get("transfer", np.inf):
        field = "净抬升"
        value = f"{rec.center[ms, 2] - rec.center[0, 2]:.1f} mm"
    else:
        field = "四指连续共夹"
        event = rec.first
        if ms >= t.get("demo_align", np.inf):
            field = "第三次共夹"
            event = rec.score
        elif ms >= t.get("ret_wait", np.inf):
            field = "回传共夹"
            event = rec.cycle
        a, b = event["shared_window_ms"]
        value = f"{max(0, min(ms, b) - a):.1f} ms"
    put(left, 815, field, 23, face="bold")
    put(right, 816, value, 32, MINT if field == "净抬升" else AMBER, "mono", "rm")
    color = (
        MINT
        if ms < t.get("align_left", np.inf)
        or t.get("ret_wait", np.inf) <= ms < t.get("demo_align", np.inf)
        else AMBER
    )
    draw.rectangle((36, 751, 1107, 755), RULE)
    draw.rectangle((36, 751, 36 + round(1071 * ms / t["end"]), 755), color)
    name, caption = stage(rec, ms)
    put(36, 812, name, 31, color, "bold")
    put(218, 814, caption, 22)
    put(1108, 814, f"1x   {ms / 1000:.2f} s", 23, MUTED, "mono", "rm")
    return im


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--record", type=Path, default=OUT / "exchange/demo/nominal_servo.json"
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--audit",
        type=Path,
        help="require a matching physical replay and contact digest",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preview", action="store_true")
    mode.add_argument(
        "--still-ms", type=int, help="save one exact simulation time as a PNG"
    )
    args = parser.parse_args()
    if args.out is None:
        name = "handoff" if args.record.stem == "nominal_servo" else args.record.stem
        args.out = OUT / "film" / (name + ".mp4")
    args.out.parent.mkdir(exist_ok=True, parents=True)
    rec = Record(args.record)
    if args.audit:
        rec.verify_audit(args.audit)
    if args.still_ms is not None and not 0 <= args.still_ms <= rec.times["end"]:
        parser.error("--still-ms must fall within the recorded trajectory")
    view = Studio(rec)
    view.m.vis.map.znear = 0.013
    view.m.vis.headlight.ambient[:] = [0.40, 0.435, 0.475]
    try:
        if args.still_ms is not None:
            frame(view, args.still_ms).save(args.out.with_suffix(".png"))
            return
        if args.preview:
            samples = sorted(
                set(
                    [530, 1710, 2310]
                    + [
                        rec.times[key] + offset
                        for key, offset in (
                            ("turn", 230),
                            ("proof", 160),
                            ("present", 1010),
                            ("transfer", 80),
                            ("transfer", 1410),
                            ("align_left", 532),
                            ("rim", 0),
                            ("rim", 742),
                            ("open", 250),
                            ("back", 370),
                            ("restore", 400),
                            ("ret_wait", 450),
                            ("ret_align", 700),
                            ("ret_aim", 410),
                            ("ret_rim", 640),
                            ("ret_open", 70),
                            ("ret_away", 560),
                            ("ready", 50),
                            ("demo_align", 440),
                            ("demo_rim", 610),
                            ("demo_open", 30),
                            ("demo_show", 1250),
                            ("end", 0),
                        )
                        if key in rec.times
                    ]
                )
            )
            grid = Image.new("RGB", (1440, 270 * ((len(samples) + 2) // 3)), BG)
            for i, ms in enumerate(samples):
                if ms > rec.times["end"]:
                    continue
                grid.paste(
                    frame(view, ms).resize((480, 270), Image.Resampling.LANCZOS),
                    ((i % 3) * 480, i // 3 * 270),
                )
            grid.save(args.out.with_suffix(".jpg"), quality=95)
            return
        end = rec.times["end"]
        with encode(args.out) as stream:
            for j, ms in enumerate(range(end % 40, end + 1, 40), 1):
                stream.write(frame(view, ms).tobytes())
                if not j % 25:
                    print(j, ms, flush=True)
        print(args.out, j, flush=True)
    finally:
        view.close()


if __name__ == "__main__":
    main()
