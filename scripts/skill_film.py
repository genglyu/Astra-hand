"""Render paired trials or any saved pickup, including early stops, from recorded dynamics."""

import argparse
import json
import subprocess
from contextlib import contextmanager
from itertools import pairwise
from pathlib import Path

import mujoco as mj
import numpy as np
from lab_movie import AMBER, BG, MINT, MUTED, PANEL, RULE, layout
from PIL import Image
from skill_entry import sha
from skill_world import OUT, Sample, W, build, desk, world


class Recording:
    def __init__(self, path, *, single=False):
        self.single = single
        self.report = json.loads(path.with_suffix(".json").read_text())
        self.times = self.report["times_ms"]
        self.sample = Sample(**self.report["sample"])
        self.score = self.report["score"]
        with np.load(path.with_suffix(".npz")) as src:
            self.q = src["qpos"]
            assert sha(self.q) == self.score["state_sha256"]
            self.n = round(0.001 / float(src["dt"]))
            self.force = src["force"]
            self.rgb = src["rgb"]
            self.ms = src["camera_ms"]
        assert len(self.q) == self.n * self.times["end"] + 1
        assert sha(self.rgb) == self.score["camera_sha256"]
        self.exposures = self.report["policy"]["images"]
        if not self.exposures and self.report["policy"]["outcome"] == "no_desk":
            self.exposures = [
                {"ms": int(ms), "used_ms": self.times["end"]} for ms in self.ms
            ]
        assert [f["ms"] for f in self.exposures] == self.ms.tolist()
        self.card = self.sample.kind == "card"
        self.mode = self.report["policy"]["mode"]
        self.recovery = not self.card and self.mode in ("guard", "push")
        self.dist = desk(self.q[:: self.n, 58:61])[:, 0]
        self.color = MINT if self.card or self.mode == "push" else AMBER
        self.lift = desk(self.q[:: self.n, 58:61])[:, 2] - desk(self.q[0, 58:61])[2]


class Studio:
    """Independent audit view. Physical qpos are never edited or interpolated."""

    def __init__(self, rec, size=(1072, 628)):
        self.rec = rec
        self.m = m = build(
            rec.sample, visual=True, backdrop=True, dual=getattr(rec, "dual", False)
        )
        self.d = mj.MjData(m)
        m.vis.global_.offwidth, m.vis.global_.offheight = size
        m.vis.global_.fovy = 22.0
        m.vis.quality.offsamples = 4
        m.vis.quality.shadowsize = 2048
        m.vis.map.znear = 0.003
        m.vis.map.zfar = 2.5
        m.vis.map.shadowclip = 0.21
        m.vis.headlight.ambient[:] = [0.35, 0.38, 0.43]
        m.vis.headlight.diffuse[:] = [0.27, 0.28, 0.29]
        m.vis.headlight.specular[:] = 0.07
        m.geom("floor").rgba[:] = [0.085, 0.125, 0.17, 1.0]
        m.geom("surface").rgba[:] = [0.075, 0.26, 0.28, 1.0]
        self.opt = mj.MjvOption()
        self.opt.geomgroup[3:] = 0
        self.opt.sitegroup[:] = 0
        self.cam = mj.MjvCamera()
        self.r = mj.Renderer(m, width=size[0], height=size[1])

    def light(self, xyz, aim, intensity, shadow):
        scene = self.r.scene
        light = scene.lights[scene.nlight]
        scene.nlight += 1
        light.type = mj.mjtLightType.mjLIGHT_DIRECTIONAL
        light.pos[:] = world(xyz)
        v = world(aim) - world(xyz)
        light.dir[:] = v / np.linalg.norm(v)
        light.castshadow = shadow
        light.ambient[:] = 0.0
        light.diffuse[:] = intensity
        light.specular[:] = np.asarray(intensity) * 0.3
        light.attenuation[:] = [1.0, 0.0, 0.0]
        light.headlight = False
        light.texid = -1
        light.cutoff = 45.0

    def image(self, ms, aim, angle, elevation, span):
        cam = self.cam
        cam.lookat[:] = world(np.r_[aim] + [0.0, 0.0, self.rec.sample.height])
        cam.distance = span * 0.0005 / np.tan(np.deg2rad(self.m.vis.global_.fovy / 2))
        cam.azimuth = 180 + np.degrees(np.arctan2(W[1, 0], W[0, 0])) + angle
        cam.elevation = -elevation
        self.d.qpos[:] = self.rec.q[round(ms * self.rec.n)]
        mj.mj_fwdPosition(self.m, self.d)
        self.r.update_scene(self.d, camera=cam, scene_option=self.opt)
        self.light([200.0, -240.0, 620.0], aim, [0.55, 0.51, 0.46], True)
        self.light([-320.0, 400.0, 290.0], aim, [0.16, 0.24, 0.31], False)
        return Image.fromarray(self.r.render())

    def close(self):
        self.r.close()


def ramp(ms, a, b):
    t = np.clip((ms - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def shot(rec, ms):
    """Camera cuts and movements in the independent side view only."""
    t = rec.times
    x, y, _ = rec.score["initial_mm"]
    if rec.single:
        # This view is for offline inspection. Follow the recorded body even
        # on a failed trial and never assume a later stage was reached.
        center = desk(rec.q[ms * rec.n, 58:61]) - [0, 0, rec.sample.height]
        if ms < 1100:
            return [0.42 * x, 0.5 * y, 18], -77, 49, 265
        if ms < t.get("withdraw", np.inf):
            return center + [4, 0, 9], 35, 42, 142 if rec.card else 92
        if ms < t.get("pinch", np.inf) + 580:
            return center + [-33, 0, 15], -72, 33, 166
        if ms < t.get("present", np.inf):
            return center + [-9, 0, 0], -84, 9, 85 if rec.card else 60
        return center + [-13, 0, -5], -62, 35, 137 if rec.card else 101
    if rec.recovery:
        if ms < 1060:
            return [61, y * 0.55, 19], -78, 47, 258
        if rec.mode == "guard":
            a = ramp(ms, 2530, 3200)
            return [x - 13 - 14 * a, y, 10], 40, 40, 91 + 42 * a
        if ms < 2180:
            return [x + 4, y, 11], 23, 31, 82
        if ms < t["uncover"] + 100:
            return [120, y, 17], 45, 42, 169
        if ms < t["withdraw"] + 250:
            return [41, y, 11], 34, 39, 114
    w, p, h, f = (t[k] for k in ("withdraw", "pinch", "proof", "present"))
    if ms < 1000:
        return [0.26 * x, 0.65 * y, 15], -72, 45, 248
    if ms < w + 270:
        # Keep both endpoints inside one stationary shot, so slide is visible.
        return (
            [0.48 * x, 0.5 * y, 14],
            42,
            46,
            max(
                160 if rec.card else 112,
                (np.hypot(x, y) + (110 if rec.card else 72)) * 0.67,
            )
            + 0.8 * max(y, 0),
        )
    if ms < p + 630:
        a = ramp(ms, w + 270, p)
        b = ramp(ms, p, p + 630)
        return (
            [-24 - 18 * a + 26 * b, 0, 28 - 29 * a],
            -72 + 5 * a - 9 * b,
            42 - 23 * a - 4 * b,
            192 - 38 * a - 45 * b,
        )
    if ms < f:
        a = ramp(ms, h, h + 320)
        return (
            [-9 - 12 * a, y if rec.recovery else 0, 12 * a],
            -85,
            7,
            77 if rec.card else 58,
        )
    a = ramp(ms, f, t["end"] - 600)
    return (
        [-22 - 33 * a, y * (1 - a) if rec.recovery else 0, 9 + 58 * a],
        -70 + 12 * a,
        33 + 5 * a,
        134 if rec.card else 105,
    )


def recorded_stage(rec, ms):
    """Look up actual block start times, including a possible second stroke."""
    t = rec.times
    log = rec.report["policy"]
    if not rec.score["passed"] and ms >= t["end"] - 500:
        return "未通过", f"离线判定    {rec.score['failures'][0]}"
    if ms >= t.get("present", np.inf) and ms >= t["end"] - 600:
        return "持稳", "保持 600 ms，检查道具是否跟随"
    windows = log.get("push_windows_ms", [])
    if len(windows) > 1 and windows[1][0] <= ms < windows[1][1]:
        return "继续推进", "从两帧图像测得的位置继续向桌边推进"
    stage = max((key for key in t if key != "end" and t[key] <= ms), key=t.get)
    return {
        "seek": ("观察", "估计桌面位置并识别道具"),
        "reach": ("接近", "靠近硬币后缘" if windows else "将食指移向道具中心"),
        "align": ("对准", "食指和中指靠近币缘"),
        "probe": ("试拖", "由图像判断道具是否跟随指腹"),
        "drag": ("双指推进", "观察指缝内的币缘")
        if windows
        else ("单指拖动", "将道具向桌边移动"),
        "brake": ("减速", "停止本次移动"),
        "uncover": ("重新观察", "抬起手指，让出视野"),
        "reseat": ("再接触", "根据道具当前位置重新对准"),
        "withdraw": ("撤手", "松开道具，退回桌沿外"),
        "turn": ("翻腕", "观察道具露出桌边的长度"),
        "pinch": ("夹取", "食指从下方托住，拇指闭合"),
        "proof": ("试提", "向外和向上各移动 12 mm"),
        "present": ("抬起", "继续向上移动 63 mm"),
    }[stage]


def subtitle(rec, ms):
    t = rec.times
    if rec.single:
        return recorded_stage(rec, ms)
    if ms < t["reach"]:
        return "定位桌面", "用三条桌边估计桌高和相机偏移"
    if rec.mode == "guard":
        if ms < t["probe"]:
            return "落指", "食指移向币面，逐渐下压"
        if ms < t["brake"]:
            return "试拖", "比较币缘和指腹的位移"
        probe = rec.report["policy"]["probe"]
        tip = probe["tip_progress_mm"][-1]
        coin = probe["progress_mm"][-1]
        return "撤手", f"指腹移了 {tip:.2f} mm，视觉估计硬币只移了 {coin:.2f} mm"
    if rec.mode == "push":
        if ms < t["align"]:
            return "靠近", "将食指与中指分放在硬币后缘两侧"
        if ms < t["brake"]:
            return "双指推进", "从指缝观察币缘，每 2 ms 根据关节偏差修正手指"
        if ms < t["reseat"]:
            return "重新定位", "后缘接触偏移，抬指看清硬币当前位置"
        if ms < rec.report["policy"]["push_windows_ms"][1][0]:
            x = rec.report["policy"]["relock"]["xy_mm"][0]
            return "再接触", f"币心距桌沿 {x:.1f} mm，两指再次靠向后缘"
        if ms < t["withdraw"]:
            return "继续推进", "预测滑动，修正币心距桌沿的距离"
    if ms < t["drag"]:
        return "落指", "根据两帧图像接近中心，用关节偏差确认下压"
    if ms < t["withdraw"]:
        return "单指拖动", "由图像和指尖位置预测相对滑动，修正落点"
    if ms < t["turn"]:
        return (
            "释放",
            "食指与中指完全离开硬币" if rec.recovery else "卸去压力，食指抬离桌面",
        )
    if ms < t["pinch"]:
        return "翻腕", "再次测量道具位置，检查桌边伸出的长度"
    if ms < t["proof"]:
        return "两指对夹", "食指从下方托住，拇指闭合，核对指间距"
    if ms < t["present"]:
        return "试提", "向外和向上各移 12 mm，视觉确认道具跟随"
    if ms < t["end"] - 600:
        return (
            "抬起",
            "向中线移动，同时继续抬高 63 mm"
            if rec.recovery
            else "保持手腕姿态，继续向上移动 63 mm",
        )
    return "持稳", "原位保持 600 ms，再次检查图像和指间距"


def compose(view, ms):
    rec = view.rec
    im = Image.new("RGB", (1600, 900), BG)
    draw, put = layout(im)
    accent = rec.color
    if rec.single:
        passed = rec.score["passed"]
        put(36, 54, "单手取牌" if rec.card else "单手取币", 40, face="bold")
        put(
            244,
            58,
            "通过" if passed else "未通过",
            27,
            MINT if passed else AMBER,
            "bold",
        )
        put(
            370,
            60,
            f"摩擦系数   桌面 {rec.sample.surface:.3f}   指腹 {rec.sample.pad:.3f}",
            24,
            MUTED,
        )
    elif rec.recovery:
        first = rec.mode == "guard"
        put(36, 58, "01" if first else "02", 36, accent, "mono")
        put(106, 54, "单指试拖" if first else "双指推币", 40, face="bold")
        put(
            308,
            60,
            f"同一初态   /   摩擦系数   桌面 {rec.sample.surface:.3f}   指腹 {rec.sample.pad:.3f}",
            24,
            MUTED,
        )
    else:
        put(36, 58, "01" if rec.card else "02", 36, accent, "mono")
        put(106, 54, "单手取牌" if rec.card else "单手取币", 40, face="bold")
        put(308, 60, "0.20 mm 弹性单牌" if rec.card else "直径 28 mm 硬币", 25, MUTED)
    put(
        1564,
        58,
        "T800 PRO   /   SHARPA WAVE 01    ·    MuJoCo",
        22,
        MUTED,
        "mono",
        "rm",
    )
    im.paste(view.image(ms, *shot(rec, ms)), (36, 110))
    left, right = 1136, 1564
    drawn = [i for i, frame in enumerate(rec.exposures) if frame["used_ms"] <= ms]
    put(left, 126, "最近采用的俯视图", 23, face="bold")
    if drawn:
        i = drawn[-1]
        put(right, 126, f"RGB  {rec.ms[i] / 1000:.2f} s", 20, accent, "mono", "rm")
        image = Image.fromarray(rec.rgb[i]).resize((428, 342), Image.Resampling.LANCZOS)
        im.paste(image, (left, 162))
    else:
        draw.rectangle((left, 162, right, 504), PANEL)
        put((left + right) // 2, 330, "等待首组图像", 22, MUTED, anchor="mm")
    put(left, 545, "法向接触力" if rec.recovery else "接触力与抬升量", 23, face="bold")
    put(right, 545, "离线核算", 20, MUTED, anchor="rm")
    k = ms * rec.n
    avg = (
        rec.force[max(0, k - 5 * rec.n) : k].mean(0)
        if k
        else np.zeros(rec.force.shape[1])
    )
    if rec.recovery:
        mid = avg[4] if rec.mode == "push" else 0.0
        labels = [
            ("食指", avg[2], MINT),
            ("中指", mid, "#80baff"),
            ("拇指", avg[1], AMBER),
            ("桌面", avg[0], MUTED),
        ]
    else:
        labels = [
            ("食指", avg[2], MINT),
            ("拇指", avg[1], AMBER),
            ("桌面", avg[0], MUTED),
        ]
    for j, (digit, val, col) in enumerate(labels):
        y = 592 + j * 45 if rec.recovery else 604 + j * 59
        put(left, y, digit, 21)
        x = left + 74
        width = 234
        draw.rectangle((x, y - 4, x + width, y + 4), RULE)
        if val >= 0.005:
            draw.rectangle(
                (
                    x,
                    y - 4,
                    x + round(width * min(1, val / (2.5 if rec.recovery else 1.8))),
                    y + 4,
                ),
                col,
            )
        put(right, y, f"{val:4.2f} N", 23, col, "mono", "rm")
    draw.line((left, 766, right, 766), fill=RULE, width=2)
    distance = rec.recovery and ms < rec.times.get("proof", np.inf)
    put(left, 816, "币心距桌沿" if distance else "净抬升", 24, face="bold")
    z = rec.dist[ms] if distance else rec.lift[ms]
    put(right, 818, f"{z if abs(z) >= 0.05 else 0:.1f} mm", 36, accent, "mono", "rm")
    total = rec.times["end"]
    draw.rectangle((36, 751, 1107, 755), RULE)
    draw.rectangle((36, 751, 36 + round(1071 * ms / total), 755), accent)
    stage, caption = subtitle(rec, ms)
    put(36, 812, stage, 32, accent, "bold")
    put(204, 814, caption, 23)
    put(1108, 814, f"1x   {ms / 1000:.2f} s", 23, MUTED, "mono", "rm")
    return im


@contextmanager
def encode(path):
    tmp = path.with_suffix(".part.mp4")
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-threads",
        "1",
        "-filter_threads",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1600x900",
        "-r",
        "25",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "1",
        "-crf",
        "16",
        "-preset",
        "fast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(tmp),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        try:
            yield proc.stdin
        finally:
            proc.stdin.close()
    if proc.returncode:
        raise RuntimeError("H.264 encoding failed")
    tmp.replace(path)


def poster(recs, target):
    im = Image.new("RGB", (1600, 914), BG)
    _, put = layout(im)
    put(36, 54, "从桌面到指尖", 42, face="bold")
    put(
        1564,
        58,
        "T800 PRO   /   SHARPA WAVE 01    ·    MuJoCo",
        22,
        MUTED,
        "mono",
        "rm",
    )
    for j, label in enumerate(("食指拖动", "桌边对夹", "离桌持稳")):
        x = 36 + 516 * j
        put(x, 136, f"0{j + 1}", 23, MUTED, "mono")
        put(x + 52, 134, label, 26, face="bold")
    for i, rec in enumerate(recs):
        view = Studio(rec, (1000, 572))
        t = rec.times
        x, y, _ = rec.score["initial_mm"]
        z = 174 + i * 362
        try:
            for j, params in enumerate(
                (
                    (t["drag"] + 100, [x - 17, y, 12], 43, 45, 150 if rec.card else 90),
                    (t["proof"] - 80, [-9, 0, 0], -86, 8, 83 if rec.card else 57),
                    (t["end"], [-50, 0, 64], -64, 35, 125 if rec.card else 89),
                )
            ):
                frame = view.image(*params)
                im.paste(
                    frame.resize((496, 284), Image.Resampling.LANCZOS),
                    (36 + 516 * j, z),
                )
        finally:
            view.close()
        col = rec.color
        put(
            36,
            z + 318,
            "0.20 mm 弹性牌" if rec.card else "直径 28 mm 硬币",
            23,
            col,
            "bold",
        )
        put(
            552,
            z + 318,
            f"试提后双指接触占比  {100 * rec.score['both_duty']:.1f}%",
            22,
            MUTED,
        )
        put(
            1068,
            z + 318,
            f"净抬升  {rec.score['final_lift_mm']:.2f} mm",
            23,
            col,
            "bold",
        )
        put(1564, z + 318, f"{t['end'] / 1000:.2f} s", 22, MUTED, "mono", "rm")
    im.save(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source_type = parser.add_mutually_exclusive_group()
    source_type.add_argument("--demo", action="store_true")
    source_type.add_argument("--recovery", action="store_true")
    source_type.add_argument(
        "--record", type=Path, help="path to any saved trial .json or .npz"
    )
    parser.add_argument("--source", type=Path)
    parser.add_argument("--out", type=Path, default=OUT / "film")
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--poster", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.record:
        if args.source or args.poster:
            parser.error(
                "--record reads one trajectory and cannot use --source or --poster"
            )
        recs = [Recording(args.record, single=True)]
    elif args.recovery:
        source = args.source or OUT / "comparison"
        recs = [Recording(source / name) for name in ("guard", "push")]
        assert recs[0].sample == recs[1].sample
        assert recs[0].report["policy"]["outcome"] == "lost_traction"
        assert "relock" in recs[1].report["policy"] and recs[1].score["passed"]
    else:
        source = args.source or OUT / ("demo" if args.demo else "validation")
        recs = [
            Recording(source / (k if args.demo else f"random_{k}_00_predict"))
            for k in ("card", "coin")
        ]
        if not all(rec.score["passed"] for rec in recs):
            raise ValueError(
                "Inspect the failure record before showing an incomplete pickup"
            )
    if args.poster:
        if args.recovery:
            parser.error("the poster uses the nominal or validation pair")
        poster(recs, args.out / "entry.png")
        return
    if args.preview:
        for rec in recs:
            view = Studio(rec)
            t = rec.times
            if args.record:
                try:
                    times = [(a + b) // 2 for a, b in pairwise(sorted(t.values()))]
                    times.append(t["end"])
                    for j, ms in enumerate(times):
                        compose(view, ms).save(args.out / f"{args.record.stem}-{j}.png")
                finally:
                    view.close()
                continue
            if args.recovery:
                times = (
                    [1450, 2120, 2840]
                    if rec.mode == "guard"
                    else [1760, 2220, 3120, 3900, 4890, 5840, 7600, 9300, 11760]
                )
                try:
                    for j, ms in enumerate(times):
                        compose(view, ms).save(args.out / f"{rec.mode}-{j}.png")
                finally:
                    view.close()
                continue
            try:
                for j, ms in enumerate(
                    [
                        40,
                        1360,
                        t["drag"] + 200,
                        t["turn"] + 370,
                        t["pinch"] + 370,
                        t["proof"] - 220,
                        t["end"],
                    ]
                ):
                    compose(view, ms).save(args.out / f"{rec.sample.kind}-{j}.png")
            finally:
                view.close()
        return
    target = args.out / ("recovery.mp4" if args.recovery else "entry.mp4")
    if args.record:
        target = args.out / (args.record.stem + ".mp4")
    frames = 0
    with encode(target) as stream:
        for rec in recs:
            view = Studio(rec)
            try:
                end = rec.times["end"]
                for ms in range(end % 40, end + 1, 40):
                    stream.write(compose(view, ms).tobytes())
                    frames += 1
                    if frames % 25 == 0:
                        print(frames, rec.sample.kind, ms, flush=True)
            finally:
                view.close()
    print(target, frames, flush=True)


if __name__ == "__main__":
    main()
