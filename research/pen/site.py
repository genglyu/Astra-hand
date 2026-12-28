"""Build an offline, self-contained paired-result explorer, next to the videos."""

import argparse
import csv
import hashlib
import html
import json
import os
import re
import shutil
from pathlib import Path

from late_chart import hold_panel, panel
from validate import validate

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
NAMES = {
    "desk": "计划重复",
    "stop": "传感许可后结束",
    "sweep/sensor": "全桌面 · 传感结束",
    "sweep/planned": "全桌面 · 计划重复",
    "grips/random": "随机交接",
    "grips/nominal": "标准交接",
    "probe/default": "缺帧 · 回零",
    "probe/fused": "缺帧 · 关节补估",
    "corner_spin/base": "桌角转笔 · 原始",
    "corner_spin/guard": "桌角转笔 · 夹拉保护",
    "response/adaptive": "执行器测试 · 原始",
    "response/calibrate": "执行器测试 · 两项修正",
    "response/lead": "执行器测试 · 仅提前",
    "response/relieve": "执行器测试 · 仅减夹",
    "relief/adaptive": "独立验证 · 原始",
    "relief/relieve": "独立验证 · 减夹",
    "forget": "清除重试记忆",
    "slow": "关闭快速修正",
    "pulse": "附加 20 ms 关节修正",
}
MATCHES = {
    "desk": ("stop", "forget", "slow", "pulse"),
    "stop": ("desk",),
    "sweep/sensor": ("sweep/planned",),
    "sweep/planned": ("sweep/sensor",),
    "relief/adaptive": ("relief/relieve",),
    "relief/relieve": ("relief/adaptive",),
    "forget": ("desk",),
    "slow": ("desk",),
    "pulse": ("desk",),
    "grips/random": ("grips/nominal",),
    "grips/nominal": ("grips/random",),
    "probe/default": ("probe/fused",),
    "probe/fused": ("probe/default",),
    "corner_spin/base": ("corner_spin/guard",),
    "corner_spin/guard": ("corner_spin/base",),
    "response/adaptive": ("response/calibrate", "response/lead", "response/relieve"),
    "response/calibrate": ("response/adaptive", "response/lead", "response/relieve"),
    "response/lead": ("response/adaptive", "response/calibrate", "response/relieve"),
    "response/relieve": ("response/adaptive", "response/calibrate", "response/lead"),
}
GROUPS = {
    "opposite": "固定参数反配重",
    "mixed": "未知参数",
    "hardware": "硬件扰动",
    "boundary": "远端区域",
    "roll": "桌面移动",
    "drop": "松指掉笔",
    "recovery": "掉笔与扰动",
    "area": "扩展桌面",
    "rim": "桌沿",
    "corner": "斜放桌角",
}
STRINGS = (
    "turn_pass",
    "sensor_votes",
    "first_violation_stage",
    "spin_reasons",
    "violations",
    "adjustment_actions",
    "drops_ms",
    "verified_holds_ms",
)
NUMBERS = (
    "success",
    "confirmed",
    "full_safe",
    "elapsed_ms",
    "pickup_attempts",
    "nudges",
    "placements",
    "probe_frames",
    "final_height_mm",
    "com_80ms_mm",
    "com_800ms_mm",
    "first_violation_ms",
    "transfers",
    "target_axial_mm",
    "target_lateral_mm",
    "target_depth_mm",
    "target_pitch_deg",
    "target_yaw_deg",
    "recovered_drop",
    "last_drop_unrecovered",
    "response_ms",
    "max_advance_ms",
    "relief_ms",
    "peak_relief_mrad",
)
FIELDS = STRINGS + NUMBERS


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def grid(data):
    """One scene entry per pair. All numbers come from the checked compact CSV."""
    runs = {}
    with (data / "episodes.csv").open(newline="", encoding="utf-8") as stream:
        for r in csv.DictReader(stream):
            pairs = runs.setdefault(r["run"], [])
            if r["sign"] == "-1":
                pairs.append(
                    [
                        r["group"],
                        int(r["pair"]),
                        *[
                            float(r[k])
                            for k in ("x_mm", "y_mm", "yaw_rad", "mass_g", "mu")
                        ],
                        abs(float(r["com_mm"])),
                    ]
                )
            row = [
                r.get(k, "") if k in STRINGS else float(r[k]) if r.get(k) else None
                for k in FIELDS
            ]
            pairs[-1].append(row)
    assert all(len(p) == 10 for pairs in runs.values() for p in pairs)
    return runs


def sample_table(s):
    body = []
    for key, g in s.items():
        name = GROUPS.get(key, "全部场景")
        body.append(
            f'<tr><th scope="row">{name}</th><td>{g["n"]}</td>'
            + "".join(f"<td>{v}</td>" for v in g["within_full_safe"])
            + f'<td><span class="bar" style="--part:{100 * g["fraction"]:.3f}%">{100 * g["fraction"]:.1f}%</span></td>'
            + f"<td>{g['by_sign'][0]} / {g['by_sign'][1]}</td>"
            + f"<td>{g['both']} / {g['n'] // 2}</td></tr>"
        )
    return "".join(body)


def contrast(title, diff, reverse=False):
    a, b = diff["values"]
    change = diff["mean_difference"]
    lo, hi = diff["ci95"]
    if reverse:
        a, b, change, lo, hi = b, a, -change, -hi, -lo
    attr = "positive" if lo > 0 else "negative" if hi < 0 else ""
    return (
        f'<tr><th scope="row">{title}</th><td>{diff["n"]}</td><td>{b}</td><td>{a}</td>'
        f'<td class="{attr}">{change:+.2f}</td><td>{lo:+.2f} ～ {hi:+.2f}</td></tr>'
    )


def comparisons(summary):
    rows = []
    for name in ("stop", "forget", "slow", "pulse"):
        entry = summary["contrasts"].get("desk_minus_" + name)
        if entry:
            rows.append(contrast(NAMES[name], entry["difference"]["success"], True))
    if "sweep" in summary:
        rows.append(
            contrast("全桌面 · 传感结束", summary["sweep"]["contrast"]["success"])
        )
    if "grips" in summary:
        rows.append(contrast("随机交接目标", summary["grips"]["contrast"]["success"]))
    if "probe" in summary:
        rows.append(contrast("缺帧时补估重心", summary["probe"]["contrast"]["success"]))
    if "response" in summary:
        rows.append(
            contrast(
                "扰动下的执行器修正",
                summary["response"]["fault"]["contrast"]["success"],
            )
        )
        parts = summary["response"]["factorial_fault"]
        for name, title in (
            ("lead", "探索 · 仅提前动作"),
            ("relieve", "探索 · 仅减小夹持"),
        ):
            rows.append(contrast(title, parts[name]["contrast_vs_original"]["success"]))
    if "relief" in summary:
        rows.append(
            contrast("独立验证 · 仅减小夹持", summary["relief"]["contrast"]["success"])
        )
    if "corner_spin" in summary:
        rows.append(
            contrast(
                "桌角保护 · 完整任务", summary["corner_spin"]["contrast"]["success"]
            )
        )
    if "corner_contrasts" in summary["pickup"]:
        stats = summary["pickup"]
        extra = stats["corner_contrasts"]["success"] | {
            "values": [stats["corners/" + n]["success"] for n in ("guard", "base")]
        }
        rows.append(contrast("桌角保护 · 仅取笔", extra))
    return "".join(rows)


def movement(pickup):
    parts = []
    labels = {
        "predict": "前瞻 38 ms",
        "last": "最近观测",
        "long": "前瞻 190 ms",
        "loose": "160 ms 才纠正",
        "fixed": "固定落点",
    }
    for name, caption in labels.items():
        g = pickup["guidance/" + name]
        m = g["tracking_mae_mm"].get("mean")
        value = f"{m:.2f} mm" if m else "无跟踪"
        ms = g["wrist_ms"].get("p50")
        pause = f"{ms:.0f} ms" if ms else "—"
        parts.append(
            f'<tr><th scope="row">{caption}</th><td><span class="bar" style="--part:{min(100, (m or 0) * 13):.2f}%">{value}</span></td><td>{pause}</td><td>{g["within"][0]}</td><td>{g["success"]}</td></tr>'
        )
    return "".join(parts)


def conditions(meta, key):
    source = meta["sources"][key]
    group = meta["groups"][key]["all"]
    sensor = key == "stop" or ("/" in key and key != "sweep/planned")
    stop = (
        f"按传感许可提前结束，{group['confirmed']} 场得到确认且整场合规。"
        if sensor
        else "只要持稳且预算允许，继续下一次尝试。"
    )
    failed = group["n"] - group["attempts_started"][0]
    extra = ""
    if "landing" in group:
        sub = group["landing"]
        extra = f"掉落 {sub['returned']} 场，其中重新提稳 {sub['recovered']} 场、重新提稳并通过 {sub['recovered_and_passed']} 场。"
    return f"场景种子 {source['seed']}。首次进入转动 {group['attempts_started'][0]} / {group['n']} 场，未开转 {failed} 场。{stop}{extra}"


def followup(meta, paired=None, first=None, prefix=""):
    if "grips" not in meta:
        return ""
    rows = []
    for source, label in (("grips/nominal", "标准目标"), ("grips/random", "随机目标")):
        group = meta["groups"][source]["all"]
        grip = group["initial_grip"]
        xyz = grip["distance_mm_p50_p95"][1]
        axis = grip["direction_deg_p50_p95"][1]
        rows.append(
            f'<tr><th scope="row">{label}</th><td>{grip["n"]} / {group["n"]}</td><td>{xyz:.2f} mm</td><td>{axis:.2f}°</td><td>{group["success"]}</td><td>{group["confirmed"]}</td></tr>'
        )
    description = "实际起转时的笔心到组内中位位置的距离、笔轴到组内平均方向的夹角，均取第 95 百分位。试验从桌面开始，没进入转动也计入任务分母。"
    block = (
        """
    <section class="chapter" id="adapt">
    <div class="heading"><div><div class="kicker">05 / 初握姿与配重</div><h2>随机交接还能转稳吗？</h2></div></div>
    <p class="lead">交接目标沿三个方向分别偏移最多 4、1 和 1.5 mm，另外两个方向最多偏转 3° 和 2°。两支反配重笔共用同一个随机目标。实际握姿由双臂运动和接触自然形成。</p>
    <div class="overflow" tabindex="0" aria-label="交接起姿，可横向滚动"><table><thead><tr><th>双手交接</th><th>实际开转</th><th>笔心偏离</th><th>轴向偏离</th><th>整场通过</th><th>确认并通过</th></tr></thead><tbody>
    """
        + "".join(rows)
        + f'</tbody></table></div><p class="note emplace">{description}</p>'
    )
    random = meta["groups"]["grips/random"]["all"]
    if "success_no_placement" in random:
        block += (
            f'<p class="note">随机组中有 {random["with_reposition"]} 场由机器人放回重取。'
            f"把这类动作也记作失败，仍有 {random['success_no_placement']} / {random['n']} 场通过。"
            f"再要求只取一次且不拨回，则有 {random['success_first_pick_no_nudge']} / {random['n']} 场通过。</p>"
        )
    if "probe" in meta:
        trial = meta["probe"]
        overall = trial["fused"]["missing"]["both_signs"]
        parts = []
        for name, label in (("default", "缺帧回零"), ("fused", "关节补估")):
            result = trial[name]["missing"]["both_signs"]
            group = meta["groups"]["probe/" + name]["all"]
            err = f"{result['mae_mm']:.2f} mm" if result["n"] else "—"
            parts.append(
                f'<tr><th scope="row">{label}</th><td>{result["correct"]}</td><td>{result["wrong"]}</td><td>{result["abstained"]}</td><td>{err}</td><td>{group["success"]} / {group["n"]}</td></tr>'
            )
        block += (
            f"""
        <h3 class="emplace">三帧里只有一帧或没有画面能用</h3>
        <p class="lead">另抽取 {trial["n"]} 场随机交接，用八个关节的角度历史补估重心。在首次探测的 {trial["paired_samples"]} 场中，{overall["n"]} 场没有两帧完整的笔端观测。方向和误差仅统计这些缺帧场景。最后一列仍按所有场景统计。</p>
        <div class="overflow" tabindex="0" aria-label="缺帧回退，可横向滚动"><table><thead><tr><th>探测策略</th><th>方向正确</th><th>方向错误</th><th>未判断</th><th>重心绝对误差均值</th><th>整场通过</th></tr></thead><tbody>
        """
            + "".join(parts)
            + "</tbody></table></div>"
        )
    if "sweep" in meta:
        block += sweep(meta, paired)
    if "relief" in meta:
        a, b = [meta["groups"]["relief/" + k]["all"] for k in ("adaptive", "relieve")]
        results = meta["relief"]
        verified = results["onset"]["identical_prefix"]
        applied = results["applied"]["relief_scenes"]
        rows = []
        for key, title in (
            ("success", "整场通过"),
            ("both", "整对通过"),
            ("confirmed", "许可且通过"),
            ("shaft_violation", "笔身超限"),
        ):
            diff = results["contrast"][key]
            candidate, original = diff["values"]
            lo, hi = diff["ci95"]
            rows.append(
                f'<tr><th scope="row">{title}</th><td>{diff["n"]}</td><td>{original}</td>'
                f"<td>{candidate}</td><td>{diff['mean_difference']:+.2f}</td>"
                f"<td>{lo:+.2f} ～ {hi:+.2f}</td></tr>"
            )
        block += f"""
        <h3 class="emplace" id="relief">夹得过紧时放松一点，有帮助吗？</h3>
        <p class="lead">使用 {a["n"] // 2} 对新起姿单独复核。两版都用标准交接并增加执行器扰动，其中 {a["forced_open"]} 场还会强制松指。减夹版实际在 {applied} / {b["n"]} 场调整了两个侧摆关节。调整依据来自带噪角度和自身指令。</p>
        <div class="overflow" tabindex="0" aria-label="独立减夹复核，可横向滚动">
        <table><thead><tr><th>指标</th><th>分母</th><th>原始</th><th>减夹</th><th>差值</th><th>95% 区间</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>
        <p class="note emplace">差值为减夹版相对原始版的变化，单位为百分点。笔身超限指手指与笔的穿透达到 1.3 mm，次数越少越好。{verified} / {a["n"]} 场的电机指令与整机位姿在首次允许修正前都一致，未开始转动的场景核对至结束。</p>
        """
        if first:
            votes = first["groups"]["all"]["permit_if_both_valid"]
            block += (
                f'<p class="note">首次转动均满足当时全部物理判据的同位场景有 {votes["n"]} 场。'
                f"两版均发出许可 {votes['both']} 场，仅原版许可 {votes['adaptive_only']} 场，"
                f"仅减夹版许可 {votes['relieve_only']} 场，两版均未许可 {votes['neither']} 场。"
                "这里只比较首次的结束判据，整场通过率仍用全部起点计算。"
                f'<a href="{prefix}relief_first.csv">首次判断逐场 CSV</a> · '
                f'<a href="{prefix}relief_first.json">同位核对与去重</a></p>'
            )
    return block + "</section>"


def sweep(meta, paired=None):
    note = meta["sweep"]["prefix"]
    sensor = meta["groups"]["sweep/sensor"]
    all_runs = sensor["all"]
    land = all_runs["landing"]
    detail = ""
    if "decision_paths" in meta["sweep"]:
        paths = meta["sweep"]["decision_paths"]
        detail = (
            f'<p class="note">只看许可前轨迹完全相同的场景，'
            f"{len(paths['shortened'])} 场提前结束。"
            f"{len(paths['avoided_later_violation'])} 场避免了后续重试中的违规，因而通过。"
            f"{len(paths['missed_later_pass'])} 场过早结束，失去了后续成功机会。</p>"
            '<div id="retrieval" class="controls emplace"><label>逐场核对<select id="specific"></select></label>'
            '<button id="inspect" type="button">去看这对笔 ↑</button></div>'
        )
    rows = []
    accepted = []
    for key, group in sensor.items():
        label = GROUPS.get(key, "全体场景")
        stats = group["landing"]
        budgets = group.get("confirmed_budgets")
        if budgets:
            a, b, c = budgets["spin_attempts"]["scenes"]
            both = budgets["both"]
            paid = budgets["spin_plus_extra_pickups"]["scenes"][2]
            accepted.append(
                f'<tr><th scope="row">{label}</th><td>{group["n"]}</td><td>{group["sensor_stop"]}</td>'
                f"<td>{a}</td><td>{b}</td><td>{c}</td>"
                f"<td>{both} / {group['n'] // 2}</td><td>{paid}</td></tr>"
            )
        rows.append(
            f'<tr><th scope="row">{label}</th><td>{group["n"]}</td><td>{stats["returned"]}</td>'
            f"<td>{stats['recovered']}</td><td>{stats['unrecovered_last']}</td>"
            f"<td>{stats['recovered_and_passed']}</td><td>{group['success']}</td>"
            f"<td>{group['confirmed']}</td></tr>"
        )
    confirmed = ""
    if accepted:
        confirmed = (
            '<h3 class="emplace">机器人自己判完，物理复核也通过了吗？</h3>'
            f'<p class="lead">整场通过按事后物理评分统计。{all_runs["n"]} 场中有 {all_runs["sensor_stop"]} 场实际收到许可，'
            f"{all_runs['confirmed']} 场同时满足整场合规、末次完成和自主确认。"
            f"曾失手的 {land['returned']} 场里，重新提稳后又获确认并通过的有 {land['recovered_and_confirmed']} 场。</p>"
            '<div class="overflow" tabindex="0" aria-label="实际确认的成功数，可横向滚动">'
            "<table><thead><tr><th>分组</th><th>总场数</th><th>发出许可</th><th>一次内确认</th><th>两次内确认</th>"
            "<th>三次内确认</th><th>成对都确认</th><th>重取也占一次</th></tr></thead><tbody>"
            + "".join(accepted)
            + '</tbody></table></div><p class="note emplace">确认均要求整场合规、最后一次通过。原任务最多取笔三次、转笔三次，重取后继续累计转笔次数。最后一列另按转笔次数加额外取笔次数不超过三次复算，保留全部分母。</p>'
        )
    if paired:
        all_pairs = paired["groups"]["all"]
        opposite = paired["groups"]["opposite"]
        confirmed += (
            '<h3 class="emplace">能分清两支笔的配重方向吗？</h3>'
            f'<p class="lead">全桌面 {all_pairs["pairs"]} 对里有 {all_pairs["both_started"]} 对两支都开转。'
            f"首次探测后，模型对 {all_pairs['at_80ms']['correct']} 对的两个方向都判断正确。"
            f"第一圈结束后有 {all_pairs['at_800ms']['correct']} 对，其中 {all_pairs['at_800ms']['correct_and_both_confirmed']} 对两支笔都得到有效的结束确认。</p>"
            f'<p class="note">固定 14 g、重心偏移 ±14 mm 的 {opposite["pairs"]} 对里，'
            f"第一圈后两支方向都判对的有 {opposite['at_800ms']['correct']} 对。"
            f"相同的交接目标下，两支笔实际开转时轴向差中位数为 {opposite['initial_axis_delta_deg_p50_p95'][0]:.2f}°。"
            "手指接触和物体运动已经发生，模型可以从这些动态差异中获得信息。</p>"
        )
    return (
        f"""
        <h3 id="sweep" class="emplace">从全桌面抽样，掉落后能否自己拿回来？</h3>
        <p class="lead">另取 {note["n"] // 2} 对新起点，交接目标也随机变化。全桌面均匀选点时保留整支笔和至少 1.5 mm 余量，桌沿组另靠近一条边。表中各组收到传感许可就结束。计划重复版本使用相同初态，{note["identical_prefix"]} / {note["n"]} 场在首次许可前的电机流和实际位姿完全一致，无许可时核对至实际结束。</p>
        <div class="overflow" tabindex="0" aria-label="全桌面取样和失手恢复，可横向滚动">
        <table><thead><tr><th>分组</th><th>总场数</th><th>曾掉落</th><th>曾重取</th><th>末次未重取</th><th>重取并通过</th><th>整场通过</th><th>确认并通过</th></tr></thead><tbody>
        """
        + "".join(rows)
        + f'</tbody></table></div><p class="note emplace">排除正常放回。掉落要求笔心抬离桌面至少 36 mm，回桌或跌下前连续 10 ms 失去指垫支撑。重取须再通过 300 ms 提稳检查。一场可能先重取、又掉落。曾掉落且整场未通过 {land["drop_failure"]} 场。放回也计失败时，仍有 {all_runs["success_no_placement"]} / {all_runs["n"]} 场通过。该抽样无法证明所有机械可达位置均已覆盖。</p>'
        + detail
        + confirmed
    )


def build(root, publish=None, partial=False):
    if not __debug__:
        raise RuntimeError("Report checks were disabled")
    base = root / "evidence"
    validate(base, partial)
    meta = read(base / "summary.json")
    folder = publish or root
    folder.mkdir(parents=True, exist_ok=True)
    if publish:
        if partial:
            raise ValueError("Cannot publish a partial run")
        for name in ("episodes.csv", "pickup.csv", "summary.json"):
            shutil.copyfile(base / name, folder / name)
        if (base / "wrist.json").exists():
            shutil.copyfile(base / "wrist.json", folder / "wrist.json")
    paired = funnel = None
    if "sweep" in meta and (base / "paired_load.json").is_file():
        paired = read(base / "paired_load.json")
        if publish:
            for name in ("paired_load.json", "paired_load.csv"):
                shutil.copyfile(base / name, folder / name)
    if paired and (base / "opposite_funnel.json").exists():
        funnel = read(base / "opposite_funnel.json")
        if publish:
            for name in ("opposite_attempts.csv", "opposite_funnel.json"):
                shutil.copyfile(base / name, folder / name)
    first = None
    if "relief" in meta and (base / "relief_first.json").exists():
        first = read(base / "relief_first.json")
        if publish:
            for name in ("relief_first.csv", "relief_first.json"):
                shutil.copyfile(base / name, folder / name)
    files = []
    for key in ("random", "mixed", "drop"):
        if key == "drop" and publish:
            continue
        study = "grips/random" if key == "random" else "desk"
        if key == "random" and (
            study not in meta["sources"] or not (root / "desk_random.json").exists()
        ):
            continue
        film = f"desk_{key}"
        if partial and not (root / f"{film}.json").is_file():
            continue
        doc = read(root / f"{film}.json")
        movie = root / f"{film}.mp4"
        assert hashlib.sha256(movie.read_bytes()).hexdigest() == doc["sha256"]
        for src in doc["sources"]:
            assert (
                src["sha256"] == meta["sources"][study]["motor_replays"][src["archive"]]
            )
        if publish:
            if key == "random":
                from media import compact

                compact(root, folder)
            else:
                for ext in (".jpg", ".mp4", ".json"):
                    shutil.copyfile(root / (film + ext), folder / (film + ext))
        end_ms = max(v["end_ms"] for v in doc["sources"])
        info = []
        for label, case in zip(("A", "B"), doc["sources"], strict=True):
            which = "、".join(str(i) for i, ok in enumerate(case["pass"], 1) if ok)
            info.append(
                label + (" 第 " + which + " 次通过" if which else " 三次均未通过")
            )
        if key == "random":
            note = "随机交接组首对固定物性笔，" + "，".join(info) + "。"
            note += (
                "两场分别在 "
                + "、".join(f"{v['end_ms'] / 1000:g}" for v in doc["sources"])
                + " s 定格。末帧另停 3 s。"
            )
        else:
            note = (
                f"{key} 第 0 对，"
                + "，".join(info)
                + f"。连续仿真 {end_ms / 1000:g} s，末帧定格 3 s。"
            )
        files.append(
            {
                "name": film,
                "study": study,
                "group": "opposite" if key == "random" else key,
                "caption": {
                    "mixed": "混合笔反配重",
                    "random": "随机交接",
                    "drop": "松指后重取",
                }[key],
                "note": note,
            }
        )
    assert any(f["name"] == "desk_mixed" for f in files)
    desk = meta["groups"]["desk"]
    nominal = desk["all"]
    stop = meta["groups"].get("stop", {}).get("all")
    pick = meta["pickup"]
    runs = grid(base)
    selected = {k: v for k, v in NAMES.items() if k in runs}
    tables = {k: sample_table(meta["groups"][k]) for k in selected}
    assert set(runs) == set(selected)
    for key in selected:
        linked = [m for m in MATCHES[key] if m in selected]
        for m in linked:
            assert meta["sources"][key]["seed"] == meta["sources"][m]["seed"]
            points = {(row[0], row[1]): row[:8] for row in runs[m]}
            for row in runs[key]:
                point = points.get((row[0], row[1]))
                assert point is None or point == row[:8]
    details = {
        "runs": runs,
        "decisions": meta.get("sweep", {}).get("decision_paths", {}),
        "unconfirmed": [r["id"] for r in funnel["unconfirmed"]] if funnel else [],
        "names": selected,
        "groups": GROUPS,
        "fields": FIELDS,
        "conditions": {key: conditions(meta, key) for key in selected},
        "matches": {
            key: [other for other in MATCHES[key] if other in selected]
            for key in selected
        },
        "films": files,
        "tables": tables,
    }
    data_prefix = "" if publish else "evidence/"

    def rel(target):
        return html.escape(os.path.relpath(target, folder))

    extra = ""
    if "grips" in meta:
        g = meta["groups"]["grips/random"]["all"]
        extra = f'<p class="note"><a href="#adapt">独立随机交接试验</a>通过 <strong>{g["success"]} / {g["n"]}</strong> 场。</p>'
    if "sweep" in meta:
        s = meta["groups"]["sweep/sensor"]["all"]
        extra += f'<p class="note"><a href="#sweep">全桌面及边缘试验</a>通过 <strong>{s["success"]} / {s["n"]}</strong> 场，其中 <strong>{s["confirmed"]} 场</strong>获得传感许可且末次通过。</p>'
    wrist = wrist_link = ""
    if (base / "wrist.json").exists():
        result = read(base / "wrist.json")["all_archives"]
        lost = result["lost_in_moving_frame"]
        gained = result["gained_in_moving_frame"]
        wrist = (
            f"<p>另查 {result['archives']} 份带完整轨迹的整机记录。"
            f"从探测开始，持续握笔重试时保持同一参考姿态。腕部最大空间位移 {result['wrist_mm']:.4f} mm，"
            f"最大转角 {result['rotation_mrad']:.4f} mrad。"
            f"按随手掌移动的坐标系重算 {result['attempts'] - result['interrupted']} 次局部判据，"
            f"{lost} 次从成功变为失败，{gained} 次从失败变为成功。</p>"
        )
        wrist_link = f'<a href="{data_prefix}wrist.json">固定腕空间复核</a>'
    stages = ""
    if funnel:
        seq = funnel["stages"]
        stages = (
            "<details><summary>配重方向已判对，为什么还有整对没通过？</summary>"
            f"<p>固定 ±14 mm 组 {seq['assigned']['pairs']} 对全部提稳并交接。"
            f"先排除整场曾越界的笔，留下 {seq['safe']['pairs']} 对。"
            f"两支都能完成五圈的有 {seq['five']['pairs']} 对，制动后仍有 {seq['braked']['pairs']} 对。"
            f"最终两支都收到有效确认的有 {seq['confirmed']['pairs']} 对。"
            "这些是逐层核对的结果，一场可以有多种失败原因。</p>"
            f"<p>从「逐场核对」选择「已判对，未确认」查看各支笔的实际动作和违规时刻。"
            f'<a href="{data_prefix}opposite_attempts.csv">导出 {funnel["attempts"]} 次转动的分段评分</a></p></details>'
        )
    timing = panel(root / "late", publish) if not partial else ""
    hold = hold_panel(root / "hold", publish) if not partial else ""
    values = {
        "STAGES": stages,
        "TIMING": timing + hold,
        "TIMINGLINK": ('<a href="#timing">初握迟帧</a>' if timing else "")
        + ('<a href="#hold">多等一帧</a>' if hold else ""),
        "WRIST": wrist,
        "WRISTLINK": wrist_link,
        "EXTRA": extra,
        "CONDITION": conditions(meta, "desk"),
        "FOLLOWUP": followup(meta, paired, first, data_prefix),
        "PAIRLINK": f'<a href="{data_prefix}paired_load.csv">重心判断逐对 CSV</a>'
        if paired
        else "",
        "JSON": json.dumps(details, ensure_ascii=False, separators=(",", ":")).replace(
            "<", "\\u003c"
        ),
        "STATUS": "核验中 · 阶段性数据"
        if partial
        else "主试验 · 已完成"
        if meta["scope"] == "core"
        else "已完成 · 配对仿真",
        "CARDS": sample_table(desk),
        "VIDEOS": "".join(
            f'<button type="button" data-film="{i}" aria-pressed="{str(i == 0).lower()}">{f["caption"]}</button>'
            for i, f in enumerate(files)
        ),
        "FILMNOTE": files[0]["note"],
        "FILM": files[0]["name"],
        "TIMELINES": "".join(
            f'<a href="{doc["name"]}.json">{doc["caption"]}时标</a>' for doc in files
        ),
        "GUIDANCE": movement(pick),
        "COMPARE": comparisons(meta),
        "EVIDENCE": data_prefix,
        "STACK": rel(REPO / "HAND_STACK.md"),
        "EDGE": rel(REPO / "deploy/hand_edge/README.md"),
        "METHOD": rel(HERE / "README.md"),
        "PASS": f"{nominal['success']} / {nominal['n']}",
        "BOTH": f"{nominal['both']} / {nominal['n'] // 2}",
        "RATE": f"{nominal['fraction'] * 100:.1f}",
        "CI": " 至 ".join(f"{100 * v:.1f}%" for v in nominal["ci95"]),
        "STARTED": str(nominal["attempts_started"][0]),
        "CORRECT": str(nominal["after"]["right_direction"]),
        "OPPOSITE": f"{desk['opposite']['success']} / {desk['opposite']['n']}",
        "VOTES": str(stop["sensor_stop"]) if stop else "待核验",
        "CONFIRMED": str(stop["confirmed"]) if stop else "待核验",
        "ACTUAL": str(stop["success"]) if stop else "待核验",
        "VOTEBAD": str(stop["sensor_stop"] - stop["confirmed"]) if stop else "待核验",
        "NSTOP": str(stop["n"]) if stop else "待核验",
        "PICK": f"{pick['pickup']['success']} / {pick['pickup']['n']}",
        "EXTENDED": f"{pick['extensions']['success']} / {pick['extensions']['n']}",
        "REPLAYS": str(
            sum(x["raw_archives_checked"] for x in meta["sources"].values())
        ),
    }
    tmpl = (HERE / "report.html.in").read_text(encoding="utf-8")
    page = re.sub(r"@@([A-Z]+)@@", lambda m: values[m.group(1)], tmpl)
    (folder / "index.html").write_text(page, encoding="utf-8")
    print("Wrote", folder / "index.html")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=REPO / "outputs/v5")
    p.add_argument("--publish", type=Path)
    p.add_argument("--partial", action="store_true")
    opts = p.parse_args()
    build(opts.root, opts.publish, opts.partial)
