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

from validate import validate

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
NAMES = {
    "desk": "计划重复",
    "stop": "传感许可后结束",
    "grips/random": "随机交接",
    "grips/nominal": "标准交接",
    "probe/default": "缺帧 · 回零",
    "probe/fused": "缺帧 · 关节补估",
    "response/adaptive": "执行器测试 · 原始",
    "response/calibrate": "执行器测试 · 两项修正",
    "response/lead": "执行器测试 · 仅提前",
    "response/relieve": "执行器测试 · 仅减夹",
    "forget": "清除重试记忆",
    "slow": "关闭快速修正",
    "pulse": "附加 20 ms 关节修正",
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
}
STRINGS = (
    "turn_pass",
    "sensor_votes",
    "first_violation_stage",
    "spin_reasons",
    "violations",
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
    "com_80ms_mm",
    "com_800ms_mm",
    "first_violation_ms",
    "transfers",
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
                r[k] if k in STRINGS else float(r[k]) if r.get(k) else None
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
    files = []
    for key in ("mixed", "drop"):
        if key == "drop" and publish:
            continue
        film = f"desk_{key}"
        if partial and not (root / f"{film}.json").is_file():
            continue
        doc = read(root / f"{film}.json")
        movie = root / f"{film}.mp4"
        assert hashlib.sha256(movie.read_bytes()).hexdigest() == doc["sha256"]
        for src in doc["sources"]:
            assert (
                src["sha256"]
                == meta["sources"]["desk"]["motor_replays"][src["archive"]]
            )
        if publish:
            for ext in (".jpg", ".mp4", ".json"):
                shutil.copyfile(root / (film + ext), folder / (film + ext))
        end_ms = max(v["end_ms"] for v in doc["sources"])
        info = []
        for label, case in zip(("A", "B"), doc["sources"], strict=True):
            which = "、".join(str(i) for i, ok in enumerate(case["pass"], 1) if ok)
            info.append(
                label + (" 第 " + which + " 次通过" if which else " 三次均未通过")
            )
        files.append(
            {
                "name": film,
                "caption": "同外观反配重" if key == "mixed" else "松指后重取",
                "note": f"{key} 第 0 对，"
                + "，".join(info)
                + f"。连续仿真 {end_ms / 1000:g} s，末帧定格 3 s。",
            }
        )
    assert files and files[0]["name"] == "desk_mixed"
    desk = meta["groups"]["desk"]
    nominal = desk["all"]
    stop = meta["groups"].get("stop", {}).get("all")
    pick = meta["pickup"]
    runs = grid(base)
    selected = {k: v for k, v in NAMES.items() if k in runs}
    tables = {k: sample_table(meta["groups"][k]) for k in selected}
    details = {
        "runs": runs,
        "names": selected,
        "groups": GROUPS,
        "fields": FIELDS,
        "films": files,
        "tables": tables,
    }
    data_prefix = "" if publish else "evidence/"

    def rel(target):
        return html.escape(os.path.relpath(target, folder))

    values = {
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
