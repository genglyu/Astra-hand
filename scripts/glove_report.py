"""Collate paired motor, force, cut, contact and recovery measurements."""

import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np
from glove_accuracy import ROOT
from glove_audit import OUT as AUDIT
from glove_contact import CONTACT
from glove_film import BOARD, graph, legend
from glove_model import write_json
from glove_preload import FLEX, preload
from hand import ROOT as REPO
from hand_film import AMBER, BLUE, LINE, MUTED, TEAL, TEXT, footer, label, page, panel
from PIL import ImageDraw

DEST = REPO / "reports/glove"
LEVELS = [0, 5, 50, 95, 100]


def read(path):
    return json.loads(path.read_text())


def group(tag):
    return read(CONTACT / tag / "metrics.json")


def spread(a):
    return np.percentile(a, LEVELS, axis=0).tolist()


def summarize(rows):
    r = list(rows)
    values = {
        k: sum(bool(x[k]) for x in r)
        for k in ("retained", "aligned", "opened", "firmware_violations", "saturated")
    }
    for k in (
        "min_normal_N",
        "final_normal_N",
        "min_opposed_x_N",
        "final_opposed_x_N",
        "depth_self_mm",
        "depth_prop_mm",
        "drift_mm",
        "rotation_deg",
        "reopen_all_max_abs_deg",
        "reopen_tail_pp_deg",
        "reopen_positive_work_J",
        "reopen_torque_cost_Nm2",
        "torque_cost_Nm2",
        "speed_ratio",
        "torque_ratio",
    ):
        values[k] = spread([v[k] for v in r])
    return dict(n=len(r), **values)


def paired(power, cut, trim):
    n = len(power) // 2
    out = {}
    for name, data, suffix in [
        ("powered_stock", power, "stock"),
        ("powered_preload", power, "preload"),
        ("cut_stock", cut, "stock"),
        ("cut_arch", cut, "arch"),
        ("cut_preload", cut, "preload"),
        ("cut_preload_tangent", trim, "preload_tangent"),
        ("cut_preload_noslip", trim, "preload_noslip"),
    ]:
        out[name] = [data[f"{j:03}_{suffix}"] for j in range(n)]
    for j in range(n):
        parameters = []
        for v in out.values():
            params = v[j]["test"]
            parameters.append(
                {
                    k: x
                    for k, x in params.items()
                    if k not in ("system", "mode", "solver")
                }
            )
        assert all(p == parameters[0] for p in parameters)
    result = {k: summarize(a) for k, a in out.items()}

    def ratio(k):
        u, v = out["powered_stock"], out["powered_preload"]
        return np.array([b[k] / a[k] for a, b in zip(u, v, strict=True)])

    savings = 100 * (1.0 - ratio("torque_cost_Nm2"))
    close = abs(1.0 - ratio("final_normal_N")) <= 0.1
    aligned = np.array(
        [
            x["aligned"] and y["aligned"]
            for x, y in zip(out["powered_stock"], out["powered_preload"], strict=True)
        ]
    )
    result["savings_pct"] = spread(savings)
    result["normal_ratio"] = spread(ratio("final_normal_N"))
    for key, mask in [
        ("normal_within_10pct", close),
        ("also_aligned", close & aligned),
    ]:
        if np.any(mask):
            result[key] = {"n": int(mask.sum()), "savings_pct": spread(savings[mask])}
    rng = np.random.default_rng(21898)
    dist = np.median(savings[rng.integers(0, n, (20000, n))], axis=1)
    result["median_bootstrap95_pct"] = np.quantile(dist, [0.025, 0.975]).tolist()
    return result, out


def recovery(data, n, modes=("cut", "soft_cut", "stage_cut")):
    result = {}
    keys = (
        "powerup_peak_Nm",
        "powerup_jump_Nm",
        "powerup_speed_ratio",
        "reopen_motor_peak_Nm",
        "reopen_tail_pp_deg",
        "stroke_peak_22_deg",
        "stroke_rms_22_deg",
        "stroke_rms_assisted_deg",
        "reopen_all_max_abs_deg",
        "clear_ms",
        "reopen_positive_work_J",
        "reopen_torque_pp_Nm",
    )
    for name in modes:
        rows = [data[f"{i:03}_{name}"] for i in range(n)]
        out = summarize(rows)
        out["initial_outside_command_range"] = sum(
            v["powerup_outside_command_count"] > 0 for v in rows
        )
        out.update({k: spread([v[k] for v in rows]) for k in keys})
        result[name] = out
    for i in range(n):
        old = data[f"{i:03}_cut"]
        for mode in modes[1:]:
            released = data[f"{i:03}_{mode}"]
            assert dict(old["test"], mode=mode) == released["test"]
            for k in ("final_normal_N", "min_normal_N", "drift_mm", "rotation_deg"):
                assert abs(old[k] - released[k]) < 1.0e-7
    result["individual"] = {
        k: {j: v[j] for j in keys} for k, v in data.items() if k[0].isalpha()
    }
    return result


def effort_chart(bench, summary, dest):
    s = summary["paired"]
    sp = s["savings_pct"][2]
    im = page(
        "持续握紧时省力，张开时需要额外出力",
        "MOTOR DEMAND",
        "同一圆柱   /   180 g   /   直径 48 mm   /   30 s",
        6,
    )
    panel(im, (60, 164), 848, 798)
    label(im, (99, 225), "22 轴电机扭矩平方和的时间均值", 31, TEXT, "Bold")
    label(im, (870, 225), "N²·m²", 24, MUTED, anchor="rm")
    legend(im, 100, 288, BLUE, "原手")
    legend(im, 334, 288, AMBER, "双端固定曲线")
    legend(im, 631, 288, TEAL, "末端预紧")
    for i, (field, title) in enumerate(
        [
            ("torque_cost_Nm2", "通电持握 30 秒"),
            ("reopen_torque_cost_Nm2", "保持张开 · 最后 600 ms"),
        ]
    ):
        y = 372 + i * 295
        label(im, (100, y), title, 25, TEXT, "Medium")
        for j, (key, col) in enumerate(
            zip(["stock", "arch", "preload"], [BLUE, AMBER, TEAL], strict=True)
        ):
            v = bench["cylinder_" + key + "_powered"][field]
            row = y + 56 + j * 53
            draw = ImageDraw.Draw(im)
            draw.rectangle([102, row - 12, 726, row + 12], fill=LINE)
            draw.rectangle([102, row - 12, 102 + 624 * v / 0.8, row + 12], fill=col)
            label(im, (862, row), f"{v:.3f}", 29, col, anchor="rm", mono=True)
    panel(im, (945, 164), 915, 798)
    label(im, (989, 225), "随机圆柱 · 64 组逐对比较", 31, TEXT, "Bold")
    label(im, (989, 300), "持握时扭矩平方和的降幅中位数", 25, MUTED)
    label(im, (989, 383), f"{sp:.1f}%", 72, TEAL, "Bold")
    lo, hi = s["median_bootstrap95_pct"]
    label(
        im,
        (1782, 398),
        f"配对重采样 95% 区间   {lo:.1f}–{hi:.1f}%",
        23,
        MUTED,
        anchor="rm",
    )
    ImageDraw.Draw(im).line((990, 466, 1810, 466), fill=LINE, width=2)
    for j, (t, k, units) in enumerate(
        [
            ("持握接触法向力", "final_normal_N", "N"),
            ("重新张开正机械功", "reopen_positive_work_J", "J"),
            ("持握中最大转角", "rotation_deg", "°"),
        ]
    ):
        y = 574 + 93 * j
        a, b = [s["powered_" + kind][k][2] for kind in ("stock", "preload")]
        label(im, (989, y), t, 26, TEXT)
        label(im, (1553, y), f"{a:.2f} {units}", 28, BLUE, "Medium", anchor="rm")
        label(im, (1812, y), f"{b:.2f} {units}", 28, TEAL, "Medium", anchor="rm")
    label(im, (1553, 500), "原手中位数", 21, MUTED, anchor="rm")
    label(im, (1812, 500), "预紧中位数", 21, MUTED, anchor="rm")
    label(im, (989, 856), "保持与张开分开核算，正机械功只累计正向功率。", 24, MUTED)
    label(im, (989, 905), "不能据此确定电池续航、电流或实际温升。", 24, MUTED)
    footer(
        im,
        "仿真采用等效力矩曲线，断电表现另计。随机检验覆盖 120–300 g 以及 44–48 mm 直径。",
        "固定右腕    /    正常重力",
    )
    im.save(dest / "effort.png")


def recovery_chart(measures, dest):
    im = page(
        "从无源握持恢复供电",
        "POWER-UP TRANSIENT",
        "圆柱   /   22 个电机   /   恢复后 400 ms",
        7,
    )
    panel(im, (60, 166), 1780, 803)
    label(im, (103, 224), "单个电机绝对扭矩的最大值", 30, TEXT, "Bold")
    legend(im, 1025, 226, AMBER, "立即恢复增益")
    legend(im, 1400, 226, TEAL, "320 ms 渐进恢复")
    lines = []
    for label_, color in [("cut", AMBER), ("soft_cut", TEAL)]:
        with np.load(CONTACT / "restore" / f"cylinder_{label_}_drive.npz") as z:
            b = int(z["stop"])
            vals = np.max(abs(z["tau"][b - 10 : b + 401]), axis=1)
            lines.append((vals, color))
    graph(
        im,
        (196, 341, 1784, 635),
        lines,
        10,
        410,
        410,
        0.0,
        1.0,
        "N·m",
        100,
        zero=10,
        step=1,
    )
    label(im, (105, 751), "随机样本中位数", 24, MUTED)
    for j, (key, title, unit) in enumerate(
        [
            ("powerup_jump_Nm", "最大单步扭矩变化", "N·m"),
            ("powerup_peak_Nm", "上电阶段峰值", "N·m"),
            ("clear_ms", "恢复到圆柱脱离", "ms"),
        ]
    ):
        x = 110 + 575 * j
        y = 809
        label(im, (x, y), title, 25, TEXT)
        a, b = [measures[k][key][2] for k in ("cut", "soft_cut")]
        fmt = ".0f" if key == "clear_ms" else ".3f"
        label(im, (x, 887), f"{a:{fmt}}", 36, AMBER, "Bold")
        label(im, (x + 151, 887), "→", 33, MUTED)
        label(im, (x + 230, 887), f"{b:{fmt}} {unit}", 36, TEAL, "Bold")
    footer(
        im,
        "上电时关节可能处于指令范围之外。渐进方案降低驱动增益并同步恢复前馈，须有对应的驱动能力。",
        "同一组 64 支圆柱",
    )
    im.save(dest / "recovery.png")


def staged_chart(r, dest):
    im = page(
        "让拇指先离开，减少松手时的指尖挤压",
        "RELEASE SEQUENCE",
        "64 组圆柱   /   固定右腕   /   30 s 断电",
        8,
    )
    cols = [88, 672, 1256]
    for x, k, c, title in zip(
        cols,
        ["cut", "soft_cut", "stage_cut"],
        [BLUE, AMBER, TEAL],
        ["直接恢复", "渐进恢复", "渐进恢复，拇指先动"],
        strict=True,
    ):
        panel(im, (x - 24, 166), 553, 638)
        label(im, (x + 4, 221), title, 32, c, "Bold")
        v = r[k]
        label(im, (x + 4, 298), "张开行程中 22 轴均方根误差", 24, MUTED)
        label(im, (x + 2, 387), f"{v['stroke_rms_22_deg'][2]:.3f}°", 67, c, "Bold")
        for j, (key, t, f) in enumerate(
            [
                ("powerup_peak_Nm", "上电阶段峰值", ".3f"),
                ("clear_ms", "松手时间", ".0f"),
                ("reopen_all_max_abs_deg", "静止段最大误差", ".3f"),
            ]
        ):
            val = v[key][2]
            u = (" N·m", " ms", "°")[j]
            label(im, (x + 4, 507 + 66 * j), t, 23, TEXT)
            label(
                im,
                (x + 490, 507 + 66 * j),
                f"{val:{f}}" + u,
                27,
                c,
                "Medium",
                anchor="rm",
            )
        ImageDraw.Draw(im).line((x + 3, 694, x + 488, 694), LINE, 2)
        label(im, (x + 4, 745), "出现电机触限的样本", 23, TEXT)
        label(
            im,
            (x + 490, 745),
            f"{v['saturated']} / {v['n']}",
            29,
            c,
            "Bold",
            anchor="rm",
        )
    label(
        im,
        (67, 868),
        "拇指先动 240 ms。各指独立伸展 1.3 秒，速度曲线不变。",
        31,
        TEXT,
        "Medium",
    )
    label(
        im,
        (67, 930),
        "空手深屈指时，拇指会受其他指节阻挡。分时释放只在圆柱握姿下取得了上述结果。",
        26,
        MUTED,
    )
    footer(
        im,
        "除触限次数外均为样本中位数。渐进组的张开误差从 400 ms 上电过渡结束时计算。",
        "接触保持到实际脱离",
    )
    im.save(dest / "release.png")


def compact(value):
    if isinstance(value, dict):
        return {k: compact(v) for k, v in value.items() if k not in ("rows",)}
    if isinstance(value, list):
        return [compact(v) for v in value]
    if isinstance(value, float) and abs(value) > 0.001:
        return round(value, 7)
    return value


def save_stats(dest=DEST):
    dest.mkdir(exist_ok=True, parents=True)
    bench = group("bench")
    paired_results, rows = paired(group("powered"), group("paired"), group("trim"))
    restore = group("restore") | group("staged")
    n = len(rows["cut_preload"])
    rec = recovery(restore, n)
    holdout = group("confirm")
    confirm = recovery(holdout, len(holdout) // 2, ("cut", "stage_cut"))
    seen = {v["test"]["seed"] for v in restore.values()}
    assert not seen.intersection(v["test"]["seed"] for v in holdout.values())
    audit = read(AUDIT / "audit.json")
    traces = audit["traces"]
    audited = {
        "n": len(traces),
        **{
            k: max(v[k] for v in traces.values())
            for k in (
                "max_dynamic_residual_Nm",
                "contact_replay_error_N",
                "max_motor_replay_Nm",
                "index_spring_peak_Nm",
            )
        },
    }
    cases = {
        k: v
        for k, v in traces.items()
        if k
        in (
            "balance/flat_native_preload_1",
            "balance/flat_native_taper_1",
            "bench/cylinder_preload_cut",
            "bench/short_preload_cut",
            "restore/cylinder_soft_cut_drive",
            "staged/cylinder_stage_cut_drive",
        )
    }
    result = {
        "percentiles": LEVELS,
        "paired": paired_results,
        "recovery": rec,
        "recovery_holdout": confirm,
        "validation": audited,
        "breakdown": cases,
        "precision": {
            phase: read(ROOT / "blind" / phase / "summary.json")
            for phase in ("short", "challenge", "edge", "delay")
        },
        "packets": read(ROOT / "bus/summary.json"),
        "runtime": read(ROOT / "blind/runtime.json"),
    }
    with (dest / "motors.csv").open("w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(
            [
                "shape",
                "joint",
                "index",
                "stock_rms_Nm",
                "arch_rms_Nm",
                "preload_rms_Nm",
                "cut_rms_Nm",
            ]
        )
        for shape in ("cylinder", "short", "near", "far"):
            r = [
                bench[shape + "_" + k]["motor_rms_hold_Nm"]
                for k in (
                    "stock_powered",
                    "arch_powered",
                    "preload_powered",
                    "preload_cut",
                )
            ]
            for j, name in enumerate(audit["joints"]):
                out.writerow([shape, name, j, *[x[j] for x in r]])
    fields = (
        "final_normal_N",
        "min_normal_N",
        "min_opposed_x_N",
        "final_opposed_x_N",
        "torque_cost_Nm2",
        "reopen_torque_cost_Nm2",
        "reopen_positive_work_J",
        "drift_mm",
        "rotation_deg",
        "retained",
        "aligned",
        "clear_ms",
        "opened",
        "reopen_all_max_abs_deg",
        "reopen_tail_pp_deg",
        "speed_ratio",
        "torque_ratio",
        "firmware_violations",
        "saturated",
        "depth_prop_mm",
        "depth_self_mm",
        "pressure_support_N",
    )
    with (dest / "trials.csv").open("w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(
            [
                "group",
                "case",
                "mass_kg",
                "radius_mm",
                "friction",
                "wrist_deg",
                *fields[:-1],
                "support_peak_N",
            ]
        )
        for tag, data in [
            ("bench", bench),
            ("empty", group("empty")),
            ("balance", group("balance")),
            ("long", group("long")),
            *[(k, {str(j): v for j, v in enumerate(a)}) for k, a in rows.items()],
        ]:
            for name, r in data.items():
                t = r["test"]
                obj = t["shape"] != "empty"
                out.writerow(
                    [
                        tag,
                        name,
                        t["mass"] if obj else None,
                        t["radius"] if obj else None,
                        t["mu"] if obj else None,
                        t["wrist"],
                        *[r.get(k) for k in fields[:-1]],
                        r["support_peak_N"],
                    ]
                )
    with (dest / "release.csv").open("w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        fields = (
            "powerup_outside_command_count",
            "powerup_jump_Nm",
            "powerup_peak_Nm",
            "reopen_motor_peak_Nm",
            "stroke_rms_22_deg",
            "stroke_peak_22_deg",
            "reopen_all_max_abs_deg",
            "reopen_tail_pp_deg",
            "clear_ms",
            "opened",
            "saturated",
            "firmware_violations",
        )
        out.writerow(["name", *fields])
        all_releases = restore | {"validation_" + k: v for k, v in holdout.items()}
        for name, v in sorted(all_releases.items()):
            out.writerow([name, *[v[k] for k in fields]])
    with (dest / "servo.csv").open("w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        fields = (
            "movement_rms_deg",
            "movement_peak_deg",
            "overshoot_deg",
            "worst_tail_abs_deg",
            "worst_tail_pp_deg",
            "all_joints_pp_deg",
            "peak_amp_deg",
            "motor_pp_Nm",
            "max_effort_ratio",
            "max_velocity_ratio",
            "firmware_violations",
            "quiet",
            "precise",
            "valid",
            "pass",
        )
        out.writerow(["group", "mode", "case", *fields])
        for tag, modes in result["precision"].items():
            for mode, v in modes.items():
                for k, metrics in v["rows"].items():
                    out.writerow([tag, mode, k, *[metrics[field] for field in fields]])
        for k, metrics in read(ROOT / "bus/metrics.json").items():
            out.writerow(
                [metrics["kind"], "local", k, *[metrics[field] for field in fields]]
            )
    result["joint_names"] = audit["joints"]
    result["elastic_law"] = {
        "active": preload()["joints"].tolist(),
        "flexion": FLEX.tolist(),
    }
    write_json(dest / "summary.json", compact(result))
    print("audited", audited)
    print("paired", n, "gain", paired_results["savings_pct"])
    for k in ("cut", "soft_cut", "stage_cut"):
        v = rec[k]
        print(
            k,
            v["opened"],
            v["saturated"],
            np.round(
                [v[y][2] for y in ("stroke_rms_22_deg", "powerup_jump_Nm", "clear_ms")],
                4,
            ),
        )
    effort_chart(bench, result, dest)
    recovery_chart(rec, dest)
    staged_chart(rec, dest)
    for name in ("fist", "hold", "precision", "delay", "opened"):
        p = BOARD / (name + ".png")
        if p.exists():
            shutil.copyfile(p, dest / p.name)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=DEST)
    save_stats(p.parse_args().out)
