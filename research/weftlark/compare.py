"""Build a standalone comparison from paired, frozen measurements (standard library)."""

import argparse
import json

from build import HERE, REPORTS, check, read, unique

OUT = REPORTS / "weftlark/control.html"
PEN = "pen/thumb_relook/"
OTHER = "relook/"
STEPS = {"2": "0.5 ms", "1": "1 ms", "4": "0.25 ms"}
GROUPS = {"all": "全部起点", "nominal": "常规扰动", "shift": "扩大扰动"}


def entry(name, n, ok, first, extra, used, violations, **fields):
    n, ok, first, extra, used, violations = map(
        int, (n, ok, first, extra, used, violations)
    )
    check(0 <= ok <= n and n > 0, "Bad denominator")
    check(0 <= used <= extra <= n and 0 <= first <= n, "Impossible observations")
    check(0 <= violations <= n - ok, "Physical violation passed")
    return dict(
        name=name,
        n=n,
        ok=ok,
        first=first,
        extra=extra,
        used=used,
        limits=violations,
        **fields,
    )


def paired(a, b, gain, loss, interval=None):
    gain, loss = int(gain), int(loss)
    both = a["ok"] - loss
    neither = a["n"] - both - gain - loss
    check(a["n"] == b["n"], "Incomparable denominators")
    check(
        min(gain, loss, both, neither) >= 0 and both + gain == b["ok"],
        "Mismatched pairs",
    )
    data = {
        "a": a,
        "b": b,
        "gain": gain,
        "loss": loss,
        "both": both,
        "neither": neither,
    }
    if interval is not None:
        data["interval"] = [float(x) for x in interval]
    return data


def spin():
    def table(name, fields, n, keep=lambda r: True):
        return unique(
            [r for r in read(PEN + name + ".csv") if keep(r)],
            lambda r: tuple(r[f] for f in fields.split()),
            n,
        )

    confirm = table("confirmation", "sub policy", 15)
    timing = table(
        "deadline",
        "sub",
        3,
        lambda r: r["split"].startswith("confirm") and r["stamp"] == "all",
    )
    effect = table("effect", "sub treatment base", 18)
    motion = table("motor", "sub method base", 21)
    grip = table("cue", "sub policy", 12)
    values = table("value", "sub policy", 9)
    signals = table("signal", "sub", 3)
    cooperative = table("pair_summary", "sub method", 15)
    combinations = table("pair_effects", "sub label", 6)
    limits = table("options_summary", "sub", 3)
    results = {}
    for sub, label in STEPS.items():
        options = {}
        for key, name in (
            ("previous", "按需夹稳"),
            ("local", "局部调整与重夹"),
            ("full", "按需补拍"),
            ("always_late", "可拍时都晚拍"),
        ):
            r = confirm[sub, key]
            options[key] = entry(
                name,
                r["n"],
                r["ok"],
                r["first"],
                r["extra"],
                r["extra"],
                r["limits_failed"],
                invalid=int(r["invalid"]),
                unknown=int(r["unknown"]),
            )
        t = timing[sub,]
        check(int(t["views"]) == options["full"]["extra"], "Exposure count changed")
        options["matched"] = entry(
            "等同样久，无图",
            t["n"],
            t["matched"],
            t["n"],
            0,
            0,
            t["matched_limits"],
            invalid=int(t["matched_invalid"]),
            unknown=int(t["matched_unknown"]),
        )
        trials = {}
        for title, base, target in (
            ("松夹后调整", "previous", "local"),
            ("再看一眼", "local", "full"),
            ("只增加等待", "local", "matched"),
            ("同刻给图", "matched", "full"),
            ("改变补拍时机", "always_late", "full"),
        ):
            e = effect[sub, target, base]
            a, b = options[base], options[target]
            p = paired(a, b, e["gained"], e["lost"], (e["ci_low"], e["ci_high"]))
            check(
                (p["both"], p["neither"]) == (int(e["both"]), int(e["neither"])), title
            )
            trials[title] = p
        g = grip[sub, "cue_all"]
        m = motion[sub, "early_motor", "cue_all"]
        check(
            g["frames"] == m["used_frames"] and m["regrip_changes"] == "0",
            "Different cue",
        )
        trials["复用同一帧"] = paired(
            entry(
                "只用图判重夹",
                g["n"],
                g["ok"],
                0,
                g["frames"],
                g["frames"],
                g["limits"],
                invalid=int(g["invalid"]),
                unknown=int(g["unknown"]),
            ),
            entry(
                "再用于选拨法",
                m["n"],
                m["ok"],
                0,
                m["used_frames"],
                m["used_frames"],
                m["limits"],
                invalid=int(m["invalid"]),
                unknown=int(m["unknown"]),
            ),
            m["gain"],
            m["loss"],
        )
        v = values[sub, "value_motor"]
        a = values[sub, "early_motor"]
        trials["按任务收益拍摄"] = paired(
            *[
                entry(
                    name,
                    r["n"],
                    r["ok"],
                    0,
                    r["frames"],
                    r["frames"],
                    r["limits"],
                    invalid=int(r["invalid"]),
                    unknown=int(r["unknown"]),
                )
                for name, r in (("能拍就拍", a), ("按需取像", v))
            ],
            v["always_gain"],
            v["always_loss"],
        )
        time = signals[sub,]
        check(
            int(time["no_signal_timeout"]) + int(time["no_signal_grip"])
            == int(time["n"]),
            "Missed cue counted as permission",
        )
        trials["推迟开始信号"] = paired(
            *[
                entry(
                    label_,
                    time["n"],
                    time[key + "_ok"],
                    0,
                    0,
                    0,
                    time[key + "_limits"],
                    invalid=int(time[key + "_invalid"]),
                    unknown=int(time[key + "_unknown"]),
                )
                for label_, key in (("按原时间", "edge"), ("晚 25 ms", "late"))
            ],
            time["gained"],
            time["lost"],
        )
        combo = combinations[sub, "ok"]
        policies = []
        for method, tag in (("additive", "各自决定"), ("joint", "联合决定")):
            r = cooperative[sub, method]
            check(r["n"] == combo["n"], "Different regrip population")
            check(int(r["three"]) <= int(r["ok"]), "Three-point pass without nominal")
            policies.append(
                entry(
                    tag,
                    r["n"],
                    r["ok"],
                    r["n"],
                    0,
                    0,
                    r["limit"],
                    invalid=int(r["invalid"]),
                    unknown=int(r["unknown"]),
                    robust=int(r["three"]),
                    combined=int(r["both"]),
                )
            )
        joint = cooperative[sub, "joint"]
        test = paired(*policies, joint["additive_ok_gain"], joint["additive_ok_loss"])
        test["gained_three"] = int(joint["additive_three_gain"])
        test["lost_three"] = int(joint["additive_three_loss"])
        check(
            policies[0]["robust"] + test["gained_three"] - test["lost_three"]
            == policies[1]["robust"],
            "Unmatched velocity experiment",
        )
        test["lost_pair"] = int(combo["both_help_then_fail"])
        test["only_pair"] = int(combo["only_both"])
        trials["两指配合"] = test
        h = limits[sub,]
        check(
            sum(
                int(h[k])
                for k in (
                    "one_action_for_three",
                    "separate_actions_only",
                    "at_least_one_unreachable",
                )
            )
            == int(h["n"]),
            "Unclassified handoff",
        )
        results[label] = {"pairs": trials, "handoff": h}
    return results


def sticks():
    rows = unique(
        read(OTHER + "stick_memory.csv"), lambda r: (r["group"], r["method"]), 15
    )
    result = {}
    for group, label in GROUPS.items():
        key = "double" if group == "shift" else group
        options = {}
        for method, name in (
            ("prior", "原位重抓"),
            ("mean", "记住平均偏移"),
            ("fingers", "依关节读数修正"),
            ("camera", "每次看筷子"),
            ("policy", "按需看筷子"),
        ):
            r = rows[key, method]
            options[method] = entry(
                name, r["n"], r["ok"], r["block"], r["attempts"], r["used"], r["limits"]
            )
        trials = {}
        for title, base, target in (
            ("记住偏移", "prior", "mean"),
            ("逐场预测", "mean", "fingers"),
            ("补看筷子", "mean", "camera"),
            ("按需取像", "camera", "policy"),
        ):
            s = rows[key, target]
            trials[title] = paired(
                options[base], options[target], s[base + "_gain"], s[base + "_loss"]
            )
        result[label] = {"pairs": trials}
    return result


def rotate(task):
    summary = unique(
        read(OTHER + "summary.csv"),
        lambda r: (r["task"], r["setting"], r["method"]),
        35,
    )
    pairs = unique(read(OTHER + "paired.csv"), lambda r: (r["task"], r["setting"]), 7)
    results = {}
    for key, label in GROUPS.items():
        variants = {}
        for name, description in (
            ("base", "原指法"),
            ("local", "只用关节读数"),
            ("always", "首帧可用就补拍"),
            ("policy", "学会按需补拍" if task == "apple" else "局部选指，不拍"),
        ):
            r = summary[task, key, name]
            variants[name] = entry(
                description,
                r["n"],
                r["passed"],
                r["other_frame"],
                r["look"],
                r["used"],
                r["violation"],
                work=float(r["mean_work"]),
                ms=float(r["mean_ms"]),
            )
        p = pairs[task, key]
        trials = {}
        for title, base in (
            ("与原指法比", "base"),
            ("与关节反馈比", "local"),
            ("与可拍就拍比", "always"),
        ):
            if task == "ball" and base == "local":
                check(
                    variants[base]["ok"] == variants["policy"]["ok"]
                    and p["local_gain"] == p["local_loss"] == "0",
                    "Ball policy changed",
                )
                continue
            trials[title] = paired(
                variants[base], variants["policy"], p[base + "_gain"], p[base + "_loss"]
            )
        results[label] = {"pairs": trials}
    return results


def preferences():
    records = unique(read(OTHER + "preferences.csv"), lambda r: r["name"], 4)
    variants = {}
    for method, name in (
        ("success", "成功优先"),
        ("plus20", "期望增幅 ≤ 20%"),
        ("plus05", "期望增幅 ≤ 5%"),
    ):
        r = records[method]
        variants[method] = entry(
            name,
            r["n"],
            r["passed"],
            0,
            0,
            0,
            r["violations"],
            work=float(r["work"]),
            change=float(r["change_pct"]),
        )
    return {
        title: paired(
            variants["success"],
            variants[k],
            records[k]["success_gain"],
            records[k]["success_loss"],
        )
        for title, k in (("期望 20%", "plus20"), ("期望 5%", "plus05"))
    }


def dataset():
    ball = rotate("ball")
    ball["做功偏好复测"] = {"pairs": preferences()}
    return {"pen": spin(), "sticks": sticks(), "apple": rotate("apple"), "ball": ball}


def render():
    data = json.dumps(
        dataset(), ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    template = (HERE / "control.html.in").read_text()
    check(template.count("__STUDIES__") == 1, "Unexpected template")
    return template.replace("__STUDIES__", data.replace("<", "\\u003c"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write", action="store_true", help="Rebuild the local comparison"
    )
    opts = parser.parse_args()
    page = render()
    if opts.write:
        OUT.write_text(page)
    check(OUT.read_text() == page, "Stale comparison. Run compare.py --write.")
    print("Verified paired comparisons in", OUT)
