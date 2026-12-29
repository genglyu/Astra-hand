"""Read frozen domain evidence. No controller, simulator or online protocol imports."""

import argparse
import csv
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REPORTS = ROOT / "reports"
PAGE = REPORTS / "weftlark/index.html"
DESK = "pen/episodes.csv"
COIN = "skills/cycles_brake_fusion_oriented.jsonl"


def check(test, why):
    if not test:
        raise ValueError(why)


def read(name):
    with (REPORTS / name).open(encoding="utf-8", newline="") as f:
        if name.endswith(".jsonl"):
            return [json.loads(line) for line in f]
        return list(csv.DictReader(f))


def flag(v):
    check(type(v) is bool or v in ("0", "1", "True", "False"), f"Invalid flag {v!r}")
    return v in (True, "1", "True")


def count(rows, field):
    return sum(flag(r[field]) for r in rows)


def unique(rows, key, size):
    data = {key(r): r for r in rows}
    check(len(data) == len(rows) == size, f"Expected {size} distinct records")
    return data


def opposite(rows, pairs):
    data = unique(rows, lambda r: (r["group"], r["pair"], r["sign"]), 2 * pairs)
    check(
        all((g, p, str(-int(s))) in data and s in ("-1", "1") for g, p, s in data),
        "Unpaired loads",
    )
    return data


def pen_record(r):
    success, stop, confirmed = map(
        flag, (r["success"], r["sensor_stop"], r["confirmed"])
    )
    check(confirmed == (success and stop), f"Bad confirmation in episode {r['id']}")
    check(
        not success or flag(r["full_safe"]),
        "A violation cannot be cleared by a later turn",
    )
    return {
        "case": "desk/" + r["id"],
        "file": "reports/" + DESK,
        "subset": r["run"],
        "id": r["id"],
        "online": stop,
        "physical": success,
        "matched": confirmed,
        "original": {
            k: r[k]
            for k in (
                "group",
                "pair",
                "sign",
                "turn_pass",
                "spin_attempts",
                "first_violation_ms",
                "first_violation_stage",
                "violations",
                "full_safe",
                "success",
                "sensor_stop",
                "confirmed",
            )
        },
    }


def coin_record(r):
    score = r["score"]
    stages = [
        r["pickup_passed"],
        r["handoff_passed"],
        r["third"]["start_passed"],
        score["passed"],
    ]
    check(
        all(type(v) is bool for v in stages) and stages == sorted(stages, reverse=True),
        "Inconsistent cumulative stages",
    )
    passing = stages[-1]
    stop = r["outcome"] == "confirmed"
    return {
        "case": "coin/" + r["id"],
        "file": "reports/" + COIN,
        "subset": "cycles_brake_fusion_oriented",
        "id": r["id"],
        "online": stop,
        "physical": passing,
        "matched": stop and passing,
        "original": {
            "pickup_passed": stages[0],
            "handoff_passed": stages[1],
            "third.start_passed": stages[2],
            "score.passed": passing,
            "outcome": r["outcome"],
            "score.failures": score["failures"],
        },
    }


def records(pens):
    desk = [r for r in pens if r["run"] == "sweep/sensor"]
    opposite(desk, 96)
    coins = read(COIN)
    unique(coins, lambda r: r["id"], 32)
    unique(desk, lambda r: r["id"], 192)
    for r in [*map(pen_record, desk), *map(coin_record, coins)]:
        # These are domain observations only. Never invent events from a summary.
        yield {
            "world": "simulation",
            "use": "offline_analysis",
            "weftlark_outcome": "unknown",
            **r,
        }


def summary(pens, rows):
    desk = [r for r in rows if r["case"].startswith("desk/")]
    coins = [r for r in rows if r["case"].startswith("coin/")]
    split = Counter((r["physical"], r["online"]) for r in desk)
    both, miss, false, neither = (
        split[k] for k in [(True, True), (True, False), (False, True), (False, False)]
    )
    check((both, miss, false, neither) == (136, 16, 11, 29), "Desk baseline changed")
    pickup, first, ready = [
        sum(r["original"][k] for r in coins)
        for k in ("pickup_passed", "handoff_passed", "third.start_passed")
    ]
    results = {
        "desk": f"192 场中 {both + miss} 场物理通过，{both} 场同时获许可。漏确认 {miss}，误放行 {false}，两项都未通过 {neither}。",
        "coin": f"32 场中，提起 {pickup}，首次交接合格 {first}，具备第三段起姿 {ready}，整链通过 {count(coins, 'physical')}。在线报完成 {count(coins, 'online')} 次。",
    }

    entries = read("skills/auto.jsonl")
    kinds = Counter(r["sample"]["kind"] for r in entries if flag(r["score"]["passed"]))
    results["entry"] = (
        f"首组 {len(entries)} 场中，单牌通过 {kinds['card']} 场，硬币通过 {kinds['coin']} 场。"
    )

    def compare(data, names, pairs):
        groups = [opposite([r for r in data if r["run"] == n], pairs) for n in names]
        check(
            all(g.keys() == groups[0].keys() for g in groups),
            "Conditions differ across arms",
        )
        return [
            " / ".join(str(count(g.values(), f)) for g in groups)
            for f in ("success", "confirmed")
        ]

    physical, matched = compare(pens, ["relief/adaptive", "relief/relieve"], 80)
    results["relief"] = (
        f"原策略与减夹各 160 场。物理通过 {physical}，有效确认 {matched}。"
    )
    physical, matched = compare(
        read("pen/hold_independent.csv"), ["ontime", "late", "hold"], 12
    )
    results["delay"] = (
        f"准时、立即、保持各 24 场。物理通过 {physical}，有效确认 {matched}。"
    )

    vision = json.loads((REPORTS / "vision/long_gap.json").read_text())["long_gap"]
    a, b = (vision["continuous_sign"][k] for k in ("direct", "agreement"))
    results["vision"] = (
        f"{vision['placements']} 场中曾错向由 {a['ever_wrong']} 减至 {b['ever_wrong']}，始终不报由 {a['silent']} 增至 {b['silent']}。"
    )

    fitted, stock = [
        unique(
            [
                r
                for r in read("elastic/sizing.csv")
                if r["phase"] == "verify" and r["policy"] == policy
            ],
            lambda r: (r["seed"], r["initial_sha256"]),
            64,
        )
        for policy in ("fitted", "stock")
    ]
    check(
        fitted.keys() == stock.keys()
        and all(count(t.values(), "aligned") == 64 for t in (fitted, stock)),
        "Changed spring pairs",
    )
    column = "static_cost_Nm2"
    gain = statistics.median(
        1 - float(fitted[i][column]) / float(stock[i][column]) for i in fitted
    )
    work = [
        statistics.median(float(r["active_work_J"]) for r in arm.values())
        for arm in [stock, fitted]
    ]
    results["spring"] = (
        f"64 对圆柱持握，稳定段力矩平方和降幅中位数 {gain:.1%}。正机械功中位数从 {work[0]:.2f} 增至 {work[1]:.2f} J。"
    )

    dex = [r for r in read("pen/dex5s.csv") if r["suite"] == "new"]
    unique(dex, lambda r: r["seed"], 1024)
    rates = " / ".join(
        str(count(dex, k + "_pass")) for k in ["base", "thick", "adjusted"]
    )
    results["dex"] = (
        f"扩展组 1,024 个起点。原笔、加粗笔、加粗笔适配的通过数依次为 {rates}。"
    )

    cuts = [
        r
        for r in read("pen/thumb_spin/trials.csv")
        if r["policy"] == "refined" and r["group"] == "still"
    ]
    check(
        Counter((r["substeps"], r["cut_ms"]) for r in cuts)
        == Counter(
            (s, t) for s in ("1", "2", "4") for t in ("-1", "190", "260", "330")
        ),
        "Missing intervention",
    )
    normal = count([r for r in cuts if r["cut_ms"] == "-1"], "passed")
    results["inertia"] = (
        f"静止空气下三种步长通过 {normal}/3。三个时刻清除横向角速度后通过 {count(cuts, 'passed') - normal}/9。"
    )

    wind = [
        r
        for r in read("pen/thumb_once/trials.csv")
        if r["group"] == "draft" and r["substeps"] == "1"
    ]
    arms = [
        unique([r for r in wind if r["policy"] == k], lambda r: r["seed"], 128)
        for k in ("A", "fixed", "C", "shuffled")
    ]
    check(all(g.keys() == arms[0].keys() for g in arms), "Mismatched wind cases")
    check(
        all(r["frames"] == "1" and r["source_seed"] == i for i, r in arms[2].items()),
        "C needs one matched exposure",
    )
    rates = " / ".join(str(count(g.values(), "passed")) for g in arms)
    results["once"] = (
        f"较强气流、1 ms 步长，每组 128 场。原开环、重搜固定、单帧、错配图像分别通过 {rates}。"
    )
    trials = read("pen/thumb_attention/pairs.csv")
    before, after = [
        unique([r for r in trials if r["policy"] == name], lambda r: r["seed"], 1536)
        for name in ("C", "band")
    ]
    check(
        len(trials) == 3072 and before.keys() == after.keys(),
        "Unmatched visual policies",
    )
    check(
        all(r["closed"] == "1" and r["writes"] == "1150" for r in trials),
        "Missing exit or write",
    )
    check(
        all(
            before[k]["frames"] == "1"
            and all(
                before[k][col] == after[k][col]
                for col in ("group", "substeps", "sum_ip")
            )
            for k in before
        ),
        "Different starting evidence",
    )
    frames = count(after.values(), "frames")
    results["attention"] = (
        f"1,536 对仿真。每场拍一帧成功 {count(before.values(), 'passed')} 场。按需拍 {frames} 帧，"
        f"成功 {count(after.values(), 'passed')} 场，视觉观测减少 {1 - frames / len(after):.1%}。"
    )
    live = read("pen/thumb_reliable/confirm/live.csv")
    arms = [
        unique([r for r in live if r["mode"] == mode], lambda r: r["seed"], 768)
        for mode in ("both", "fastwalk")
    ]
    check(len(live) == 1536 and arms[0].keys() == arms[1].keys(), "Drift pairing")
    check(
        all(r["writes"] == "1150" and r["closed"] == "1" for r in live),
        "Drift execution",
    )
    numbers = [
        f"拍 {count(arm.values(), 'frames')} 帧、成功 {count(arm.values(), 'passed')} 场"
        for arm in arms
    ]
    results["reliable"] = (
        f"各 768 场。零偏叠加线性漂移{numbers[0]}。零偏叠加快速随机游走{numbers[1]}。"
    )
    live = read("pen/thumb_timing/live.csv")
    arms = {
        name: unique(
            [r for r in live if r["policy"] == name], lambda r: r["seed"], 1152
        )
        for name in ("timed", "fixed350", "blind", "outer")
    }
    timed = arms["timed"]
    check(
        len(live) == 4608 and all(a.keys() == timed.keys() for a in arms.values()),
        "Timing pairing",
    )
    check(
        all(r["writes"] == "1150" and r["closed"] == "1" for r in live),
        "Timing execution",
    )
    results["thumb_timing"] = (
        f"伺服位置反馈带误差的 1,152 场仿真。自主择时拍 {count(timed.values(), 'frames')} 帧，"
        f"成功 {count(timed.values(), 'passed')} 场。每场 350 ms 都看成功 {count(arms['fixed350'].values(), 'passed')} 场，"
        f"只读关节成功 {count(arms['blind'].values(), 'passed')} 场。"
    )
    probe = unique(
        [r for r in read("pen/thumb_probe/shifted.csv") if r["stress"] == "normal"],
        lambda r: r["seed"],
        768,
    )
    check(
        all(
            int(r["writes"]) + int(r["held_ms"]) == 1150 and r["closed"] == "1"
            for r in probe.values()
        ),
        "Probe execution",
    )
    results["thumb_probe"] = (
        f"位置伺服带误差的 768 场仿真。试探、校准和调整拨笔后成功 {count(probe.values(), 'passed')} 场，"
        f"拍 {count(probe.values(), 'frames')} 帧。{sum(r['ask'] != '-1' for r in probe.values())} 场由触觉异常触发上层复核。"
    )
    inspections = unique(
        read("pen/thumb_inspect/review.csv"),
        lambda r: (r["group"], r["seed"], r["screen"]),
        256,
    )
    views = [[], []]
    for (group, seed, screen), row in inspections.items():
        other = inspections[group, seed, str(1 - int(screen))]
        check(row["spin"] == other["spin"], "Inspection prefix changed")
        check(
            not flag(row["complete"])
            or all(flag(row[k]) for k in ("spin", "seen", "pinch", "within")),
            "Inspection acceptance",
        )
        views[int(screen)].append(row)
    clear, blocked = views
    results["thumb_inspect"] = (
        f"人形转笔 128 对。无遮挡抬手 {count(clear, 'lift')} 次，遮挡时抬手 {count(blocked, 'lift')} 次。"
        f"包括末端复核在内，分别通过 {count(clear, 'complete')} 和 {count(blocked, 'complete')} 场。"
    )
    live = unique(
        read("pen/thumb_reseat/body_live.csv"), lambda r: (r["seed"], r["policy"]), 128
    )
    hand = [r for r in live.values() if r["policy"] == "request"]
    check(len(hand) == 64 and not count(hand, "first"), "Pre-launch camera schedule")
    half = unique(
        read("pen/thumb_reseat/half.csv"), lambda r: (r["seed"], r["policy"]), 640
    )
    fine = {
        key: count([r for r in half.values() if r["policy"] == key], "passed")
        for key in ("request", "still_request")
    }
    results["thumb_reseat"] = (
        f"人形按需复核拍 {count(hand, 'second')} 帧，转笔通过 {count(hand, 'passed')}/64。"
        f"固定腕 0.5 ms 时主动调整通过 {fine['request']}/160，保持原位通过 {fine['still_request']}/160。"
    )
    margins = unique(
        read("pen/thumb_margin/forecasts.csv"),
        lambda r: (r["seed"], r["sub"], r["variant"]),
        960,
    )
    local = [r for r in margins.values() if r["sub"] == "1" and r["variant"] == "local"]
    chosen = [r for r in local if r["decision"] == "candidate"]
    check(
        len(local) == 160
        and all(
            r["decision"] == "unknown" for r in margins.values() if r["sub"] == "4"
        ),
        "Margin scope",
    )
    results["thumb_margin"] = (
        f"1 ms 下局部模型选出 {len(chosen)}/160 场，其中 {count(chosen, 'both200')} 场通过三个目标偏差点。"
        f"全部 {count(local, 'both200')} 个三点通过的起点中，{sum(flag(r['both200']) and not flag(r['mid']) for r in local)} 个在中间点失败。"
    )
    pause = unique(
        read("pen/thumb_pause/online.csv"), lambda r: (r["seed"], r["sub"]), 624
    )
    shared = [
        [r for r in pause.values() if int(r["seed"]) >= 6140000 and r["sub"] == sub]
        for sub in ("1", "2")
    ]
    check(
        all(len(rows) == 120 for rows in shared)
        and all(
            flag(r["hold"]) == (int(r["eta"]) > 89)
            and (not flag(r["ok"]) or r["status"] == "launched")
            for rows in shared
            for r in rows
        ),
        "Shared waiting rule",
    )
    results["thumb_pause"] = (
        f"新起点每步长 120 场，按需选择夹持 {count(shared[0], 'hold')} 次。"
        f"1 和 0.5 ms 分别成功 {count(shared[0], 'ok')} 和 {count(shared[1], 'ok')} 场。"
    )
    spins = unique(
        read("pen/thumb_relook/confirmation.csv"), lambda r: (r["sub"], r["policy"]), 15
    )
    for (sub, method), r in spins.items():
        n = 480 if sub == "4" else 2400
        check(int(r["n"]) == int(r["first"]) == n, "Missing first frame")
        for base in ("local", "previous"):
            check(
                int(r["ok"]) - int(spins[sub, base]["ok"])
                == int(r[base + "_gain"]) - int(r[base + "_loss"]),
                f"Inconsistent spin comparison at {sub}, {method}",
            )
    old, hand, extra = [spins["2", k] for k in ("previous", "local", "full")]
    results["thumb_relook"] = (
        f"0.5 ms 独立确认 {old['n']} 场，局部调整与重夹使完成数从 {old['ok']} 增至 {hand['ok']}。"
        f"再按需补拍 {extra['extra']} 帧时完成 {extra['ok']} 场。"
    )
    sticks = unique(
        read("relook/stick_memory.csv"), lambda r: (r["group"], r["method"]), 15
    )
    fruit = unique(
        [r for r in read("relook/summary.csv") if r["setting"] == "all"],
        lambda r: (r["task"], r["method"]),
        15,
    )
    mean, eye = [sticks["all", k] for k in ("mean", "camera")]
    apple, ball = [fruit[k, "policy"] for k in ("apple", "ball")]
    check(
        mean["n"] == eye["n"] == apple["n"] == ball["n"] == "256"
        and int(mean["ok"]) + int(eye["mean_gain"]) - int(eye["mean_loss"])
        == int(eye["ok"])
        and int(ball["look"]) == int(ball["other_frame"]) == 0,
        "Camera comparison",
    )
    results["relook"] = (
        f"每项 256 场。筷子重抓用平均修正完成 {mean['ok']}，每次看图完成 {eye['ok']}。"
        f"苹果补拍 {apple['look']} 次完成 {apple['passed']}，球不拍完成 {ball['passed']}。"
    )
    return results


def catalog():
    data = json.loads((HERE / "catalog.json").read_text())
    pens = read(DESK)
    archive = list(records(pens))
    facts = summary(pens, archive)
    skills = data["skills"]
    studies = data["studies"]
    unique(studies, lambda r: r["id"], len(studies))
    used = set()
    for r in studies:
        check(len(set(r["skills"])) == len(r["skills"]) and r["skills"], r["id"])
        used.update(r["skills"])
        for path in r["links"].values():
            p = (ROOT / path).resolve()
            check(p.is_relative_to(ROOT) and p.is_file(), path)
        if r["id"] in facts:
            check("result" not in r, r["id"])
            r["result"] = facts.pop(r["id"])
            r["computed"] = True
        check(r["result"] and r["links"], r["id"])
    check(used == skills.keys() and not facts, "Unmapped skills or evidence")
    data["archive"] = archive
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    opts = p.add_mutually_exclusive_group()
    opts.add_argument(
        "--write", action="store_true", help="Rebuild only the HTML index"
    )
    opts.add_argument(
        "--records",
        action="store_true",
        help="Print historical desk and coin rows as JSONL",
    )
    opts.add_argument("--case", help="Inspect one historical example, e.g. desk/0")
    args = p.parse_args()
    if args.records or args.case:
        found = False
        for r in records(read(DESK)):
            if args.records or r["case"] == args.case:
                print(
                    json.dumps(
                        r, ensure_ascii=False, indent=None if args.records else 2
                    )
                )
                found = True
        if not found:
            p.error("Unknown historical case")
        return
    data = catalog()
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    html = (HERE / "page.html.in").read_text().replace("@CATALOG@", payload)
    if args.write:
        PAGE.parent.mkdir(parents=True, exist_ok=True)
        PAGE.write_text(html)
    elif PAGE.read_text() != html:
        sys.exit(
            "Stale offline index. Review the source changes and rebuild with --write."
        )
    print(
        len(data["studies"]),
        "studies,",
        len(data["skills"]),
        "skills,",
        sum(bool(r.get("computed")) for r in data["studies"]),
        "data summaries",
    )


if __name__ == "__main__":
    main()
