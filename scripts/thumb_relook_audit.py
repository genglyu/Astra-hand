"""Check complete paired denominators, sensitivity to late or misaligned cameras and servo quantization."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from thumb_pause_data import write_csv
from thumb_relook_data import jobs
from thumb_relook_eval import cache, row
from thumb_relook_fit import archive, infer, prepare, risk
from thumb_relook_rust import MODES


def rows(folder, file):
    with (folder / file).open() as f:
        return list(csv.DictReader(f))


def difference(a, b):
    diff = np.array(a, dtype=int) - np.array(b, dtype=int)
    w = int(sum(diff > 0))
    l = int(sum(diff < 0))
    return w, l, float(f"{binomtest(w, w + l).pvalue:.7g}") if w + l else 1.0


def check_online(folder, k):
    recorded = rows(folder, k + "_decisions.csv")
    live = rows(folder, k + "_online.csv")
    paired = rows(folder, k + "_paired.csv")
    for case, d, o, p in zip(jobs(k), recorded, live, paired, strict=True):
        for r in (d, o, p):
            assert (int(r["seed"]), int(r["sub"])) == (case[0], case[3])
        for key in (
            "ok",
            "status",
            "stamp",
            "action",
            "regrip",
            "hold",
            "launch",
            "used",
        ):
            assert d[key] == o[key]
        assert int(o["extra"]) == int(bool(int(d["stamp"])))
        assert d["ok"] == p["full"]
        if d["stamp"] != "100":
            assert p["delayed"] == p["local"]
        if d["status"] == "launched":
            assert d["safe"] == o["safe"] and d["restored"] == o["restored"]
        if d["ok"] == "1":
            assert d["status"] == "launched"
            assert all(
                int(d[j])
                for j in (
                    "passed",
                    "safe",
                    "turn",
                    "solo",
                    "stable",
                    "restored",
                    "ready",
                )
            )
            assert d["hold"] == "0" or o["clamped"] == "1"
            assert d["regrip"] == "0" or d["grip_verified"] == "1"
    return recorded, paired


def physical(folder, k):
    cases = jobs(k)
    data = rows(folder, k + "_rust.csv")
    _, paired = check_online(folder, k)
    for (c, m), r in zip(((c, m) for c in cases for m in MODES), data, strict=True):
        assert (int(r["seed"]), int(r["sub"]), r["policy"]) == (c[0], c[3], m)
        assert int(r["used"]) == int(int(r["stamp"]) > 0)
        if r["status"] == "launched":
            assert int(r["writes"]) == int(r["launch"]) + 1040 <= 2000
            passed = all(
                r[j] == "1" for j in ("safe", "turn", "solo", "stable", "restored")
            )
            if int(r["hold"]):
                passed = passed and r["clamped"] == "1"
            if int(r["regrip"]):
                passed = passed and r["again"] == "1"
            assert r["outcome"] == ("success" if passed else "failure")
        else:
            assert r["outcome"] == "unknown" and r["ok"] == "0"
        assert int(r["ok"]) == (r["outcome"] == "success")
    summary = []
    for sub in sorted({c[3] for c in cases}):
        by = {
            m: [r for r in data if r["policy"] == m and int(r["sub"]) == sub]
            for m in MODES
        }
        for name, group in by.items():
            active = [a for a in group if a["status"] == "launched"]
            repaired = [r for r in active if int(r["regrip"])]
            ok = [int(r["ok"]) for r in group]
            extra = [r for r in group if int(r["stamp"])]
            stats = {
                "split": k,
                "sub": sub,
                "policy": name,
                "n": len(group),
                "ok": sum(ok),
                "writes": sum(int(a["writes"]) for a in group),
                "unknown": len(group) - len(active),
                "first": sum(int(a["first"]) for a in group),
                "extra": len(extra),
                "used": sum(int(r["used"]) for r in extra),
                "regrip": len(repaired),
                "grip_ok": sum(a["again"] == "1" for a in repaired),
                "restored_again": sum(a["restored"] == "1" for a in repaired),
                "success_again": sum(a["ok"] == "1" for a in repaired),
                "bad_launch": sum(a["restored"] == "0" for a in active),
                "limits_failed": sum(a["safe"] == "0" for a in active),
                "launch_mean": round(
                    float(np.mean([int(a["launch"]) for a in active])), 3
                ),
            }
            for tag in ("previous", "local", "float"):
                ref = (
                    [int(r[name]) for r in paired if int(r["sub"]) == sub]
                    if tag == "float"
                    else [int(r["ok"]) for r in by[tag]]
                )
                stats[tag + "_gain"], stats[tag + "_loss"], stats[tag + "_p"] = (
                    difference(ok, ref)
                )
            summary.append(stats)
    return summary


def sensitivities(folder, k):
    mod = json.loads((folder / "policy.json").read_text())
    d = archive(folder, k)
    pred = cache(mod, d)
    choices = [row(mod, d, pred, i, "full") for i in range(len(d["cases"]))]
    tries = {}
    for tag, delta in [
        ("nominal", None),
        ("y-1", (0, -1, 0, 0)),
        ("y+1", (0, 1, 0, 0)),
        ("angle-1", (0, 0, -1, 0)),
        ("angle+1", (0, 0, 1, 0)),
        ("late", None),
        ("no_thumb", None),
    ]:
        p = list(pred)
        if delta is not None:
            # Only the second frame's estimator changes. It cannot affect
            # whether to regrip, the first reviewer, or the exposure decision.
            z = d | {"view": d["view"] + delta, "after_view": d["after_view"] + delta}
            p = cache(mod, z)
        if tag == "no_thumb":
            for again in (False, True):
                ix, fields, _, _ = prepare(d, again)
                skill = mod["return" if again else "normal"]
                a, t = p[1 + int(again)]
                act = a.copy()
                ids = np.arange(len(ix)) if again else ix
                for j, x in enumerate(fields):
                    act[ids, j] = infer(skill["heads"][j], x)[:, :8].argmax(1)
                p[1 + int(again)] = (act, t)
        tries[tag] = [
            row(mod, d, p, i, "delayed" if tag == "late" else "full")
            for i in range(len(choices))
        ]
    sets = []
    detectors = []
    scores = {name: risk(mod, d, name) for name in mod["risk"]}
    for sub in sorted({c[3] for c in d["cases"]}):
        subset = [i for i, a in enumerate(choices) if a["sub"] == sub]
        ix = np.array([i for i in subset if d["available"][i]])
        bad = d["y"][ix, 0, 1] == 0
        for name, v in scores.items():
            alert = v[ix] > mod["cutoff"]
            detectors.append(
                {
                    "sub": sub,
                    "signal": name,
                    "n": len(ix),
                    "bad": int(sum(bad)),
                    "miss": int(sum(bad & ~alert)),
                    "extra": int(sum(~bad & alert)),
                    "outside": int(sum(alert & ~d["allowed"][ix])),
                }
            )
        for label, data in tries.items():
            for i in subset:
                assert (
                    choices[i]["stamp"] == data[i]["stamp"]
                    and choices[i]["regrip"] == data[i]["regrip"]
                )
            success = [data[i]["ok"] for i in subset]
            w, l, p = difference(success, [choices[i]["ok"] for i in subset])
            sets.append(
                {
                    "sub": sub,
                    "variant": label,
                    "n": len(subset),
                    "ok": sum(success),
                    "changed": sum(
                        choices[i]["action"] != data[i]["action"] for i in subset
                    ),
                    "gain": w,
                    "loss": l,
                    "p": p,
                    "limits_failed": sum(
                        1 - data[i]["safe"]
                        for i in subset
                        if data[i]["status"] == "launched"
                    ),
                }
            )
    return sets, detectors


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--skip-rust", action="store_true")
    args = p.parse_args()
    check_online(args.folder, "old")
    results = []
    sal = []
    alerts = []
    for split in ("test", "fine"):
        check_online(args.folder, split)
        if not args.skip_rust:
            results.extend(physical(args.folder, split))
        u, v = sensitivities(args.folder, split)
        sal.extend(u)
        alerts.extend(v)
    write_csv(args.folder / "sensitivity.csv", sal)
    write_csv(args.folder / "recognition.csv", alerts)
    if results:
        write_csv(args.folder / "rust_summary.csv", results)
