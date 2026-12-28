"""Preregistered paired estimators for fixed-wrist and desk-start pen comparisons."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from hand import ROOT
from pen_protocol import dump
from spiral_check import jobs
from spiral_desk import MODES
from spiral_spin import EXTRA, MAIN, OUT, tag

DEST = ROOT / "reports/spiral"
MEASURES = ("effort_Nm2s", "positive_J", "travel_rad", "saturated_joint_ms")
BASELINES = ("opposite", "mixed")
BOOTS = 10000


def save(path, records):
    with path.open("w", encoding="utf-8", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def clean(row):
    good = True
    for a in row["attempts"]:
        good = (
            good
            and a["peak_depth_mm"] < 1.3
            and a["peak_speed_ratio"] <= 1
            and a["command_violations"] == 0
            and not a["slip"]
            and "overlap_at_start" not in a["reasons"]
        )
        assert a["admissible"] == good and a["qualified"] == (good and a["success"])
        assert a["five"] == (a["turns"] == 5) and a["success"] == (not a["reasons"])


def load_fixed(folder):
    results = json.loads((folder / "checked.json").read_text())
    pending = jobs(folder)
    assert len(results) == len(pending)
    cases = defaultdict(dict)
    flat = []
    hashes = defaultdict(set)
    for (name, err, sha), (_, case, sign, mode) in zip(results, pending, strict=True):
        assert name == tag(case, sign, mode) and err < 1e-10
        row = json.loads((folder / "trials" / (name + ".json")).read_text())
        assert row["trace_sha256"] == sha and row["full_replay"] == (case["pair"] == 0)
        clean(row)
        first = (row["group"], row["pair"])
        hashes[first].add(row["attempts"][0]["initial_frame"])
        key = (*first, sign)
        cases[key][mode] = row
        fields = {
            "group": first[0],
            "pair": first[1],
            "sign": sign,
            "unit": row["unit"],
            "mode": mode,
            "mass_g": row["z"][0],
            "com_mm": row["z"][1],
            "friction": row["z"][2],
            "insert_fraction": row["z"][3],
        }
        for i, a in enumerate(row["attempts"], 1):
            entry = dict(fields, attempt=i)
            for k in (
                "turns",
                "five",
                "qualified",
                "admissible",
                "slip",
                "net",
                "min_radius",
                "wobble_deg",
                "span_mm",
                "peak_depth_mm",
                "peak_speed_ratio",
                "memory_in",
                "memory_out",
            ):
                entry[k] = a[k]
            entry["reasons"] = "|".join(a["reasons"])
            for stage in ("effort", "spin", "brake"):
                for metric in MEASURES:
                    entry[stage + "_" + metric] = a[stage][metric]
            flat.append(entry)
    assert all(len(v) == 1 for v in hashes.values())
    return cases, flat, max(x[1] for x in results)


def fixed_fields(x):
    a = x["attempts"]
    p = [y["qualified"] for y in a]
    return {
        "first": p[0],
        "second": p[1],
        "third": p[2],
        "by3": any(p),
        "all3": all(p),
        "one_and_no_drop": any(p) and not any(y["slip"] for y in a),
        "any_slip": any(y["slip"] for y in a),
        "unsafe": not a[-1]["admissible"],
        "five_before_stop": any(y["five"] and y["admissible"] for y in a),
        "later_only": any(p) and not p[0],
        "best_prefix": max([y["turns"] for y in a if y["admissible"]] + [0]),
    }


def comparison(v, baseline, units, *, ratio=False, absolute=False):
    """Resample whole hands. With two hands, group by the unordered device pair."""
    v = np.array(v, float)
    b = np.array(baseline, float)
    g = np.array(units)
    assert len(v) == len(b) == len(g) and g.size
    labels, cluster = np.unique(g, return_inverse=True)
    rng = np.random.default_rng(61229113)
    k = len(labels)
    idx = rng.integers(0, k, (BOOTS, k))
    count = np.bincount(cluster)
    inc = np.bincount(cluster, weights=v - b)
    den = np.bincount(cluster, weights=b) if ratio else count
    if ratio and (den <= 0).any():
        raise ValueError("Use an absolute difference when the baseline can be zero")
    scale = 1 if absolute else 100
    metric = "delta" if absolute else ("delta_pct" if ratio else "delta_pp")
    effects = scale * inc[idx].sum(1) / den[idx].sum(1)
    return {
        "n": len(v),
        "groups": k,
        "baseline_mean": float(b.mean()),
        "test_mean": float(v.mean()),
        metric: float(scale * inc.sum() / den.sum()),
        "ci95": np.percentile(effects, [2.5, 97.5]).tolist() if k > 1 else None,
    }


def paired_power(rows, mode, baseline):
    both = [(x[mode], x[baseline]) for x in rows]
    same = [
        (a, b, u["unit"])
        for u, v in both
        for a, b in zip(u["attempts"], v["attempts"], strict=True)
        if a["qualified"] and b["qualified"]
    ]
    result = {}
    for stage in ("session", "effort", "spin", "brake"):
        subset = [(a, b, a["unit"]) for a, b in both] if stage == "session" else same
        data = {"matched": len(subset)}
        if subset:
            for metric in MEASURES:
                a, b, group = zip(
                    *[(x[stage][metric], y[stage][metric], u) for x, y, u in subset],
                    strict=True,
                )
                absolute = metric == "saturated_joint_ms"
                data[metric] = comparison(
                    a, b, group, ratio=not absolute, absolute=absolute
                )
            for k, name in enumerate(("test", "base")):
                data[name + "_axis_groups"] = np.mean(
                    [t[k][stage]["by_finger_Nm2s"] for t in subset], axis=0
                ).tolist()
        result[stage] = data
    return result


def analyze(rows, modes, score, field, desk=False):
    scores = {mode: [score(row[mode]) for row in rows] for mode in modes}
    units = [
        min(row["stock"]["units"]) if desk else row["stock"]["unit"] for row in rows
    ]
    assert len(rows) % 2 == 0
    assert np.array_equal(units[::2], units[1::2])
    sums = {}
    for m, records in scores.items():
        ok = np.array([r[field] for r in records]).reshape(-1, 2)
        summary = {
            key: sum(int(r[key]) for r in records)
            for key in records[0]
            if key != "best_prefix"
        }
        summary.update(
            n=len(records),
            both=int(ok.all(1).sum()),
            minus=int(ok[:, 0].sum()),
            plus=int(ok[:, 1].sum()),
        )
        if not desk:
            summary["best_prefix_hist"] = np.bincount(
                [r["best_prefix"] for r in records], minlength=6
            ).tolist()
            summary["mean_best_prefix"] = float(
                np.mean([r["best_prefix"] for r in records])
            )
            summary["session_mean"] = {
                k: float(np.mean([row[m]["session"][k] for row in rows]))
                for k in MEASURES
            }
            summary["failed_reasons"] = dict(
                Counter(
                    s
                    for row in rows
                    for a in row[m]["attempts"]
                    if not a["qualified"]
                    for s in {v.split("_turn")[0] for v in a["reasons"]}
                ).most_common()
            )
        else:
            summary["end_reasons"] = dict(Counter(row[m]["reason"] for row in rows))
        sums[m] = summary
    changes = {}
    for a, b in (
        [(m, "stock") for m in modes if m != "stock"]
        + [("calibrated", "direct")]
        + ([("dryfit", "calibrated")] if "dryfit" in modes else [])
    ):
        effects = {}
        for k in scores[a][0]:
            if k == "best_prefix":
                continue
            x, y = ([v[k] for v in scores[m]] for m in (a, b))
            effects[k] = comparison(x, y, units)
            if k == field:
                effects["both"] = comparison(
                    np.reshape(x, (-1, 2)).all(1),
                    np.reshape(y, (-1, 2)).all(1),
                    units[::2],
                )
                effects["won"] = int(np.count_nonzero(np.asarray(x) & ~np.asarray(y)))
                effects["lost"] = int(np.count_nonzero(np.asarray(y) & ~np.asarray(x)))
        if not desk:
            effects["power"] = paired_power(rows, a, b)
        changes[a + "_vs_" + b] = effects
    return {"counts": sums, "effects": changes}


def fixed(folder, dest):
    cases, flat, max_err = load_fixed(folder)
    assert len(cases) == 432 and len(flat) == 1656 * 3
    dest.mkdir(exist_ok=True, parents=True)
    doc = {"max_torque_error_Nm": max_err, "bootstrap_draws": BOOTS}
    ledger = []
    for (g, p, s), group in sorted(cases.items()):
        for mode, r in group.items():
            row = {
                "group": g,
                "pair": p,
                "sign": s,
                "unit": r["unit"],
                "mode": mode,
                **fixed_fields(r),
            }
            row.update({k: v for k, v in r["session"].items() if k != "by_finger_Nm2s"})
            row.update(
                {
                    k: r[k]
                    for k in (
                        "full_replay",
                        "drive_error_Nm",
                        "state_sha256",
                        "tau_sha256",
                        "trace_sha256",
                    )
                }
            )
            ledger.append(row)
    for group in ("main", "opposite", "mixed", "stress", "subset"):
        rows = [
            x
            for (g, p, _), x in sorted(cases.items())
            if (
                g == group
                or group == "main"
                and g in BASELINES
                or group == "subset"
                and g in BASELINES
                and p < 18
            )
        ]
        modes = (*MAIN, *EXTRA) if group == "subset" else MAIN
        doc[group] = analyze(rows, modes, fixed_fields, "by3")
        print(
            "fixed", group, len(rows), [doc[group]["counts"][m]["by3"] for m in modes]
        )
    save(dest / "fixed_sessions.csv", ledger)
    save(dest / "fixed_attempts.csv", flat)
    dump(dest / "fixed.json", doc)


def desk_fields(x):
    marked = x["sensor_stop"]
    accepted = x["confirmed_success"]
    assert x["success"] == (
        x["safe"] and x["transferred"] and any(a["success"] for a in x["spin"])
    )
    assert accepted == bool(
        marked and x["safe"] and x["transferred"] and x["spin"][-1]["success"]
    )
    return {
        "acquired": x["acquired"],
        "transferred": x["transferred"],
        "five": x["five"],
        "by3": x["success"],
        "declared_stop": marked,
        "confirmed": accepted,
        "unconfirmed_stop": marked and not accepted,
        "safe": x["safe"],
        "dropped": bool(x["landing"]["drops_ms"]),
        "confirmed_no_drop": accepted and not x["landing"]["drops_ms"],
    }


def desk(folder, dest):
    plan = json.loads((folder / "protocol.json").read_text())
    evidence = json.loads((folder / "replayed.json").read_text())
    checks = {k: (steps, n) for k, steps, n in evidence}
    assert len(checks) == len(evidence) == 288
    dest.mkdir(exist_ok=True, parents=True)
    cases = defaultdict(dict)
    manifest = []
    for i, c in enumerate(plan["cases"]):
        key = (c["group"], c["pair"], c["sign"])
        for m in MODES:
            name = tag(c, c["sign"], m)
            x = json.loads((folder / "trials" / (name + ".json")).read_text())
            assert (
                (x["steps"], len(x["spin"])) == checks[name]
                and x["id"] == i
                and x["case"] == c
            )
            cases[key][m] = x
            row = {
                "group": key[0],
                "pair": key[1],
                "sign": key[2],
                "mode": m,
                "right": x["units"][0],
                "left": x["units"][1],
                "mass_g": c["z"][0],
                "com_mm": c["z"][1],
                "mu": c["z"][2],
                "x_m": c["xy"][0],
                "y_m": c["xy"][1],
                "yaw_rad": c["yaw"],
                **desk_fields(x),
            }
            row.update(
                {
                    k: x[k]
                    for k in (
                        "tries",
                        "regrips",
                        "nudges",
                        "elapsed_ms",
                        "hand_Nm2s",
                        "reason",
                        "tape",
                    )
                }
            )
            row.update(
                spins=len(x["spin"]),
                drops=len(x["landing"]["drops_ms"]),
                best_prefix=max(
                    [z["valid"] for z in x["spin"] if z["prefix_safe"]] + [0]
                ),
            )
            manifest.append(row)
        assert len({x["first_image"] for x in cases[key].values()}) == 1
    assert len(cases) == 72
    doc = {"steps": sum(r[1] for r in evidence), "bootstrap_draws": BOOTS}
    for group in ("main", *BASELINES):
        rows = [x for (g, _, _), x in sorted(cases.items()) if group in ("main", g)]
        doc[group] = analyze(rows, MODES, desk_fields, "confirmed", desk=True)
        print(
            "desk",
            group,
            len(rows),
            [doc[group]["counts"][m]["confirmed"] for m in MODES],
        )
    save(dest / "desk.csv", manifest)
    dump(dest / "desk.json", doc)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=OUT)
    p.add_argument("--dest", type=Path, default=DEST)
    p.add_argument("--task", choices=("fixed", "desk", "all"), default="all")
    o = p.parse_args()
    if o.task != "desk":
        fixed(o.root / "bench", o.dest)
    if o.task != "fixed":
        desk(o.root / "desk", o.dest)
