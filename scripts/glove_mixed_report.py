"""Recompute per-axis selections and unit-level comparisons without the simulator."""

from collections import Counter

import numpy as np
from glove_results import compare, describe, load, save, summarize

AXES = (0, 1, 2, 4, 9, 10, 11, 12, 13, 14, 15, 16, 18, 19, 20, 21)
KINDS = ("linear", "curve", "memory")
METHODS = ("nominal", *KINDS, "chosen")
SEED = 75271030
LABELS = ("straight", "curved", "weak", "rated", "strong", "friction")


def select(rows):
    independent = {}
    for v in rows:
        arm = independent.setdefault((v["unit"], v["axis"]), {})
        if v["model"] in arm:
            raise ValueError("Repeated calibration")
        arm[v["model"]] = v
    picked = []
    for i in range(18):
        for j in AXES:
            opts = independent[i, j]
            best = min(x["select_rms_mNm"] for x in opts.values())
            name = next(k for k in KINDS if opts[k]["select_rms_mNm"] <= best + 0.10)
            if [v["model"] for v in opts.values() if v["chosen"]] != [name]:
                raise ValueError("Incorrect joint selection")
            picked.append(opts[name])
    groups = {}
    for category in LABELS:
        tmp = [v for v in picked if v["plant"] == category]
        if Counter(v["axis"] for v in tmp) != Counter({j: 3 for j in AXES}):
            raise ValueError("Incomplete assignment")
        groups[category] = {
            "n": len(tmp),
            "counts": {kind: sum(v["model"] == kind for v in tmp) for kind in KINDS},
            "error_mNm": {
                k: describe(
                    [
                        v["rms_mNm"]
                        for v in rows
                        if v["plant"] == category
                        and (v["chosen"] if k == "chosen" else v["model"] == k)
                    ]
                )
                for k in (*KINDS, "chosen")
            },
        }
    return {
        "types": groups,
        "selected": summarize(picked, ("rms_mNm", "half_band_mNm", "truth_half_mNm")),
        "outside_range": sum(v["outside_range"] for v in picked),
        "n_test": sum(v["test_samples"] for v in picked),
    }


def mixed(src, dst, fields, flags):
    raw = src / "mixed"
    scans = load(raw / "measurements.json", 864)
    results = load(raw / "metrics.json", 1080)
    tests = select(scans)
    save(dst, "selection", scans)
    save(dst, "selected_control", results)
    arms = {}
    unit_data = []
    central = {}
    for k in METHODS:
        rows = [v for v in results if v["method"] == k]
        arms[k] = {
            **summarize(rows, fields),
            **{f: sum(v[f] for v in rows) for f in flags},
            "failures": [v["index"] for v in rows if not v["pass"]],
        }
        central[k] = {}
        for unit in range(18):
            group = [v for v in rows if v["unit"] == unit]
            if {v["index"] for v in group} != set(range(unit, 216, 18)):
                raise ValueError("Wrong repeated actions")
            medians = {col: float(np.median([v[col] for v in group])) for col in fields}
            unit_data.append(
                {
                    "unit": unit,
                    "method": k,
                    "n": len(group),
                    "passed": sum(v["pass"] for v in group),
                    **medians,
                }
            )
            central[k][unit] = medians
    save(dst, "selected_units", unit_data)
    effects = {
        k: compare(central[k], central["chosen"], "movement_rms_deg", reduction=True)
        for k in METHODS[:-1]
    }
    return {"calibration": tests, "arms": arms, "effects": effects}
