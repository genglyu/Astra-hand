"""Blind, paired, single-episode pickup evaluation. Incomplete paths count too."""

import argparse
import functools
import hashlib
import json
import multiprocessing as mp
import operator
import time
from collections import Counter
from pathlib import Path

import numpy as np
from pen_protocol import checksum, dump
from pick_episode import WEIGHTS, Device, Solver, trial
from pick_world import OUT, ROOT


def cases(seed, groups):
    items = []
    for g, n in groups.items():
        key = int.from_bytes(hashlib.sha256(g.encode()).digest()[:4], "little")
        rng = np.random.default_rng(seed + key)
        for pair in range(n):
            far = g == "boundary"
            xy = rng.uniform([0.23, -0.51], [0.745, 0.51])
            if far:
                xy = rng.uniform([0.665, 0.37], [0.744, 0.508])
                xy[1] *= rng.choice([-1, 1])
            a = float(rng.uniform(-np.pi, np.pi))
            if g in ("rim", "area"):
                # Extend to the outline of the desk with the entire shaft
                # supported. Reserve 1.5 mm even at near-tangent orientations.
                extent = 0.065 * np.abs([np.cos(a), np.sin(a)]) + 0.0075
                lo = np.array([0.157, -0.585]) + extent
                hi = np.array([0.817, 0.585]) - extent
                xy = rng.uniform(lo, hi)
                if g == "rim":
                    k = int(rng.integers(2))
                    pad = float(rng.uniform(0.0, 0.017))
                    xy[k] = (lo[k] + pad) if rng.random() < 0.5 else (hi[k] - pad)
            hardware = g in ("hardware", "oblique", "recovery")
            noise = rng.uniform(-0.82, 0.82, 2) if hardware else np.zeros(2)
            cfg = {
                "xy": xy.tolist(),
                "yaw": a,
                "roll": float(rng.uniform(-np.pi, np.pi)),
                "height": float(rng.uniform(0.0062, 0.0125)),
                "noise": int(rng.integers(1, 2**31)),
                "perturb": "hardware"
                if hardware
                else ("miscalibration" if g == "shifted" else ""),
                "rgb_error": noise.tolist(),
                "drop": g in ("drop", "recovery"),
                "pair": pair,
                "group": g,
            }
            if g in ("roll", "jolt"):
                # Both the time and the motion are hidden. Drive along a random
                # direction near the transverse axis, after S1 has taken over.
                cfg["xy"] = rng.uniform([0.285, -0.39], [0.605, 0.39]).tolist()
                phase = float(a + np.pi / 2 + rng.uniform(-0.28, 0.28))
                size = float(rng.uniform(16.0, 57.0) * rng.choice([-1, 1]))
                onset = int(
                    rng.integers(470, 1340) if g == "roll" else rng.integers(1050, 1590)
                )
                cfg["disturbance"] = [
                    [
                        onset,
                        int(rng.integers(175, 346)),
                        float(size * np.cos(phase)),
                        float(size * np.sin(phase)),
                    ]
                ]
            if g in (
                "mixed",
                "hardware",
                "recovery",
                "oblique",
                "roll",
                "jolt",
                "area",
                "rim",
            ):
                m = float(rng.uniform(10.5, 17.5))
                c = float(rng.uniform(1.5, 15.5))
                f = float(rng.uniform(0.52, 0.88))
            else:
                m, c, f = 14.0, 14.0, 0.7
            for sign in [-1, 1]:
                items.append(dict(cfg, sign=sign, z=[m, sign * c, f]))
    return items


def chunk(args):
    opts, cases, start, jobs = args
    part_index = getattr(opts, "part_index", start)
    io = Device(moving=opts.moving)
    if opts.for_transfer:
        from pick_place import HandoverSolver

        ik = HandoverSolver(io.model)
    else:
        ik = Solver(io.model)
    net = dict(np.load(opts.weights))
    if opts.observer:
        observer = dict(np.load(opts.observer))
    else:
        observer = None
    nudge = None
    if opts.slide:
        from pick_slide import slide

        nudge = functools.partial(slide, edge_guard=opts.edge_guard)
    try:
        tic = time.monotonic()
        results = []
        for i, case in enumerate(cases):
            target = None
            if case["pair"] < opts.record or i * jobs + start < opts.record_rows:
                target = opts.out / (
                    case["group"] + f"_{case['pair']}_{case['sign']:+d}.npz"
                )
            row = trial(
                io,
                ik,
                net,
                case,
                save=target,
                binary=opts.binary,
                adapt=not opts.fixed,
                observer=observer,
                offset=opts.offset,
                nudge=nudge,
                guidance=opts.guidance,
                timing={"period": opts.period, "delay": opts.delay},
            )
            row["id"] = i * jobs + start
            results.append(row)
            if i % 8 == 7 or i + 1 == len(cases):
                print(
                    start,
                    len(results),
                    sum(r["success"] for r in results),
                    round(time.monotonic() - tic, 1),
                    flush=True,
                )
            with (opts.out / f"part{part_index}.jsonl").open("a") as f:
                f.write(json.dumps(row, allow_nan=False) + "\n")
        return results
    finally:
        io.close()


def stats(rows):
    summary = {}
    for key in ["all", *dict.fromkeys(r["case"]["group"] for r in rows)]:
        sub = [r for r in rows if key == "all" or r["case"]["group"] == key]
        both = {}
        for r in sub:
            c = r["case"]
            token = c["group"], c["pair"]
            both[token] = both.get(token, 0) + int(r["success"])
        each = Counter(r["tries"] for r in sub if r["success"])
        errors = Counter(
            r["reason"] or ("invalid" if not r["safe"] else "not_held")
            for r in sub
            if not r["success"]
        )
        summary[key] = {
            "n": len(sub),
            "success": sum(r["success"] for r in sub),
            "both": sum(v == 2 for v in both.values()),
            "within": [sum(each[j] for j in range(1, i + 1)) for i in (1, 2, 3)],
            "sign": [
                sum(r["success"] and r["case"]["sign"] == k for r in sub)
                for k in [-1, 1]
            ],
            "false_accept": sum(r["declared"] and not r["held"] for r in sub),
            "declared": sum(r["declared"] for r in sub),
            "safe": sum(r["safe"] for r in sub),
            "max_speed": max(r["speed"] for r in sub),
            "max_depth_mm": max(max(r["depth_mm"]) for r in sub),
            "median_ms": float(np.median([r["elapsed_ms"] for r in sub])),
            "hands": dict(Counter(r.get("hand", "none") for r in sub)),
            "injected_drops": sum(r["drop_ms"] is not None for r in sub),
            "corrections": sum(r["limited"] for r in sub),
            "errors": dict(errors),
        }
    return summary


def main(o):
    groups = {k: int(n) for k, n in (p.split("=") for p in o.groups.split(","))}
    samples = json.loads(o.cases.read_text()) if o.cases else cases(o.seed, groups)
    if o.for_transfer:
        from pass_path import OFFSET

        o.offset = OFFSET
    if o.cases:
        groups = dict(Counter(c["group"] for c in samples))
    o.moving = any(k in groups for k in ("roll", "jolt"))
    o.out.mkdir(parents=True, exist_ok=True)
    if list(o.out.glob("part*.jsonl")):
        raise FileExistsError("Select a clean --out folder")
    jobs = o.jobs
    dump(
        o.out / "protocol.json",
        {
            "groups": groups,
            "for_transfer": o.for_transfer,
            "case_file": checksum(o.cases) if o.cases else None,
            "seed": o.seed,
            "weights": checksum(o.weights),
            "binary": o.binary,
            "observer": checksum(o.observer) if o.observer else None,
            "fixed": o.fixed,
            "offset": o.offset,
            "slide": o.slide,
            **({"edge_guard": True} if o.edge_guard else {}),
            "shapes": checksum(ROOT / "models/table_grips.npz"),
            "cases": samples,
            "guidance": o.guidance,
            "period": o.period,
            "delay": o.delay,
        },
    )
    parts = [(o, samples[i::jobs], i, jobs) for i in range(jobs)]
    if jobs == 1:
        all_rows = [chunk(parts[0])]
    else:
        with mp.get_context("spawn").Pool(jobs) as pool:
            all_rows = pool.map(chunk, parts)
    rows = sorted(functools.reduce(operator.iadd, all_rows, []), key=lambda d: d["id"])
    assert [r["case"] for r in rows] == samples
    metrics = stats(rows)
    dump(o.out / "metrics.json", metrics)
    (o.out / "results.jsonl").write_text(
        "".join(json.dumps(r, allow_nan=False) + "\n" for r in rows)
    )
    for i in range(jobs):
        (o.out / f"part{i}.jsonl").unlink(missing_ok=True)
    print(metrics, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT / "pickup")
    ap.add_argument("--weights", type=Path, default=WEIGHTS)
    ap.add_argument("--observer", type=Path)
    ap.add_argument("--binary", action="store_true")
    ap.add_argument(
        "--guidance",
        choices=["fixed", "last", "predict", "long", "loose"],
        default="predict",
    )
    ap.add_argument("--delay", type=int, default=24)
    ap.add_argument("--period", type=int, default=32)
    ap.add_argument("--fixed", action="store_true")
    ap.add_argument("--slide", action="store_true")
    ap.add_argument(
        "--edge-guard",
        action="store_true",
        help="Try an axial end grip before a risky lateral roll",
    )
    ap.add_argument("--cases", type=Path)
    ap.add_argument(
        "--for-transfer",
        action="store_true",
        help="Require an available reorientation or handover route before picking",
    )
    ap.add_argument("--offset", type=float)
    ap.add_argument("--record", type=int, default=0)
    ap.add_argument("--record-rows", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument(
        "--groups",
        default="opposite=64,mixed=48,hardware=48,drop=32,recovery=24,boundary=16,shifted=8",
    )
    ap.add_argument("--seed", type=int, default=6113871)
    opt = ap.parse_args()
    if opt.edge_guard and not opt.slide:
        ap.error("--edge-guard requires --slide")
    main(opt)
