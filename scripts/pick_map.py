"""Independent geometric coverage audit. Excludes penetration, grasp and visibility success."""

import argparse
import json
import multiprocessing as mp
from collections import Counter
from pathlib import Path
from time import monotonic

import numpy as np
from pen_protocol import checksum, dump
from pick_check import cases
from pick_place import PRIOR, HandoverSolver
from pick_slide import extension
from pick_world import OUT, build
from table_vision import Sight


def one(rows):
    ik = HandoverSolver(build())
    results = []
    for c in rows:
        t = monotonic()
        s = Sight(0, *c["xy"], c["yaw"], (), 0.0)
        p = ik.plan(s)
        record = {
            "group": c["group"],
            "pair": c["pair"],
            "xy": c["xy"],
            "yaw": s.heading,
        }
        if p is None:
            slide = extension(ik, s)
            record.update(
                kind="unresolved" if slide is None else slide[0],
                rejected=dict(ik.rejected),
            )
        else:
            record.update(
                kind="regrip" if ik.placed else "direct",
                shape=int(p.shape.yaw),
                side=int(p.side),
                transit_ms=len(p.transit) - 1,
                align_ms=len(ik.placed.travel) - 1 if ik.placed else 0,
            )
        record["elapsed_ms"] = (monotonic() - t) * 1e3
        results.append(record)
    return results


def main(o):
    groups = {"mixed": o.count, "area": o.count, "rim": o.count // 2}
    data = cases(o.seed, groups)[::2]
    batches = [data[i : i + 10] for i in range(0, len(data), 10)]
    start = monotonic()
    output = []
    o.out.mkdir(parents=True, exist_ok=True)
    with mp.get_context("spawn").Pool(o.jobs) as pool:
        for block in pool.imap_unordered(one, batches):
            output.extend(block)
            if len(output) % 100 == 0:
                print(
                    len(output),
                    round(monotonic() - start, 1),
                    Counter(r["kind"] for r in output),
                    flush=True,
                )
    rows = sorted(output, key=lambda r: (r["group"], r["pair"]))
    (o.out / "results.jsonl").write_text(
        "".join(json.dumps(w, allow_nan=False) + "\n" for w in rows)
    )
    metrics = {"seed": o.seed, "prior": checksum(PRIOR)}
    for g in groups:
        a = [x for x in rows if x["group"] == g]
        h = [x["elapsed_ms"] for x in a]
        metrics[g] = {
            "n": len(a),
            "routes": dict(Counter(r["kind"] for r in a)),
            "ms_p50_p90_p99": np.quantile(h, [0.50, 0.90, 0.99]).tolist(),
        }
    dump(o.out / "metrics.json", metrics)
    print(metrics, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, default=720)
    p.add_argument("--seed", type=int, default=13449017)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--out", type=Path, default=OUT / "coverage")
    main(p.parse_args())
