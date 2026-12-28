"""Independent FCL audit of fixed-end hardware along archived hand cycles."""

import argparse
import json
from collections import Counter
from multiprocessing import get_context
from time import monotonic

import numpy as np
import trimesh as tm
from glove_bow import BASE
from glove_clear import path_times
from glove_fit import Screen, Surface
from glove_fixed import Frame
from glove_model import write_json
from glove_parts import fixed
from glove_rig import gauge
from glove_sample import wrist
from scipy.spatial.transform import Rotation

ROOT = BASE / "preload" / "cycles"


def samples(q, cut, b, step):
    t = set(path_times(q, cut, len(q) - 1, step_deg=step, advance=120))
    t.update([b - 1, b, b + 320, b + 400])
    t.update(range(cut, min(b, cut + 500), 5))
    for v in (np.diff(q[:, :22], axis=0), q[:, :22]):
        t.update(map(int, v.argmax(0)))
        t.update(map(int, v.argmin(0)))
    return sorted(t)


def check(args):
    name, step = args
    path = ROOT / name
    case = json.loads(path.with_suffix(".json").read_text())["test"]
    cut = case["interruption"]
    with np.load(path.with_suffix(".npz")) as src:
        q = src["q"]
        b = int(src["stop"])
    test = samples(q, cut, b, step)
    s = Screen(datum=Frame())
    obs = wrist()
    tools = []
    if case["shape"] != "empty":
        for key, v, offset, *_ in gauge(case["shape"], case["radius"]):
            obj = Surface(tm.convex.convex_hull(v * 1000.0 + np.asarray(offset)))
            obj.name = "gauge_" + key
            tools.append(obj)
    records = []
    count = Counter()
    t0 = monotonic()
    for i in test:
        if tools:
            tx = fixed(
                q[i, 22:25] * 1000.0,
                Rotation.from_quat(q[i, [26, 27, 28, 25]]).as_matrix(),
            )
            for item in tools:
                item.pose(tx)
        h = s.test(q[i, :22], soft=True, objects=obs + tools)
        if h:
            phase = (
                "close"
                if i < cut
                else "cut"
                if i < b
                else "restore"
                if i < b + 400
                else "open"
            )
            records.append({"ms": int(i), "phase": phase, "hits": h})
            count.update(h)
    row = {
        "cycle": name,
        "test": case,
        "sample_ms": test,
        "checked": len(test),
        "step_degrees": step,
        "hit_frames": len(records),
        "phases": dict(Counter(x["phase"] for x in records)),
        "by_pair": dict(count),
        "frames": records,
    }
    write_json(path.with_suffix(".mesh.json"), row)
    print(
        name,
        len(test),
        len(records),
        count.most_common(2),
        round(monotonic() - t0, 1),
        flush=True,
    )
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cases", nargs="+")
    p.add_argument("--step", type=float, default=2.0)
    p.add_argument("--jobs", type=int, default=3)
    o = p.parse_args()
    with get_context("spawn").Pool(o.jobs) as pool:
        pool.map(check, [(k, o.step) for k in o.cases], chunksize=1)
