"""Screen real recorded robot and free-load poses. Check corrective AA projection."""

import argparse
import json
from collections import Counter
from multiprocessing import get_context
from time import monotonic
import numpy as np
import mujoco as mj
import trimesh as tm
from scipy.spatial.transform import Rotation
from glove_elastic import OUT, AA
from glove_parts import fixed
from glove_fit import Screen, Surface
from glove_model import write_json
from glove_rig import gauge, SHAPES


def path_times(q, start, stop, step_deg=3.0, advance=1000):
    # Sample both the acquisition and hold, including pose extrema. This
    # is a discrete check rather than continuous swept-volume certification.
    ref = -1
    if len(q) <= stop:
        raise ValueError("Incomplete record")
    for i in range(stop + 1):
        if (
            i in (0, 450, 900, 1330, 1350, 1600, 1800, 2250, start, stop - 1, stop)
            or i - ref >= advance
            or np.max(np.abs(q[i, :22] - q[ref, :22])) >= np.deg2rad(step_deg)
        ):
            ref = i
            yield i


def trajectory(role):
    idx, shape, phase, step, delay, system = role
    p = OUT / "bench" / phase / f"{shape}_{idx}.npz"
    if system != "slide":
        p = OUT / "clamped" / "bench" / system / phase / p.name
    with np.load(p) as src:
        q = src["qpos"]
        start, stop = int(src["start"]), int(src["stop"])
    sample = list(path_times(q, start, stop, step, delay))
    from glove_fixed import Frame

    s = Screen(
        index=idx, datum=Frame(index=idx, system=system) if system != "slide" else None
    )
    props = []
    for name, v, offset, *_ in gauge(shape):
        prop = Surface(tm.convex.convex_hull(v * 1000.0 + np.asarray(offset)))
        prop.name = "gauge_" + name
        props.append(prop)
    hits = []
    for t in sample:
        T = fixed(
            q[t, 22:25] * 1000.0, Rotation.from_quat(q[t, [26, 27, 28, 25]]).as_matrix()
        )
        for prop in props:
            prop.pose(T)
        h = s.test(q[t, :22], measure=1.2, soft=True, objects=props)
        if h:
            hits.append({"t_ms": int(t), "contacts": h})
    return f"{phase}_{shape}_{idx}", dict(
        phase=phase,
        shape=shape,
        index=idx,
        samples_ms=sample,
        n=len(sample),
        collisions=hits,
        under_1p2_mm=s.minima,
    )


def guard(name):
    data = json.loads((OUT / "fit" / (name + ".json")).read_text())
    s = Screen(index=data["index"], left=data["hand"] == "left")
    d = s.datum
    samples = []
    for r in data["samples"]:
        if r["group"] != "random":
            continue
        i = len(samples)
        result = dict(id=i, free=not r["contacts"], scale=1.0)
        if r["contacts"]:
            result.update(scale=None, delta_deg=None)
            q = np.array(r["q"])
            # Only a geometric counterfactual at a proposed target. A real
            # controller must also test the path from the last safe pose.
            for factor in (0.75, 0.5, 0.25, 0.0):
                v = q.copy()
                v[AA] *= factor
                d.d.qpos[:] = v
                mj.mj_forward(d.m, d.d)
                if d.d.contact.dist.min(initial=0.0) < -0.00001:
                    continue
                if not s.test(v, soft=True):
                    result.update(
                        scale=factor, delta_deg=float(np.rad2deg(np.max(np.abs(v - q))))
                    )
                    break
        samples.append(result)
    return name, dict(
        n=len(samples),
        requested=sum(v["free"] for v in samples),
        projected=sum(v["scale"] is not None for v in samples),
        distribution=dict(Counter(str(v["scale"]) for v in samples)),
        samples=samples,
    )


def main(o):
    start = monotonic()
    if o.guard:
        fn = guard
        entries = ["bare_index", "right", "left", "all"]
        out = OUT / "fit" / "projection.json"
    else:
        fn = trajectory
        entries = [
            (k, shape, o.phase, o.step, o.advance, o.system)
            for k in o.index
            for shape in o.shape
        ]
        out = OUT / "fit" / (o.phase + "_paths.json")
        if o.system != "slide":
            out = OUT / "clamped" / "fit" / (o.system + "_" + out.name)
    summary = {}
    with get_context("spawn").Pool(o.jobs) as pool:
        for key, val in pool.imap_unordered(fn, entries):
            summary[key] = val
            print(
                key,
                val["n"],
                val["distribution"] if o.guard else len(val["collisions"]),
                round(monotonic() - start, 2),
                flush=True,
            )
    write_json(out, dict(sorted(summary.items())))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--guard", action="store_true")
    p.add_argument("--system", default="slide")
    p.add_argument("--phase", default="sensitivity")
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--index", nargs="+", default=["free", "center", "full"])
    p.add_argument("--shape", nargs="+", default=list(SHAPES))
    p.add_argument("--step", type=float, default=3.0)
    p.add_argument("--advance", type=int, default=1000)
    main(p.parse_args())
