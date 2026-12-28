"""Sweep the actual Wave meshes against each added part in the glove.

Geometric screening only. A collision-free sweep is not a certification.
"""

import argparse
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path
from time import monotonic

import fcl
import mujoco as mj
import numpy as np
import trimesh as tm
from glove_elastic import OUT
from glove_parts import RUBBER, SOFT, Datum, flexion


class Surface:
    def __init__(self, m, mirror=False):
        self.half = (
            m.bounds.ptp(axis=0) / 2
            if hasattr(m.bounds, "ptp")
            else np.ptp(m.bounds, axis=0) * 0.5
        )
        self.center = m.bounds.mean(0)
        self.mirror = mirror
        if mirror:
            m = m.copy()
            m.apply_transform(np.diag([1.0, -1.0, 1.0, 1.0]))
        self.obj = fcl.CollisionObject(tm.collision.mesh_to_BVH(m))
        self.name = ""

    def pose(self, H):
        u = H[:3, :3]
        c = u @ self.center + H[:3, 3]
        a = abs(u) @ self.half
        v = u @ np.diag([1.0, -1.0, 1.0]) if self.mirror else u
        t = fcl.Transform(v.copy(), H[:3, 3].copy())
        self.obj.setTransform(t)
        self.bounds = np.r_[c - a, c + a]


@lru_cache(maxsize=256)
def solid(i, piece, left):
    return Surface(piece.mesh(), left)


def close(a, b, margin):
    if not b:
        return []
    p = np.array([x.bounds for x in a])
    q = np.array([x.bounds for x in b])
    lo = np.maximum(p[:, None, :3], q[None, :, :3])
    hi = np.minimum(p[:, None, 3:], q[None, :, 3:])
    return zip(*np.where(np.all(lo <= hi + margin, axis=2)))


def intersects(a, b):
    return bool(
        fcl.collide(a.obj, b.obj, fcl.CollisionRequest(1, False), fcl.CollisionResult())
    )


def clearance(a, b):
    return fcl.distance(a.obj, b.obj, fcl.DistanceRequest(), fcl.DistanceResult())


class Screen:
    def __init__(self, left=False, vis=True, flex=True, index="center", datum=None):
        self.datum = d = datum or Datum(left, vis=vis, index=index)
        self.flex = flex
        self.arm = []
        self.minima = {}
        for b, m in d.meshes.values():
            s = Surface(m)
            s.body = b
            s.name = d.groups[b]
            self.arm.append(s)

    def test(self, q, measure=0.0, soft=False, objects=()):
        d = self.datum
        d.pose(q)
        for x in self.arm:
            x.pose(d.move[x.body])
        parts = []
        for i in getattr(d, "digits", range(4)):
            frames = d.frames(i)
            for piece in d.module(i, flex=self.flex, soft=soft, rotor=False):
                if piece.kind in SOFT and not soft:
                    continue
                if piece.kind == "rotor":
                    continue
                s = (
                    solid(i, piece, d.left)
                    if piece.kind not in RUBBER
                    else Surface(piece.mesh(), d.left)
                )
                s.pose(frames[piece.holder])
                s.name = str(i) + "_" + piece.name
                s.digit = i
                s.part = piece
                parts.append(s)
        hits = set()

        def compare(a, b, name):
            key = a.name + "/" + b.name
            if intersects(a, b):
                hits.add(key)
            elif measure > 0:
                gap = clearance(a, b)
                if gap >= 0.0 and gap < min(
                    measure, self.minima.get(name, (measure,))[0]
                ):
                    self.minima[name] = (gap, key, q.tolist())

        for i, j in close(parts, objects, measure):
            compare(parts[i], objects[j], "object")
        for i, j in close(parts, self.arm, measure):
            a, b = parts[i], self.arm[j]
            if a.part.kind in SOFT and b.body == d.parents[a.digit][a.part.holder]:
                continue
            compare(a, b, "shell" if a.part.kind not in RUBBER else "leaves_to_shell")
        for i, j in close(parts, parts, measure):
            if i >= j:
                continue
            a, b = parts[i], parts[j]
            if a.digit == b.digit:
                if (
                    a.part.kind in RUBBER
                    and b.part.kind in RUBBER
                    and a.part.name[:3] == b.part.name[:3]
                    and hasattr(d, "system")
                ):
                    continue  # separate layer distance and continuity checks in glove_bow
                if (
                    a.part.holder == b.part.holder
                    or {a.part.holder, b.part.holder} == {"ta", "tr"}
                ) and not {a.part.kind, b.part.kind} & RUBBER:
                    continue
                # The spindle is a deliberate coaxial fit. The strip is
                # geometrically guided in matching channels and end clamps.
                guide = any(
                    c.part.kind in RUBBER
                    and e.part.name[:3] == c.part.name[:3]
                    and e.part.name[3:] in ("pocket", "capture")
                    for c, e in ((a, b), (b, a))
                )
                if guide:
                    if intersects(a, b):
                        hits.add(a.name + "/" + b.name)
                    continue
                name = "mechanism"
            else:
                name = "neighbor"
            compare(a, b, name)
        return sorted(hits)


def controlled():
    for q in (-10.0, 0.0, 5.0, 25.0, 45.0, 70.0, 90.0):
        for p in (0.0, 65.0, 100.0):
            for s in (-20.0, 0.0, 20.0):
                yield flexion(q, s, p, p * 0.54, palm=0.0)
    for s in [-20.0, 0.0, 20.0]:
        for f in [0.0, 55.0, 90.0]:
            yield flexion(f, s, 80.0, 55.0, palm=15.0)
    for p in [0.0, 55.0, 100.0]:
        for i in range(4):
            v = np.zeros(4)
            v[i] = 1.0
            yield flexion(v * 90.0, 0.0, v * p, v * p * 0.65, palm=15.0)


def free(d, n, seed=214622):
    from pick_device import firmware, limits

    rng = np.random.default_rng(seed)
    m = d.m
    count = total = 0
    while count < n and total < max(3000, 100 * n):
        total += 1
        q = flexion(
            rng.uniform(-9.0, 88.0, 4),
            rng.uniform(-20.0, 20.0, 4),
            rng.uniform(0.0, 94.0, 4),
            rng.uniform(0.0, 73.0, 4),
            palm=rng.uniform(0, 13),
        )
        q = firmware(np.tile(q, 2), np.tile(q, 2), limits())[:22]
        d.d.qpos[:] = q
        mj.mj_forward(m, d.d)
        if d.d.contact.dist.min(initial=0.0) < -0.00001:
            continue
        count += 1
        yield q
    if count < n:
        raise RuntimeError(f"Only {count} valid native postures")


def main(o):
    a = Screen(left=o.left, vis=not o.convex, flex=not o.rigid, index=o.index)
    start = monotonic()
    poses = list(controlled())
    rng = list(free(a.datum, o.random, seed=o.seed)) if o.random else []
    if o.sample:
        poses = poses[:: o.sample]
    freq = Counter()
    rows = []
    for i, q in enumerate(poses + rng):
        mj.mj_resetData(a.datum.m, a.datum.d)
        a.datum.d.qpos[:] = q
        mj.mj_forward(a.datum.m, a.datum.d)
        depth = 1000.0 * max(0.0, -a.datum.d.contact.dist.min(initial=0.0))
        hits = a.test(q, measure=o.distance if i < o.measured else 0.0, soft=o.soft)
        rows.append(
            {
                "q": q.tolist(),
                "contacts": hits,
                "native_mm": float(depth),
                "group": "test" if i < len(poses) else "random",
            }
        )
        freq.update(hits)
        if i % 10 == 0 or i + 1 == len(poses) + len(rng):
            print(
                i + 1,
                round(monotonic() - start, 1),
                sum(bool(x["contacts"]) for x in rows),
                freq.most_common(5),
                flush=True,
            )
    result = {
        "hand": a.datum.side,
        "seed": o.seed,
        "index": o.index,
        "visual": not o.convex,
        "flex": not o.rigid,
        "measured": min(o.measured, len(rows)),
        "soft": o.soft,
        "minimum": a.minima,
        "summary": freq,
        "samples": rows,
    }
    o.out.parent.mkdir(parents=True, exist_ok=True)
    o.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("min", {k: v[:2] for k, v in a.minima.items()}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--index", choices=["free", "center", "full"], default="center")
    p.add_argument("--left", action="store_true")
    p.add_argument("--rigid", action="store_true")
    p.add_argument("--convex", action="store_true")
    p.add_argument("--soft", action="store_true")
    p.add_argument("--seed", type=int, default=214622)
    p.add_argument("--random", type=int, default=0)
    p.add_argument("--distance", type=float, default=1.0)
    p.add_argument("--measured", type=int, default=0)
    p.add_argument("--sample", type=int, default=0)
    p.add_argument("--out", type=Path, default=OUT / "fit/right.json")
    main(p.parse_args())
