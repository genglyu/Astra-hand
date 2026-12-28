"""Surface-to-primitive checks for wrist hardware. Run with python-fcl.

Input meshes and wrist transforms are temporary local derivatives of the
two vendor models. Only scalar results are included in experiment archives.
FCL returns a sentinel when primitives intersect. We always confirm this
with collision queries and never report that sentinel as penetration depth.
"""

import json
import sys
from pathlib import Path

import fcl
import numpy as np


def shell(vertices, triangles):
    model = fcl.BVHModel()
    model.beginModel(len(triangles), len(vertices))
    model.addSubModel(vertices.astype(np.float64), triangles.astype(np.int32))
    model.endModel()
    return fcl.CollisionObject(model)


def primitive(kind, size):
    a, b, c = size
    if kind == "box":
        return fcl.Box(2 * a, 2 * b, 2 * c)
    if kind == "cylinder":
        return fcl.Cylinder(a, 2 * b)
    if kind == "capsule":
        return fcl.Capsule(a, 2 * b)
    raise ValueError(kind)


def measure(moving, target, rotations, positions):
    request = fcl.DistanceRequest()
    contact = fcl.CollisionRequest(num_max_contacts=64, enable_contact=True)
    at = -1
    best = 1.0e6
    hits = 0
    deepest = 0.0
    last = -1
    first = -1
    for i, (A, p) in enumerate(zip(rotations, positions, strict=True)):
        moving.setTransform(fcl.Transform(A, p))
        gap = fcl.distance(moving, target, request, fcl.DistanceResult())
        if gap <= 0:
            response = fcl.CollisionResult()
            if fcl.collide(moving, target, contact, response):
                hits += 1
                if first == -1:
                    first = i
                last = i
                dep = max(abs(float(c.penetration_depth)) for c in response.contacts)
                if dep > deepest:
                    at = i
                    deepest = dep
            gap = 0.0
        if gap < best:
            best = gap
            if not hits:
                at = i
    return {
        "min_surface_gap_mm": float(best),
        "intersecting_samples": hits,
        "at_ms": at,
        "first_ms": first if hits else None,
        "last_ms": last if hits else None,
        "max_triangle_depth_estimate_mm": deepest if hits else None,
    }


def run(file):
    with np.load(file) as src:
        tags = src["parts"].tolist()
        kinds = src["kinds"].tolist()
        result = {}
        for key in ("palm", "pitch", "forearm"):
            target = shell(src[key + "_v"], src[key + "_f"])
            angles = src[key + "_R"]
            offsets = src[key + "_p"]
            out = {}
            for i, (name, kind) in enumerate(zip(tags, kinds, strict=True)):
                if key == "palm" and name in (
                    "sleeve",
                    "flange",
                    "ring",
                    "narrow",
                    "offset",
                    "plate",
                ):
                    continue
                piece = fcl.CollisionObject(primitive(kind, src["sizes"][i]))
                out[name] = measure(
                    piece, target, angles @ src["R"][i], offsets + angles @ src["p"][i]
                )
            result[key] = out
        result["fcl"] = fcl.__version__
    Path(file).with_suffix(".json").write_text(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    run(sys.argv[1])
