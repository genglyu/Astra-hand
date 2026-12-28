"""Offline split audit. Does not participate in fitting or action selection."""

import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / ".cache/vision"
DESK = ROOT / "outputs/v5/desk"
REPORT = ROOT / "reports/vision"


def fingerprints(values):
    return {
        hashlib.sha256(np.asarray(x, dtype="<f4").tobytes()).hexdigest() for x in values
    }


def counts(sets):
    overlaps = {}
    for a, b in combinations(sets, 2):
        shared = sets[a] & sets[b]
        overlaps[a + "_vs_" + b] = len(shared)
        assert not shared, f"Overlapping records in {a} and {b}"
    return {"unique": {k: len(v) for k, v in sets.items()}, "intersections": overlaps}


def check():
    table = json.loads((DESK / "protocol.json").read_text())
    pairs = {}
    for c in table["cases"]:
        k = (c["group"], c["pair"])
        pair = pairs.setdefault(k, {})
        assert c["sign"] not in pair
        pair[c["sign"]] = c
    for c in pairs.values():
        a, b = c[-1], c[1]
        assert all(a[k] == b[k] for k in a if k not in ("sign", "z"))
        np.testing.assert_array_equal(np.asarray(a["z"]) * [1, -1, 1], b["z"])
    seeds = {"desk": {c[-1]["noise"] for c in pairs.values()}}
    assert len(seeds["desk"]) == len(pairs) == 320
    starts = ROOT / "models/training/desk_starts_v2.npz"
    with np.load(starts) as z:
        world = {"starts": fingerprints(z["x"][:, 1:30])}
        fixed = {tuple(x.tolist()) for x in z["z"]}
        sources = dict(zip(z["id"], z["scene"], strict=True))
    with np.load(CACHE / "wrist.npz") as z:
        scene = z["scene"]
        np.testing.assert_array_equal(scene, [sources[i] for i in z["source"]])
        fold = scene % 5
        selection = {
            "train": fold >= 2,
            "selection": fold == 1,
            "calibration": fold == 0,
        }
        groups = {k: set(scene[mask]) for k, mask in selection.items()}
        q = z["q"]
        sensor = {k: fingerprints(q[mask]) for k, mask in selection.items()}
    probes = {"desk": int(table["seed"])}
    for name in ("rgb_development", "closed", "partial", "shifted", "long_gap"):
        p = json.loads((CACHE / name / "protocol.json").read_text())
        items = p["source" if name == "partial" else "cases"]
        probes[name] = p["seed"]
        seeds[name] = {c["seeds"][0] for c in items}
        world[name] = fingerprints([c["x"][0][1:30] for c in items])
        assert len(world[name]) == len(seeds[name]) == len(items)
    assert len(set(probes.values())) == len(probes)
    ticks = (np.arange(0, 3360, 20) + 160) // 4
    streams = []
    for file in sorted((DESK / "samples").glob("*.npz")):
        with np.load(file) as z:
            streams.append(z["q"][ticks, 13:])
    sensor["desk"] = fingerprints(streams)
    assert len(streams) == len(sensor["desk"]) == 1859
    overlap = fixed & {tuple(c["z"]) for c in table["cases"]}
    assert overlap == {(14.0, -14.0, 0.70), (14.0, 14.0, 0.70)}
    report = {
        "seeds": probes,
        "development_scene_id": counts(groups),
        "scene_noise_seed": counts(seeds),
        "initial_pose_float32": counts(world),
        "angle_stream_168x9_float32": counts(sensor),
        "shared_physical_parameters_g_mm_mu": sorted(overlap),
    }
    REPORT.mkdir(exist_ok=True, parents=True)
    (REPORT / "partitions.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    check()
