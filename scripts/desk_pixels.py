"""Re-render archived states with opposite hidden ballast, offline only.

A physics trajectory should diverge under different ballast. This test instead
holds the entire generalized pose and calibration fixed for a single exposure,
to check for an optical cue. The re-rendered frames never enter a controller.
"""

import argparse
import hashlib
from pathlib import Path

import mujoco as mj
import numpy as np
from hand_audit import initialize
from hand_stats import MODES, read
from OpenGL import GL
from pen_protocol import checksum, dump
from pick_eye import Station
from pick_world import OUT, Camera, build

RUNS = ("desk", "pickup", "extensions", *("guidance/" + m for m in MODES), "stop")


def opposite(c):
    m, offset, mu = c["z"]
    return c | {"sign": -c["sign"], "z": [m, -offset, mu]}


def diff(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype == np.uint8
    d = np.abs(np.subtract(a, b, dtype=np.int16))
    return {
        "changed_pixels": int(np.any(d > 0, axis=-1).sum()),
        "max": int(d.max()),
        "mean_abs": float(d.mean()),
    }


def frames(path):
    with np.load(path, allow_pickle=False) as z:
        q = z["q"]
        t = int(z["camera_t"][0])
        result = {"table": (q[t], t, z["rgb"][0], None)}
        if z["close_t"].size:
            t = int(z["close_t"][0])
            base = z["handoffs"][0]
            assert base[0] <= t
            result["near"] = (q[t], t, z["close_rgb"][0], base)
    return result


def run(camera, fixture, base, c, source):
    initialize(camera.m, fixture, c, base)
    assert camera.m.geom("insert").rgba[-1] == 0
    assert camera.opt.geomgroup[camera.m.geom("insert").group.item()] == 0
    images = {}
    for key, (q, _, _, extrinsic) in source.items():
        if key == "table":
            frame = camera.read(q)
            if c.get("perturb") == "miscalibration":
                frame = np.roll(frame, (17, 17), axis=(0, 1))
        else:
            station = Station(camera, extrinsic[3:], int(extrinsic[1]))
            frame = station.image(q)
        images[key] = frame.copy()
    return images


def audit(root, runs, out):
    if not __debug__:
        raise RuntimeError("Pixel tests require active assertions")
    work = {False: [], True: []}
    for name in runs:
        folder = root / name
        doc = read(folder / "audit.json")
        cfg = read(folder / "protocol.json")
        assert doc["protocol_sha256"] == checksum(folder / "protocol.json")
        moving = any("disturbance" in c for c in cfg["cases"])
        for entry in doc["cases"]:
            c = cfg["cases"][entry["id"]]
            assert opposite(c) == cfg["cases"][entry["id"] ^ 1]
            work[moving].append((name, entry, c))
    result = {"cases": {}}
    for moving, jobs in work.items():
        if not jobs:
            continue
        camera = Camera(build(visual=True, moving=moving))
        m = camera.m
        d = mj.MjData(m)
        base = (m.actuator_gainprm.copy(), m.actuator_biasprm.copy())
        try:
            for name, entry, c in jobs:
                path = root / name / entry["archive"]
                assert entry["sha256"] == checksum(path)
                source = frames(path)
                regular = run(camera, d, base, c, source)
                other = run(camera, d, base, opposite(c), source)
                renderer = [
                    GL.glGetString(k).decode()
                    for k in (GL.GL_VENDOR, GL.GL_RENDERER, GL.GL_VERSION)
                ]
                assert result.setdefault("opengl", renderer) == renderer
                checked = {"archive_sha256": entry["sha256"]}
                for key, (_, t, expected, _) in source.items():
                    checked[key] = {
                        "exposure_ms": t,
                        "rgb_sha256": hashlib.sha256(expected.tobytes()).hexdigest(),
                        "archive": diff(expected, regular[key]),
                        "ballast_only": diff(regular[key], other[key]),
                    }
                result["cases"].setdefault(name, {})[entry["archive"]] = checked
                print(
                    name,
                    path.name,
                    [
                        (
                            k,
                            checked[k]["archive"]["changed_pixels"],
                            checked[k]["ballast_only"]["changed_pixels"],
                        )
                        for k in source
                    ],
                    flush=True,
                )
        finally:
            camera.close()
    out.parent.mkdir(parents=True, exist_ok=True)
    dump(out, result)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=OUT)
    ap.add_argument("--runs", nargs="+", default=RUNS)
    ap.add_argument("--out", required=True, type=Path)
    o = ap.parse_args()
    audit(o.root, o.runs, o.out)
