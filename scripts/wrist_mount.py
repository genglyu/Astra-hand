"""Move only the optical center in replay, then audit physical bracket clearance.

Distances are between MuJoCo collision surfaces. Only the designed joint of
the stem inside the adapter sleeve, and the module's own parts, are excluded.
"""

import argparse
import json
from contextlib import nullcontext

import mujoco as mj
import numpy as np
from catch_arm import NAME as HIGH
from magic_coin import model
from magic_model import OUT
from wrist_coin import brass, locate, phase
from wrist_peek import LOW_NAME, PHOTOS, fresh
from wrist_sensor import CAM, LOW, RIG, P, Reader

NAME = "mount_sweep"
SPACING = 5
X = tuple(range(23, 51))
TARGET = ("pinch", "palm", "palm")


def gap(m, q, *, shells=False):
    d = mj.MjData(m)
    data = {}
    stem = m.geom("rig_arm").id
    sleeve = m.geom("adapter_sleeve").id
    parent = m.body(RIG).id
    near = [
        i
        for i in range(m.ngeom)
        if m.geom_bodyid[i] != parent
        and (
            (m.geom_group[i] <= 1)
            if shells
            else (m.geom_contype[i] or m.geom_conaffinity[i])
        )
    ]
    fixed = m.body_weldid[m.geom_bodyid[near]] == m.body_weldid[parent]
    groups = {"fixed": np.array(near)[fixed], "moving": np.array(near)[~fixed]}
    stride = round(0.001 * SPACING / m.opt.timestep)
    for k in range(0, len(q), stride):
        d.qpos[:] = q[k]
        mj.mj_fwdPosition(m, d)
        for name in ("rig_arm", "rig_body", "rig_lens"):
            i = m.geom(name).id
            for tag, ids in groups.items():
                key = name + "_" + tag
                if k > 0 and tag == "fixed":
                    continue
                limit = data.get(key, {}).get("mm", 250.0) * 0.001
                lower = (
                    np.linalg.norm(d.geom_xpos[ids] - d.geom_xpos[i], axis=1)
                    - m.geom_rbound[ids]
                    - m.geom_rbound[i]
                )
                for j in ids[lower < limit]:
                    if i == stem and (j == sleeve or m.geom(j).name == "adapter_ring"):
                        continue
                    dist = mj.mj_geomDistance(m, d, i, j, limit, None)
                    if dist < limit - 1e-11:
                        limit = dist
                        data[key] = {
                            "mm": float(dist * 1e3),
                            "at_ms": round(k * m.opt.timestep * 1e3),
                            "body": m.body(m.geom_bodyid[j]).name,
                            "geom": m.geom(j).name,
                        }
    assert len(data) == 6
    if not shells:
        assert all(v["mm"] > 0 for v in data.values())
    return data


def capture(q):
    m = model(True, wrist=True, low=True)
    eye = Reader(m)
    try:
        for x in X:
            m.cam_pos[m.camera(CAM).id, 0] = x * 0.001
            yield np.stack([eye.read(v) for v in q])
    finally:
        eye.close()


def evaluate(images, origin, truth):
    obs = []
    for im in images:
        v = locate(im, origin=origin)
        obs.append(dict(v, phase=phase(v)))
    pairs = [
        fresh(images[i], images[i + 1], obs[i], obs[i + 1], target)
        for i, target in zip((0, 2, 4), TARGET, strict=True)
    ]
    return {
        "pairs": pairs,
        "phase": [e["phase"] for e in obs],
        "area_px": [e.get("pixels", 0) for e in obs],
        "center_error_mm": [
            float(np.linalg.norm(np.subtract(e["center_mm"], v)))
            if e["accepted"]
            else None
            for e, v in zip(obs, truth, strict=True)
        ],
    }


def partial(images, truth):
    out = {}
    for frac in (0.1, 0.25, 0.5, 1.0):
        tests = []
        for axis in [0, 1]:
            for sign in [-1, 1]:
                batch = images.copy()
                for im in batch:
                    v, u = np.nonzero(brass(im))
                    x = (u, v)[axis] * sign
                    hide = x <= x.min() + np.ptp(x) * frac
                    im[v[hide], u[hide]] = 0
                tests.append(evaluate(batch, LOW, truth))
        out[str(frac)] = {
            "images": sum(len(s["phase"]) for s in tests),
            "accepted": sum(y is not None for s in tests for y in s["center_error_mm"]),
            "pairs": sum(sum(s["pairs"]) for s in tests),
        }
    return out


def record(check=False, photos=False):
    target = OUT / (NAME + ".npz")
    data = {
        "origin": "simulation",
        "sample_every_ms": SPACING,
        "fixed_hand": LOW_NAME,
        "frames_ms": list(PHOTOS),
        "clearance": {},
    }
    for key in (HIGH, LOW_NAME):
        with np.load(OUT / (key + ".npz")) as source:
            q = source["qpos"]
            data["clearance"][key] = gap(model(wrist=True, low=key == LOW_NAME), q)
            if key == LOW_NAME:
                idx = np.array(PHOTOS) * round(0.001 / float(source["dt"]))
                truth = source["local_mm"][idx]
                original = np.stack([source["wrist_" + str(t)] for t in PHOTOS])
    with np.load(target) if check else nullcontext() as src:
        raw = src["rgb"] if check else np.stack(list(capture(q[idx])))
        if check and photos:
            for i, im in enumerate(capture(q[idx])):
                np.testing.assert_array_equal(im, raw[i])
        np.testing.assert_array_equal(original, raw[X.index(int(LOW[0]))])
        if not check:
            np.savez_compressed(target, rgb=raw)
        sweep = {}
        for x, im in zip(X, raw, strict=True):
            center = np.r_[x, P[1:]]
            record = evaluate(im, center, truth)
            record["stale_calibration"] = evaluate(im, LOW, truth)
            sweep[str(x)] = record
        data["sweep"] = sweep
        data["occluded"] = partial(original, truth)
        low = sweep[str(int(LOW[0]))]
        assert low["pairs"] == [True, True, True] and sweep[str(int(P[0]))][
            "pairs"
        ] == [True, False, False]
        data["all_pairs_at_mm"] = [int(k) for k, v in sweep.items() if all(v["pairs"])]
    encoded = json.dumps(data, indent=2, allow_nan=False) + "\n"
    if check:
        assert encoded == target.with_suffix(".json").read_text()
    else:
        target.with_suffix(".json").write_text(encoded)
    print({k: v for k, v in data.items() if k != "sweep"}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--photos", action="store_true")
    record(**vars(p.parse_args()))
