"""Identify one hidden property at a time with identical shape, poses and sensor noise.

Use the older controller to excite the system. Predictions from the new
estimator cannot change motor commands or reach the scorer.
"""

import argparse
import json
import time

import mujoco as mj
import numpy as np
from hand import ROOT
from pen_balance import EXPOSURES, READS, SPAN, early
from pen_condition import begin, revise
from pen_crosscheck import Verify
from pen_judge import digest
from pen_lab import BASE, FRAC, U0, configure, grasp, plant
from pen_policy import Attempt, read_camera
from pen_protocol import checksum, dump
from pen_response import FRAMES, NAMES, SAMPLES
from pen_short import BAL, EDGE
from pen_unknown import Shift, hardware, property_target

DESCRIPTOR = ROOT / "models/pen_descriptor.npz"
OUTPUT = BASE / "assay"
FIELD = {"offset": 1, "mass": 0, "sliding": 2, "radius": 3}


def scenarios(seed, n):
    rng = np.random.default_rng(seed)
    for i in range(n):
        a = rng.uniform(-1, 1)
        offset = np.sign(a) * (7.0 + abs(a) * 8.0)
        x = grasp(rng, 1)[0]
        noise = int(rng.integers(2**31))
        for field in FIELD:
            for v in (-1, 1):
                z = [14.0, offset, 0.70, FRAC]
                if field == "mass":
                    z[0] = 14.0 + v * 3.5
                if field == "offset":
                    z[1] = 14.0 * v
                if field == "sliding":
                    z[2] = 0.70 + v * 0.17
                if field == "radius":
                    z[3] = 4 / 7
                    if v > 0:
                        z.append(54.0)
                yield i, noise, field, v, x, z


def run(rig, original, net, probe, x, z, seed, shifted, save):
    m, d = rig.m, rig.d
    case = {"group": "hardware" if shifted else "plain", "seed": seed}
    rig.shift, lag = hardware(m, original, case)
    configure(m, *z, d=d)
    mj.mj_resetData(m, d)
    d.qpos[:] = x[1:30]
    d.qvel[:] = x[30:]
    history = np.zeros((801, 29))
    history[0] = d.qpos
    issued = np.empty((400, 22))
    cmd = np.empty_like(issued)
    tick = 0

    def drive(block):
        nonlocal tick
        for u in block:
            i = tick // 2
            issued[i] = u
            cmd[i] = issued[max(0, i - lag)]
            d.ctrl[:] = cmd[i]
            for _ in range(2):
                mj.mj_step(m, d)
                tick += 1
                history[tick] = d.qpos

    drive(np.tile(U0, (SPAN // 2, 1)))
    rng = np.random.default_rng(seed)
    bias = rng.normal(0, 0.00025, 22)
    pre_q = history[READS, :22] + bias + rng.normal(0, 0.00045, (len(READS), 22))
    pre_images = np.stack([rig.render(history, max(0, t), "rgb") for t in EXPOSURES])
    pre_p = np.stack([read_camera(f) for f in pre_images])
    mem = early(probe, pre_p, pre_q)
    agent = Attempt(net, mem)
    agent.rgb_points[0] = pre_p[-1]
    agent.joint(0, pre_q[-1])
    drive(agent.step(0))
    images = [pre_images[-1]]
    js = bias + rng.normal(0, 0.00045, (len(SAMPLES), 22))
    for t in FRAMES[(FRAMES > 0) & (FRAMES < 240)]:
        assert SPAN + t + 20 <= tick
        images.append(rig.render(history, SPAN + t, "rgb"))
        agent.image(t, images[-1])
    idx = int(np.searchsorted(SAMPLES, 240))
    agent.joint(240, d.qpos[:22] + js[idx])
    drive(agent.step(240))
    assert tick == 800
    for t in FRAMES[FRAMES > 240]:
        assert SPAN + t + 20 <= tick
        images.append(rig.render(history, SPAN + t, "rgb"))
    enc = history[SPAN + SAMPLES, :22] + js
    enc[0] = pre_q[-1]
    p = np.stack([read_camera(a) for a in images])
    assert np.all(np.isfinite(history)) and not any(w.number for w in d.warning)
    assert not np.any(d.xfrc_applied) and not np.any(d.qfrc_applied)
    data = {
        "pre_p": pre_p,
        "pre_q": pre_q,
        "pixels": p,
        "encoders": enc,
        "u": issued[SPAN // 2 :],
    }
    if save:
        data.update(
            rgb=np.stack(images),
            early_rgb=pre_images,
            qpos=history,
            commands=cmd,
            start=x,
            z=z,
        )
    return data, digest(pre_images[0]), digest(cmd)


def predictions(weight, data):
    a = begin(weight, data["pre_p"], data["pre_q"])
    b = revise(weight, data["pixels"], data["encoders"], data["u"], a)
    return a, b


def summarize(rows):
    result = {}
    for group in ("nominal", "hardware"):
        v = result[group] = {}
        for field, k in FIELD.items():
            rr = [r for r in rows if r["condition"] == group and r["field"] == field]
            y = np.array([r["target"][k] for r in rr]).reshape(-1, 2)
            assert np.all(y[:, 1] > y[:, 0])
            out = v[field] = {
                "count": len(rr),
                "pairs": len(y),
                "mean_actual_delta": float((y[:, 1] - y[:, 0]).mean()),
            }
            for tag in ("pre", "first"):
                h = np.array([r[tag][k] for r in rr]).reshape(-1, 2)
                out[tag] = {
                    "ordered": int((h[:, 1] > h[:, 0]).sum()),
                    "mae": float(abs(h - y).mean()),
                    "median_delta": float(np.median(h[:, 1] - h[:, 0])),
                    "p90": float(np.percentile(abs(h - y), 90)),
                    "sign_correct": int((h * y > 0).sum())
                    if field == "offset"
                    else None,
                }
    return result


def audit(rows, record, est):
    old = dict(np.load(EDGE))
    probe = dict(np.load(BAL))
    for j, row in enumerate(rows):
        mem = early(probe, record["pre_p"][j], record["pre_q"][j])
        a = Attempt(old, mem)
        for t, p in zip(FRAMES, record["pixels"][j], strict=True):
            a.rgb_points[t] = p
        for t, e in zip(SAMPLES, record["encoders"][j], strict=True):
            a.joint(t, e)
        u = np.vstack([a.step(0), a.step(240)])
        assert np.array_equal(u, record["u"][j])
        cmd = np.vstack([np.tile(U0, (SPAN // 2, 1)), u])
        if row["condition"] == "hardware":
            cmd = np.vstack([np.tile(U0, (3, 1)), cmd[:-3]])
        assert digest(cmd) == row["command"]
        batch = {k: v[j : j + 1] for k, v in record.items()}
        for key, v in zip(("pre", "first"), predictions(est, batch), strict=True):
            np.testing.assert_allclose(row[key], v[0], rtol=1.0e-12, atol=1.0e-12)
        if j % 2:
            prev = rows[j - 1]
            assert prev["image"] == row["image"] and prev["seed"] == row["seed"]
            assert prev["field"] == row["field"] and prev["pair"] == row["pair"]
            assert np.array_equal(record["pre_q"][j, 0], record["pre_q"][j - 1, 0])
    return summarize(rows)


def bench(opt):
    OUTPUT.mkdir(exist_ok=True, parents=True)
    protocol = {
        "seed": opt.seed,
        "pairs": opt.pairs,
        "labels": NAMES,
        "hashes": {f.stem: checksum(f) for f in (EDGE, BAL, DESCRIPTOR)},
        "protocol": "Vary offset, total mass, friction or inertia separately. Identical initial RGB and joint readings within each pair. Older frozen controller. New estimator runs after all episodes and never issues commands.",
    }
    est = dict(np.load(DESCRIPTOR))
    path = OUTPUT / "result.json"
    trace = OUTPUT / "observations.npz"
    if opt.check:
        saved = json.loads(path.read_text())
        assert saved["metrics"] == audit(saved["records"], dict(np.load(trace)), est)
        print("verified", len(saved["records"]))
        return
    net, probe = (dict(np.load(f)) for f in (EDGE, BAL))
    rig = Shift(net)
    original = plant()
    tester = Verify()
    keys = ("pre_p", "pre_q", "pixels", "encoders", "u")
    rows = []
    observations = []
    start = time.monotonic()
    try:
        for group in ("nominal", "hardware"):
            for i, seed, field, v, x, z in scenarios(opt.seed, opt.pairs):
                data, img, cmd = run(
                    rig, original, net, probe, x, z, seed, group == "hardware", not i
                )
                if not i:
                    hardware(tester.m, tester.ref, {"group": group, "seed": seed})
                    tester.physics(data)
                    np.savez_compressed(OUTPUT / f"{group}_{field}_{v:+d}.npz", **data)
                rows.append(
                    {
                        "condition": group,
                        "field": field,
                        "pair": i,
                        "member": v,
                        "seed": seed,
                        "target": property_target(z).tolist(),
                        "image": img,
                        "command": cmd,
                    }
                )
                observations.append([data[k] for k in keys])
                if len(rows) % 96 == 0:
                    print(group, len(rows), round(time.monotonic() - start), flush=True)
    finally:
        rig.close()
    record = {
        k: np.stack(a)
        for k, a in zip(keys, zip(*observations, strict=True), strict=True)
    }
    # Inference is also repeated separately for each individual pen, below.
    a, b = predictions(est, record)
    for r, pr, po in zip(rows, a, b, strict=True):
        r.update(pre=pr.tolist(), first=po.tolist())
    report = audit(rows, record, est)
    np.savez_compressed(trace, **record)
    dump(
        path,
        {
            "protocol": protocol,
            "metrics": report,
            "full_physics_replays": tester.runs,
            "records": rows,
        },
    )
    print(report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--seed", type=int, default=414610)
    p.add_argument("--pairs", type=int, default=48)
    bench(p.parse_args())
