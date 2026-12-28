"""Matched catches with and without post-impact visual and joint feedback."""

import argparse
import json
import time
from pathlib import Path

import mujoco as mj
import numpy as np
from demo import check_commands
from hand import ROOT
from pen_judge import digest, joints
from pen_lab import BASE, configure, plant
from pen_protocol import checksum, dump
from spin import SPEED
from toss_eval import Palm, scenarios
from toss_hold import FRAMES, LAND_GATES, TOUCH, Landing, replay
from toss_lab import SHIFT, SIDE, return_errors, score
from toss_policy import LEN, PRE, READY, from_image
from toss_series import NUMBER, aggregate
from toss_shift import WithMount, fault

DST = BASE / "landing"
LAND = ROOT / "models/pen_toss_land.npz"
TESTS = (
    "nominal_base",
    "nominal_feedback",
    "tilt_base",
    "tilt_feedback",
    "combined_base",
    "combined_feedback",
    "combined_joints",
    "combined_mask",
)


def run_trial(lab, original, net, z, x, seed, test, save, *, cycles=NUMBER):
    condition, mode = test.split("_")
    m, d = lab.m, lab.d
    rig = lab.rig
    slow = fault(m, original, rig, seed + 75, condition) == "delay6"
    configure(m, *z, d=d)
    mj.mj_resetData(m, d)
    d.qpos[:] = x[1:30]
    controller = Landing(net, mode)
    n = PRE + cycles * LEN
    st = np.empty((n, 58))
    q = np.empty((n + 1, 29))
    q[0] = d.qpos
    r = np.empty((n, 26))
    free = np.empty(n, bool)
    issued = np.empty((n // 2, 22))
    cmd = np.empty_like(issued)
    rng = np.random.default_rng(seed)
    bias = rng.normal(0.0, 0.00025, 22)
    more = np.random.default_rng(seed + 9544)
    frames = []
    points = []
    enc = []
    tick = 0

    def drive(block):
        nonlocal tick
        for u in block:
            j = tick // 2
            issued[j] = u
            cmd[j] = issued[max(0, j - 3) if slow else j]
            d.ctrl[:] = cmd[j]
            for _ in range(2):
                mj.mj_step(m, d)
                st[tick, 0] = d.time
                st[tick, 1:30] = d.qpos
                st[tick, 30:] = d.qvel
                r[tick] = d.sensordata
                free[tick] = not np.any(d.contact.geom == lab.obj)
                tick += 1
                q[tick] = d.qpos

    drive(np.tile(READY, (PRE // 2, 1)))
    for i in range(cycles):
        base = PRE + i * LEN
        for gate, times in zip(LAND_GATES, FRAMES, strict=True):
            assert base + gate == tick
            local = []
            for t in times:
                assert t + 20 <= gate
                frame = rig.image(q[base + t], SIDE, shift=SHIFT, dense=True)[0]
                px = from_image(frame)
                if save:
                    frames.append(frame.copy())
                local.append(px)
                points.append(px)
            noise = more if gate >= TOUCH else rng
            angles = d.qpos[:22] + bias + noise.normal(0.0, 0.00045, 22)
            enc.append(angles)
            drive(controller.target(gate, local, angles, extracted=True))
    assert tick == n and np.isfinite(q).all() and abs(d.time - 0.001 * n) < 1.0e-8
    assert not (
        np.any(d.xfrc_applied)
        or np.any(d.qfrc_applied)
        or any(w.number for w in d.warning)
    )
    valid = (
        check_commands(joints(), cmd[: PRE // 2].repeat(2, axis=0), q[: PRE + 1]) == 0
    )
    ready = bool(
        valid
        and (r[PRE - 60 : PRE, 1] > 0.005).mean() > 0.8
        and r[0, 0] >= -1.0e-7
        and (abs(st[:PRE, 30:52]) / SPEED).max() <= 1
        and -r[:PRE, 0].min() < 0.0013
    )
    shots = []
    for i in range(cycles):
        a = PRE + i * LEN
        b = a + LEN
        _, all_v = score(
            st[None, a:b], r[None, a:b], np.asarray(z)[None], free=free[None, a:b]
        )
        v = all_v[0]
        valid = (
            check_commands(
                joints(), cmd[a // 2 : b // 2].repeat(2, axis=0), q[a : b + 1]
            )
            == 0
        )
        ok = bool(ready and valid and v[1] and (r[a - 60 : a, 1] > 0.005).mean() > 0.8)
        dist, angle = return_errors(q[PRE], q[b])
        delta, _ = return_errors(q[a], q[b])
        end = int(v[18]) + 1
        shots.append(
            {
                "retrieved": ok,
                "home": bool(ok and dist < 12 and angle < 12),
                "local": bool(ok and delta < 12 and return_errors(q[a], q[b])[1] < 12),
                "toss": bool(v[2]),
                "flight_ms": int(v[5]),
                "turn_deg": float(v[6]),
                "rise_mm": float(v[7]),
                "fall_mm": float(v[8]),
                "drift_mm": float(v[9]),
                "distance_mm": float(dist),
                "angle_deg": float(angle),
                "from_last_mm": float(delta),
                "start_ms": int(v[17]) + 1,
                "end_ms": end,
                "speed": float(v[15]),
                "depth_mm": float(v[16]),
                "valid": valid,
                "z_mm_from_prelaunch": (
                    1.0e3
                    * (q[a + np.array([end, 160, 320, 480, 760]), 24] - q[PRE, 24])
                ).tolist(),
            }
        )
    row = {
        "mode": test,
        "ready": ready,
        "throws": shots,
        "action_hash": digest(cmd),
        "first_160": digest(cmd[: (PRE + TOUCH) // 2]),
        "first_segment": digest(q[: PRE + TOUCH + 1]),
        "z": z,
        "seed": seed,
    }
    trace = {
        "pixels": np.stack(points).reshape(cycles, 7, 2, 2),
        "encoders": np.stack(enc).reshape(cycles, 4, 22),
    }
    if save:
        trace.update(
            qpos=q,
            qvel=st[:, 30:],
            z=z,
            commands=cmd,
            free=free,
            rgb=np.stack(frames).reshape(cycles, 7, 360, 480, 3),
            sensors=r,
        )
    return row, trace


def run(opt):
    root = opt.folder
    root.mkdir(exist_ok=True, parents=True)
    plan = {
        "seed": opt.seed,
        "pairs": opt.pairs,
        "model": checksum(opt.model),
        "protocol": "Same physical pen and first 160 ms in each matched comparison. 5 tosses after one placement. Blind the two later gates only in mask (no observation) and joints (no images).",
        "runner": checksum(Path(__file__)),
        "policy": checksum(ROOT / "scripts/toss_hold.py"),
        "gates": list(LAND_GATES),
        "exposure_ms": FRAMES,
        "tests": opt.mode or list(TESTS),
    }
    path = root / "protocol.json"
    if path.exists():
        assert plan == json.loads(path.read_text())
    else:
        dump(path, plan)
    lab = Palm()
    lab.rig = WithMount(lab.rig)
    original = plant()
    net = dict(np.load(opt.model))
    report = {}
    first = {}
    tic = time.monotonic()
    try:
        for test in plan["tests"]:
            condition, mode = test.split("_")
            dst = root / test
            dst.mkdir(exist_ok=True)
            f = dst / "rows.json"
            p = dst / "records.npz"
            if f.exists() and p.exists():
                rows = json.loads(f.read_text())["records"]
            else:
                rows = []
                raw = []
                for group, i, z, x, seed in scenarios(opt.pairs, opt.seed):
                    keep = i == 0 and group == "opposite"
                    r, d = run_trial(lab, original, net, z, x, seed, test, keep)
                    r.update(group=group, pair=i, sign=int(np.sign(z[1])))
                    rows.append(r)
                    raw.append((d["pixels"], d["encoders"]))
                    if keep:
                        np.savez_compressed(dst / f"opposite_{r['sign']:+d}.npz", **d)
                dump(f, {"records": rows})
                px, q = zip(*raw, strict=True)
                np.savez_compressed(p, pixels=px, encoders=q)
            assert len(rows) == opt.pairs * 6
            raw = dict(np.load(p))
            for i, r in enumerate(rows):
                u = replay(
                    net,
                    raw["pixels"][i],
                    raw["encoders"][i],
                    mode,
                    condition == "combined",
                    extracted=True,
                )
                assert digest(u) == r["action_hash"]
                if r["pair"] == 0 and r["group"] == "opposite":
                    with np.load(dst / f"opposite_{r['sign']:+d}.npz") as d:
                        assert np.array_equal(
                            u,
                            replay(
                                net,
                                d["rgb"],
                                d["encoders"],
                                mode,
                                condition == "combined",
                            ),
                        )
            reference = [(r["first_160"], r["first_segment"]) for r in rows]
            assert first.setdefault(condition, reference) == reference
            report[test] = v = aggregate(rows)
            print(
                test,
                v["all"]["home_consecutive"],
                v["all"]["retrieved_consecutive"],
                round(time.monotonic() - tic),
                flush=True,
            )
            dump(root / "metrics.json", report)
    finally:
        lab.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=6710259)
    p.add_argument("--model", type=Path, default=LAND)
    p.add_argument("--folder", type=Path, default=DST)
    p.add_argument("--mode", action="append", choices=TESTS)
    p.add_argument("--pairs", type=int, default=24)
    run(p.parse_args())
