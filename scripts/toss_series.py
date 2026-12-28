"""Five throws from one physical placement. No reset, fixture or scored-state input."""

import argparse
import json
import time
from pathlib import Path

import mujoco as mj
import numpy as np
from demo import check_commands
from hand import ROOT
from pen_judge import digest, joints
from pen_lab import BASE, configure
from pen_protocol import checksum, dump
from spin import SPEED
from toss_anchor import compensate, shift
from toss_eval import Palm, scenarios
from toss_lab import SHIFT, SIDE, project, return_errors, score
from toss_policy import GATE, LEN, OBS, PRE, READY, from_image, policy

WEIGHTS = ROOT / "models/pen_toss_home.npz"
OUT = BASE / "series"
NUMBER = 5
MODES = ("adaptive", "blind_return", "delay6")


def play(engine, net, z, x, seed, mode, retain=False):
    # Keep the encoder bias fixed over the entire sequence.
    rng = np.random.default_rng(seed)
    bias = rng.normal(0.0, 0.00025, 22)
    m = engine.m
    d = engine.d
    configure(m, *z, d=d)
    mj.mj_resetData(m, d)
    d.qpos[:] = x[1:30]
    n = PRE + LEN * NUMBER
    state = np.empty((n, 58))
    sensors = np.empty((n, 26))
    free = np.empty(n, bool)
    issued = np.empty((n // 2, 22))
    commands = np.empty_like(issued)
    lag = 3 if mode == "delay6" else 0
    tick = 0
    images = []
    pixels = []
    encoder = []

    def drive(block):
        nonlocal tick
        for u in block:
            i = tick // 2
            issued[i] = u
            d.ctrl[:] = issued[max(0, i - lag)]
            commands[i] = d.ctrl
            for _ in range(2):
                mj.mj_step(m, d)
                state[tick, 0] = d.time
                state[tick, 1:30] = d.qpos
                state[tick, 30:] = d.qvel
                sensors[tick] = d.sensordata
                free[tick] = not np.any(d.contact.geom == engine.obj)
                tick += 1

    drive(np.tile(READY, (PRE // 2, 1)))
    for k in range(NUMBER):
        base = PRE + k * LEN
        points = []
        for stage, stamps in [("lift", OBS[:1]), ("receive", OBS[1:])]:
            for stamp in stamps:
                assert base + stamp + 20 <= tick
                rgb = engine.rig.image(
                    state[base + stamp - 1, 1:30], SIDE, shift=SHIFT, dense=True
                )[0]
                if retain:
                    images.append(rgb.copy())
                px = from_image(rgb)
                pixels.append(px)
                points.append(px)
            q = d.qpos[:22] + bias + rng.normal(0.0, 0.00045, 22)
            encoder.append(q.copy())
            p = np.stack(points)[None]
            if stage == "receive" and mode == "blind_return":
                p[:, 1:] = np.nan
                q = READY
            block = policy(net, p, q[None], stage)
            if "anchor_layers" in net:
                if stage == "lift":
                    if k == 0:
                        reference = p[:, 0].copy()
                    correction = shift(net, reference, p[:, 0], q[None])
                block = compensate(net, block, correction, stage)
            drive(block[0])
        assert tick == base + LEN
    assert (
        tick == n
        and abs(d.time - 0.001 * n) < 1e-8
        and not any(w.number for w in d.warning)
    )
    assert not (np.any(d.xfrc_applied) or np.any(d.qfrc_applied))
    q = np.vstack([x[1:30], state[:, 1:30]])
    assert np.isfinite(q).all()
    launch = q[PRE]
    valid = (
        check_commands(joints(), commands[: PRE // 2].repeat(2, axis=0), q[: PRE + 1])
        == 0
    )
    ready = bool(
        (sensors[PRE - 60 : PRE, 1] > 0.005).mean() > 0.8
        and sensors[0, 0] >= -1e-7
        and valid
        and (abs(state[:PRE, 30:52]) / SPEED).max() <= 1
        and -sensors[:PRE, 0].min() < 0.0013
    )
    rows = []
    frames = np.stack(pixels).reshape(NUMBER, 3, 2, 2)
    enc = np.stack(encoder).reshape(NUMBER, 2, 22)
    labels = []
    for k in range(NUMBER):
        a = PRE + k * LEN
        b = a + LEN
        _, detail = score(
            state[None, a:b],
            sensors[None, a:b],
            np.asarray(z)[None],
            free=free[None, a:b],
        )
        v = detail[0]
        valid = (
            check_commands(
                joints(), commands[a // 2 : b // 2].repeat(2, axis=0), q[a : b + 1]
            )
            == 0
        )
        dist, angle = return_errors(launch, q[b])
        local, turn = return_errors(q[a], q[b])
        retrieved = bool(
            v[1] and valid and ready and (sensors[a - 60 : a, 1] > 0.005).mean() > 0.8
        )
        rows.append(
            {
                "retrieved": retrieved,
                "home": bool(retrieved and dist < 12 and angle < 12),
                "local": bool(retrieved and local < 12 and turn < 12),
                "toss": bool(v[2]),
                "start_ms": int(v[17]) + 1,
                "end_ms": int(v[18]) + 1,
                "flight_ms": int(v[5]),
                "rise_mm": float(v[7]),
                "fall_mm": float(v[8]),
                "turn_deg": float(v[6]),
                "speed": float(v[15]),
                "depth_mm": float(v[16]),
                "support": float(v[11]),
                "drift_mm": float(v[9]),
                "distance_mm": float(dist),
                "angle_deg": float(angle),
                "from_last_mm": float(local),
                "from_last_deg": float(turn),
                "valid_command": valid,
                "clear_images": int(np.isfinite(frames[k]).all((1, 2)).sum()),
            }
        )
        targets = project(q[a + np.array([100, 120, 140])])
        labels.append(targets)
    result = {
        "ready": ready,
        "throws": rows,
        "first_lift": digest(issued[PRE // 2 : (PRE + GATE) // 2]),
        "action_hash": digest(commands),
    }
    traces = {"pixels": frames, "encoders": enc, "targets": np.stack(labels)}
    if retain:
        traces.update(
            qpos=q,
            qvel=state[:, 30:],
            sensors=sensors,
            commands=commands,
            issued=issued,
            free=free,
            z=z,
            seed=seed,
            rgb=np.stack(images).reshape(NUMBER, 3, 360, 480, 3),
        )
    return result, traces


def aggregate(rows):
    result = {}
    for group in ["all", "opposite", "mixed", "stress"]:
        selected = [r for r in rows if group == "all" or r["group"] == group]
        values = result[group] = {"count": len(selected)}
        for metric in ["home", "retrieved", "toss", "local"]:
            ok = np.array([[v[metric] for v in r["throws"]] for r in selected])
            alive = np.logical_and.accumulate(ok, axis=1)
            values[metric] = ok.sum(0).tolist()
            values[metric + "_consecutive"] = alive.sum(0).tolist()
            values[metric + "_both"] = (
                alive.reshape(-1, 2, NUMBER).all(1).sum(0).tolist()
            )
        for metric in [
            "distance_mm",
            "angle_deg",
            "flight_ms",
            "turn_deg",
            "rise_mm",
            "from_last_mm",
        ]:
            data = np.array([[v[metric] for v in r["throws"]] for r in selected])
            values[metric + "_p50"] = np.median(data, 0).tolist()
            values[metric + "_p90"] = np.percentile(data, 90, axis=0).tolist()
    return result


def bench(opt):
    dst = opt.folder
    dst.mkdir(parents=True, exist_ok=True)
    manifest = {
        "model_sha256": checksum(opt.model),
        "driver": checksum(Path(__file__)),
        "seed": opt.seed,
        "pairs": opt.pairs,
        "cycles": NUMBER,
        "period_ms": LEN,
        "setup_ms": PRE,
        "protocol": "One placement, five consecutive throws without resetting. Same control weights on every throw.",
        "home": "Successful retrieval each time. Geometric midpoint <12 mm and directed axis error <12 deg from the original prelaunch pose, including the fifth throw.",
    }
    path = dst / "manifest.json"
    if path.exists():
        assert json.loads(path.read_text()) == manifest
    else:
        dump(path, manifest)
    net = dict(np.load(opt.model))
    engine = Palm()
    reference = None
    summary = {}
    try:
        for mode in opt.mode or MODES:
            root = dst / mode
            root.mkdir(exist_ok=True)
            path = root / "result.json"
            if path.exists() and (root / "records.npz").exists():
                rows = json.loads(path.read_text())["records"]
            else:
                rows = []
                records = []
                start = time.monotonic()
                for group, k, z, x, seed in scenarios(opt.pairs, opt.seed):
                    save = k == 0
                    row, take = play(engine, net, z, x, seed, mode, save)
                    row.update(
                        group=group, pair=k, sign=int(np.sign(z[1])), z=z, seed=seed
                    )
                    rows.append(row)
                    records.append([take[t] for t in ["pixels", "encoders", "targets"]])
                    if save:
                        np.savez_compressed(
                            root / f"{group}_{k}_{row['sign']:+d}.npz", **take
                        )
                    if k % 8 == 0 and z[1] > 0:
                        print(mode, group, k, int(time.monotonic() - start), flush=True)
                a, b, c = zip(*records, strict=True)
                np.savez_compressed(
                    root / "records.npz",
                    pixels=np.stack(a),
                    encoders=np.stack(b),
                    targets=np.stack(c),
                )
                dump(path, {"records": rows})
            keys = [r["first_lift"] for r in rows]
            if reference is not None:
                assert keys == reference
            reference = keys
            summary[mode] = aggregate(rows)
            print(
                mode,
                summary[mode]["all"]["home_consecutive"],
                summary[mode]["all"]["retrieved_consecutive"],
                flush=True,
            )
            dump(dst / "metrics.json", summary)
    finally:
        engine.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pairs", type=int, default=48)
    ap.add_argument("--seed", type=int, default=61564231)
    ap.add_argument("--folder", type=Path, default=OUT)
    ap.add_argument("--model", type=Path, default=WEIGHTS)
    ap.add_argument("--mode", choices=MODES, action="append")
    bench(ap.parse_args())
