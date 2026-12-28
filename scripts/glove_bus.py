"""Close the loop through the portable controller with timestamped packet loss.

Only samples which have actually arrived are available. A stale or reordered
packet never moves a timestamp backwards. All fault windows end before the
settled portion of the trace, so transient errors are also reported.
"""

import argparse
import json
from dataclasses import asdict, replace
from multiprocessing import get_context
from time import monotonic

import mujoco as mj
import numpy as np
from glove_accuracy import (
    ROOT,
    STEP,
    Case,
    drive,
    evaluate,
    measure,
    program,
    readings,
    setting,
    simulate,
    vary,
)
from glove_export import DEST
from glove_model import write_json
from glove_precision import protocol, reduce
from glove_preload import ASSISTED
from glove_rig import scene
from glove_runtime import Servo
from glove_servo import ADAPTIVE, BALANCED, CAPPED

OUT = ROOT / "bus"


def arrivals(n, stamps, transport, miss):
    # Multiple arrivals can coincide. Prefer the newest emitted packet.
    at = np.zeros(n, int)
    ok = (stamps + transport < n) & ~miss
    np.maximum.at(at, stamps[ok] + transport[ok], stamps[ok])
    source = np.maximum.accumulate(at)
    assert np.all(source <= np.arange(n)) and np.all(np.diff(source) >= 0)
    return source


def schedule(c, n, windows, kind):
    rng = np.random.default_rng(c.seed + 453)
    ticks = np.arange(n)
    commands = ticks[::STEP]
    if kind == "fixed":
        return (ticks - c.encoder_ms).clip(min=0), (
            (ticks - c.transmit_ms).clip(min=0) // STEP
        ) * STEP
    # 1 kHz encoder packets with 1-11 ms transit, 500 Hz drive packet
    # with 0/2/4/6 ms transit. Only the controller clock is synchronous.
    drop = rng.random(n) < 0.08
    if kind == "burst":
        for event in windows:
            for start in (event["start"] + c.duration // 3, event["end"] + 120):
                drop[start : start + 100] = True
    sense = arrivals(n, ticks, rng.integers(1, 12, n), drop)
    apply = arrivals(
        n,
        commands,
        2 * rng.integers(0, 4, len(commands)),
        rng.random(len(commands)) < 0.03,
    )
    return sense, apply


def run(c, kind, spiral=False, balanced=False):
    if balanced and not spiral:
        raise ValueError("Balanced gain requires the spiral model")
    if spiral:
        from glove_compact import DEST as SPIRAL_DIR
        from glove_hysteresis import Spiral, plant

        c = replace(c, bare=True, loaded=True)
        servo = Servo(SPIRAL_DIR, mode="drive", balanced=balanced)
    else:
        servo = Servo(DEST, mode="local")
    m = scene(setting(c), empty=True)
    assert m.nq == 22 and not m.neq and m.opt.timestep == 0.001
    d = mj.MjData(m)
    g = vary(m, c)
    if spiral:
        g = plant(c, Spiral(), damper=1.0)
    q, v, a, windows = program(c)
    n = len(q) - 1
    sense, apply = schedule(c, n, windows, kind)
    noise = readings(c, n)
    d.qpos[:] = q[0]
    x = np.empty_like(q)
    x[0] = d.qpos
    tx = np.empty((n, 22))
    speed, torque, feed = [np.empty_like(tx) for _ in range(3)]
    clip = np.zeros_like(tx, bool)
    depth = np.empty(n)
    mj.mj_forward(m, d)
    if mj.get_mjcb_passive():
        raise RuntimeError("Need process-private callback.")
    mj.set_mjcb_passive(g.passive)
    try:
        for i in range(n):
            if i % STEP == 0:
                t = sense[i]
                k = min(n, i + c.estimate_ms + STEP // 2)
                y = measure(x[t], noise[t if kind != "fixed" else i], c.quantum_deg)
                u, ff = servo.tick(
                    y, q[t], q[k], v[k], a[k], age_s=0.001 * (i - t + c.estimate_ms)
                )
                if not spiral:
                    assert not ff.any()
                tx[i], feed[i] = u, ff
                clip[i] = servo.control.clips
            assert apply[i] <= i and apply[i] % STEP == 0
            drive(m, d, tx[apply[i]], feed[apply[i]] if spiral else None, spiral)
            mj.mj_step(m, d)
            x[i + 1] = d.qpos
            speed[i] = d.qvel
            torque[i] = d.qfrc_actuator
            depth[i] = -1.0e3 * d.contact.dist.min(initial=0.0)
    finally:
        mj.set_mjcb_passive(None)
    assert (
        not d.qfrc_applied.any()
        and not d.xfrc_applied.any()
        and not any(w.number for w in d.warning)
    )
    r = {
        "q": x,
        "reference": q,
        "speed": speed,
        "command": tx[apply],
        "torque": torque,
        "clips": clip[apply],
        "depth": depth,
    }
    if spiral:
        r["feed"] = feed[apply]
    score = evaluate(
        r,
        windows,
        [m.joint(i).name for i in range(22)],
        np.arange(22) if spiral else ASSISTED,
    )
    score["max_effort_ratio"] = float((abs(torque) / m.actuator_forcerange[:, 1]).max())
    result = reduce(score)
    result.update(
        test=asdict(c),
        age_max_ms=int(np.max((np.arange(n) - sense)[::2])),
        apply_max_ms=int(np.max((np.arange(n) - apply)[::2])),
        max_all_deg=float(np.rad2deg(abs(x - q)).max()),
        kind=kind,
    )
    if kind == "fixed":
        if spiral:
            _, canonical = simulate(
                c,
                "drive",
                BALANCED if balanced else CAPPED,
                damper=1.0,
                spiral=Spiral(),
            )
        else:
            _, canonical = simulate(c, "local", ADAPTIVE)
        result["diff_rad"] = float(np.max(abs(x - canonical["q"])))
        np.testing.assert_allclose(x, canonical["q"], atol=1.0e-10, rtol=0.0)
    return result, r, sense, apply


def worker(args):
    name, c, kind, save, spiral, balanced, out = args
    row, r, sense, apply = run(c, kind, spiral, balanced)
    if save:
        np.savez_compressed(out / (name + ".npz"), **r, arrival=sense, drive=apply)
    return name, row


def main(n, seed, jobs, spiral=False, balanced=False):
    out = OUT
    if spiral:
        from glove_isolation import OUT as STUDY

        out = STUDY / ("portable/bus_balanced" if balanced else "portable/bus")
    out.mkdir(exist_ok=True, parents=True)
    initial = run(Case(), "fixed", spiral, balanced)[0]
    print("simulator-free vs RNE", initial["diff_rad"], flush=True)
    tasks = []
    for name, c, _, keep in protocol(n, seed, "short"):
        for kind in ("jitter", "burst"):
            tasks.append(
                (
                    name[:3] + "_" + kind,
                    replace(c, estimate_ms=2),
                    kind,
                    keep,
                    spiral,
                    balanced,
                    out,
                )
            )
    rows = {}
    start = monotonic()
    with get_context("spawn").Pool(jobs) as pool:
        for k, v in pool.imap_unordered(worker, tasks):
            rows[k] = v
            if len(rows) % 20 == 0:
                print(len(rows), round(monotonic() - start, 1), flush=True)
    write_json(out / "metrics.json", dict(sorted(rows.items())))
    summary = {"fixed": initial}
    for tag in ("jitter", "burst"):
        data = [v for v in rows.values() if v["kind"] == tag]
        summary[tag] = {
            "n": len(data),
            **{
                k: int(sum(v[k] for v in data))
                for k in ("quiet", "precise", "valid", "pass")
            },
        }
        for k in (
            "movement_rms_deg",
            "movement_peak_deg",
            "overshoot_deg",
            "worst_tail_abs_deg",
            "all_joints_pp_deg",
            "motor_pp_Nm",
            "age_max_ms",
            "apply_max_ms",
            "max_all_deg",
        ):
            summary[tag][k] = np.percentile(
                [v[k] for v in data], [50, 95, 100]
            ).tolist()
        print(tag, json.dumps(summary[tag]), flush=True)
    write_json(out / "summary.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--n", type=int, default=96)
    p.add_argument("--seed", type=int, default=94273083)
    p.add_argument("--spiral", action="store_true")
    p.add_argument("--balanced", action="store_true")
    args = p.parse_args()
    main(args.n, args.seed, args.jobs, args.spiral, args.balanced)
