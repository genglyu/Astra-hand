"""Fresh paired evaluation with three uninterrupted attempts, variable inertia and hardware."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import mujoco as mj
import numpy as np
from hand import ROOT, axis
from pen_again import Again
from pen_balance import EXPOSURES, READS, SPAN, early
from pen_bench import signed
from pen_condition import PHOTOS, READINGS, Controller, replay
from pen_crosscheck import Verify
from pen_judge import digest, evaluate
from pen_lab import BASE, U0, configure, inertias, plant
from pen_policy import END, GATES, SETTLE, Attempt, read_camera
from pen_protocol import cases, checksum, dump
from pen_retry import RESTART
from pen_shift import Shift, setup
from pen_short import BAL, EDGE
from spin import FWD

WEIGHT = ROOT / "models/pen_complete.npz"
FOLDER = BASE / "unknown"
SIZES = {
    "opposite": 40,
    "mixed": 40,
    "stress": 24,
    "center": 20,
    "ends": 20,
    "hardware": 24,
}
MODES = ("baseline", "full", "offset_only", "forget")
SENSORS = ("pre_p", "pre_e", "p", "e")
TOTAL = SPAN + 3 * END


def generate(seed, groups):
    plan = []
    for g, n in groups.items():
        task = g if g in ("opposite", "stress") else "mixed"
        extra = 1 if g == "ends" else 0
        for c in cases(seed + 217 * (list(SIZES).index(g) - extra), {task: n}):
            z = c["z"]
            if g in ("center", "ends"):
                z = [14.0, 14.0, 0.7, 4 / 7]
            plan.append(
                {
                    "group": g,
                    "pair": c["pair"],
                    "seed": c["seeds"][0],
                    "x": c["x"][0],
                    "z": z,
                }
            )
    return plan


def pen(case, sign):
    z = signed(case, sign)
    if case["group"] == "ends":
        z.append(54.0)
    return z


def hardware(m, original, case):
    m.opt.gravity[:] = original.opt.gravity
    m.actuator_gainprm[:] = original.actuator_gainprm
    m.actuator_biasprm[:] = original.actuator_biasprm
    m.geom_solref[:] = original.geom_solref
    if case["group"] == "hardware":
        return setup(m, "compound", case["seed"] + 8904), 3
    return None, 0


def property_target(z):
    g, c, f, r = z[:4]
    e = z[4] if len(z) > 4 else c / r
    r2 = 1e6 * (np.array([1.0 - r, r]) @ inertias()[:, 0]) + r * e**2 - c**2
    return np.r_[g, c, f, np.sqrt(r2)]


def score(data, z, both, first):
    row = evaluate(data, z)
    reasons = row["reasons"]
    if first:
        a = axis(data["approach"][:, 26:30])
        if not both or np.hypot(a @ FWD, a[:, 1]).min() <= 0.08:
            reasons.append("unstable_close")
    else:
        reasons = [s for s in reasons if s != "overlap_at_start"]
        if not both or (data["audit"][:SETTLE, 1] > 0.005).mean() <= 0.9:
            reasons.append("unsupported_restart")
    stop_errors = (
        "radius_stop",
        "speed_stop",
        "penetration_stop",
        "angle_span",
        "com_span",
        "stop_support",
        "final_angle",
    )
    five = all(r in stop_errors for r in reasons)
    row.update(reasons=reasons, success=not reasons, five=five)
    row.pop("turns")
    return row


class Original:
    def __init__(self, net, again, memory):
        self.net, self.resume, self.probe_model = net
        self.again = again
        if again:
            self.c = Again(self.net, self.resume, memory[1])
            self.d = memory[None]

    def probe(self, p, q, **kwargs):
        c = early(self.probe_model, p, q)
        self.d = np.array([[14.0, c or 0.0, 0.7, 38.0]])
        self.c = Attempt(self.net, c)

    def image(self, t, p, **kwargs):
        store = self.c.points if self.again else self.c.rgb_points
        store[t if not self.again or t else -20] = p

    def joint(self, t, q):
        if self.again:
            self.c.joints[t] = q
        else:
            self.c.joint(t, q)

    def step(self, t):
        u = self.c.step(t)
        if not self.again and self.c.next_memory is not None:
            self.d[0, 1] = self.c.next_memory
        return u


def controller(net, mode, k, mem):
    return Original(net, k, mem) if mode == "baseline" else Controller(net, mem, mode)


def take(rig, original, net, case, sign, mode, save):
    m, d = rig.m, rig.d
    z = pen(case, sign)
    rig.shift, lag = hardware(m, original, case)
    configure(m, *z, d=d)
    mj.mj_resetData(m, d)
    x = np.array(case["x"])
    d.qpos[:] = x[1:30]
    d.qvel[:] = x[30:]
    seed = case["seed"]
    rng = np.random.default_rng(seed)
    bias = rng.normal(0, 0.00025, 22)
    noise = bias + rng.normal(0, 0.00045, (3, len(READINGS), 22))
    pre = bias + rng.normal(0, 0.00045, (len(READS), 22))
    pre[-1] = noise[0, 0]
    tick = 0
    q = np.empty((TOTAL + 1, 29))
    q[0] = d.qpos
    v = np.empty((TOTAL, 28))
    r = np.empty((TOTAL, 26))
    issued = np.empty((TOTAL // 2, 22))
    cmd = np.empty_like(issued)

    def drive(block):
        nonlocal tick
        for target in block:
            j = tick // 2
            issued[j] = target
            cmd[j] = issued[max(0, j - lag)]
            d.ctrl[:] = cmd[j]
            for _ in range(2):
                mj.mj_step(m, d)
                q[tick + 1] = d.qpos
                v[tick] = d.qvel
                r[tick] = d.sensordata
                tick += 1

    drive(np.tile(U0, (SPAN // 2, 1)))
    pre_e = q[READS, :22] + pre
    pre_rgb = np.stack([rig.render(q, max(t, 0), "rgb") for t in EXPOSURES])
    pre_p = np.stack([read_camera(f) for f in pre_rgb])
    rows = []
    mem = None
    frames = []
    px = []
    enc = []
    safe = True
    for k in range(3):
        start = SPAN + END * k
        both = rig.contacts()[1]
        assert tick == start
        agent = controller(net, mode, k, mem)
        if not k:
            agent.probe(pre_p, pre_e, extracted=True)
        before = agent.d[0].copy()
        i = j = 0
        for t in GATES:
            assert start + t == tick
            while i < len(PHOTOS) and (not i or PHOTOS[i] + 20 <= t):
                stamp = PHOTOS[i]
                when = start + stamp if stamp else start - 20
                assert when + 20 <= tick
                image = pre_rgb[-1] if not i and not k else rig.render(q, when, "rgb")
                if save:
                    frames.append(image)
                px.append(read_camera(image))
                agent.image(stamp, px[-1], extracted=True)
                i += 1
            while j < len(READINGS) and READINGS[j] <= t:
                enc.append(q[start + READINGS[j], :22] + noise[k, j])
                agent.joint(READINGS[j], enc[-1])
                j += 1
            drive(agent.step(t))
        assert tick == start + END
        mem = agent.d[0].copy()
        data = {
            "qpos": q[start : tick + 1],
            "qvel": v[start:tick],
            "commands": cmd[start // 2 : tick // 2],
            "audit": r[start:tick],
        }
        if not k:
            data.update(
                start=x,
                approach=np.column_stack(
                    [
                        0.001 * np.arange(1, SPAN + 1),
                        q[1 : SPAN + 1],
                        v[:SPAN],
                        r[:SPAN],
                    ]
                ),
            )
        row = score(data, z, both, not k)
        safe = bool(
            safe
            and row["peak_depth_mm"] < 1.3
            and row["peak_speed_ratio"] <= 1.0
            and not row["command_violations"]
            and not row["slip"]
            and "overlap_at_start" not in row["reasons"]
        )
        row.update(
            admissible=safe,
            qualified=bool(safe and row["success"]),
            memory_in=before.tolist(),
            memory_out=mem.tolist(),
            hash=digest(issued[start // 2 : tick // 2]),
        )
        rows.append(row)
    assert (
        tick == TOTAL and abs(d.time - 0.001 * tick) < 1.0e-8 and np.isfinite(q).all()
    )
    assert (
        not np.any(d.qfrc_applied)
        and not np.any(d.xfrc_applied)
        and not any(w.number for w in d.warning)
    )
    row = {
        "group": case["group"],
        "pair": case["pair"],
        "sign": sign,
        "z": z,
        "target": property_target(z).tolist(),
        "seed": seed,
        "mode": mode,
        "attempts": rows,
        "issued_hash": digest(issued),
        "action_hash": digest(cmd),
        "start_rgb": digest(pre_rgb[0]),
        "start_q": digest(q[: SPAN + 1]),
    }
    trace = {
        "pre_p": pre_p,
        "pre_e": pre_e,
        "p": np.stack(px).reshape(3, len(PHOTOS), 2, 2),
        "e": np.stack(enc).reshape(3, len(READINGS), 22),
    }
    if save:
        trace.update(
            start=x,
            z=z,
            qpos=q,
            commands=cmd,
            issued=issued,
            pre_rgb=pre_rgb,
            rgb=np.stack(frames).reshape(3, len(PHOTOS), 360, 480, 3),
        )
    return row, trace


def verify(net, row, data):
    mode = row["mode"]
    mem = None
    a = [np.tile(U0, (SPAN // 2, 1))]
    for k, r in enumerate(row["attempts"]):
        if mode == "baseline":
            agent = Original(net, k, mem)
            if not k:
                agent.probe(data["pre_p"], data["pre_e"])
            before = agent.d[0].copy()
            for t, p in zip(PHOTOS, data["p"][k], strict=True):
                agent.image(t, p)
            for t, q in zip(READINGS, data["e"][k], strict=True):
                agent.joint(t, q)
            u = np.vstack([agent.step(t) for t in GATES])
            mem = agent.d[0].copy()
        else:
            u, before, mem = replay(
                net,
                data["p"][k],
                data["e"][k],
                data["pre_p"],
                data["pre_e"],
                mem,
                mode,
                extracted=True,
            )
        assert (
            before.tolist() == r["memory_in"]
            and mem.tolist() == r["memory_out"]
            and digest(u) == r["hash"]
        )
        a.append(u)
    u = np.vstack(a)
    assert digest(u) == row["issued_hash"]
    if row["group"] == "hardware":
        u = np.vstack([np.tile(u[0], (3, 1)), u[:-3]])
    assert digest(u) == row["action_hash"]
    return u


def report(rows):
    out = {}
    for group in ("all", *SIZES):
        r = [t for t in rows if t["group"] == group or group == "all"]
        if not r:
            continue
        h = np.array([[s["qualified"] for s in t["attempts"]] for t in r])
        ok = np.logical_or.accumulate(h, 1)
        slipped = np.array([[s["slip"] for s in t["attempts"]] for t in r])
        dropping = np.logical_or.accumulate(slipped, 1)
        target = np.array([t["target"] for t in r])
        v = out[group] = {
            "count": len(r),
            "by_attempt": h.sum(0).tolist(),
            "within": ok.sum(0).tolist(),
            "both": ok.reshape(-1, 2, 3).all(1).sum(0).tolist(),
            "all_three": int(h.all(1).sum()),
            "slipped": dropping.sum(0).tolist(),
            "no_drop_within": (ok & ~dropping).sum(0).tolist(),
            "first_reasons": dict(
                Counter(s for t in r for s in t["attempts"][0]["reasons"])
            ),
            "median_work_J": np.median(
                [[s["positive_work_J"] for s in t["attempts"]] for t in r], 0
            ).tolist(),
        }
        for k in ("memory_in", "memory_out"):
            y = np.array([t["attempts"][0][k] for t in r])
            v[k] = {
                "mae": np.mean(abs(y - target), 0).tolist(),
                "correct_end": int((y[:, 1] * target[:, 1] > 0).sum()),
            }
    return out


def save_raw(path, data):
    np.savez_compressed(path, **data)


def bench(opt):
    groups = {g: opt.pairs or SIZES[g] for g in opt.group or SIZES}
    root = opt.folder
    root.mkdir(exist_ok=True, parents=True)
    modes = opt.mode or MODES
    plan = {
        "seed": opt.seed,
        "groups": groups,
        "cases": generate(opt.seed, groups),
        "conditions": list(modes),
        "driver": checksum(Path(__file__)),
        "code": {
            k: checksum(ROOT / "scripts" / (k + ".py"))
            for k in (
                "pen_response",
                "pen_condition",
                "pen_policy",
                "spin_camera",
                "pen_judge",
            )
        },
        "weights": {f.stem: checksum(f) for f in (EDGE, BAL, RESTART, opt.weight)},
        "protocol": "Three uninterrupted attempts from one placement under normal gravity. Controller never observes contacts, success or domain. Both signs of every pen, replicated sensor and pose randomness. Matched center and ends sets have different transverse moments. Hardware combines 1 mm camera shift, 5 deg gravity tilt, 6 ms actuator lag, gain error up to 7% and 4 ms contact constant.",
        "duration_ms": TOTAL,
        "frames_ms_after_probe": PHOTOS.tolist(),
        "encoders_ms_after_probe": READINGS.tolist(),
        "descriptor_units": ["g", "mm", "sliding", "radius of gyration in mm"],
    }
    f = root / "protocol.json"
    if f.exists():
        assert json.loads(f.read_text()) == plan
    else:
        dump(f, plan)
    prev = {}
    rig = Shift(None)
    orig = plant()
    tester = Verify()
    model = tester.m
    fullref = plant(full=True, audit=False)
    tic = time.monotonic()
    summary = {}
    try:
        for mode in modes:
            net = (
                [dict(np.load(f)) for f in (EDGE, RESTART, BAL)]
                if mode == "baseline"
                else dict(np.load(opt.weight))
            )
            check = 0
            folder = root / mode
            folder.mkdir(exist_ok=True)
            items = []
            for g, group_size in groups.items():
                jf = folder / (g + ".jsonl")
                pf = folder / (g + ".npz")
                if jf.exists() and pf.exists():
                    rows = [json.loads(l) for l in jf.read_text().splitlines()]
                else:
                    rows = []
                    traces = []
                    for c in plan["cases"]:
                        if c["group"] != g:
                            continue
                        k = c["pair"]
                        for sign in (-1, 1):
                            retain = k == 0 and mode in ("baseline", "full")
                            r, trace = take(rig, orig, net, c, sign, mode, retain)
                            if retain:
                                save_raw(folder / f"{g}_{sign:+d}.npz", trace)
                            traces.append([trace[tag] for tag in SENSORS])
                            rows.append(r)
                        assert rows[-1]["start_rgb"] == rows[-2]["start_rgb"]
                        if k % 8 == 0:
                            print(mode, g, k, round(time.monotonic() - tic), flush=True)
                    np.savez_compressed(
                        pf, **dict(zip(SENSORS, zip(*traces, strict=True), strict=True))
                    )
                    jf.write_text(
                        "".join(json.dumps(r, allow_nan=False) + "\n" for r in rows)
                    )
                data = dict(np.load(pf))
                assert len(rows) == group_size * 2
                for j, r in enumerate(rows):
                    u = verify(net, r, {name: v[j] for name, v in data.items()})
                    path = folder / f"{g}_{r['sign']:+d}.npz"
                    if not r["pair"] and path.exists():
                        t = dict(np.load(path))
                        hardware(model, fullref, r)
                        for k, px in [("pre_rgb", "pre_p"), ("rgb", "p")]:
                            points = np.stack(
                                [read_camera(p) for p in t[k].reshape(-1, 360, 480, 3)]
                            )
                            assert np.array_equal(
                                points.reshape(t[px].shape), t[px], equal_nan=True
                            )
                        for k in SENSORS:
                            assert np.array_equal(data[k][j], t[k], equal_nan=True)
                        assert np.array_equal(t["commands"], u)
                        tester.physics(t)
                        check += 1
                key = [(r["start_q"], r["start_rgb"]) for r in rows]
                assert prev.setdefault(g, key) == key
                if mode in ("full", "forget"):
                    same = [r["attempts"][0]["hash"] for r in rows]
                    assert prev.setdefault((g, "first"), same) == same
                items.extend(rows)
                summary[mode] = report(items)
                summary[mode]["sensor_attempts"] = len(items) * 3
                summary[mode]["full_physics"] = check
                dump(root / "metrics.json", summary)
                print(
                    mode,
                    g,
                    summary[mode][g]["within"],
                    summary[mode][g]["all_three"],
                    flush=True,
                )
    finally:
        rig.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weight", type=Path, default=WEIGHT)
    p.add_argument("--pairs", type=int, default=0)
    p.add_argument("--group", action="append", choices=list(SIZES))
    p.add_argument("--mode", action="append", choices=MODES)
    p.add_argument("--folder", type=Path, default=FOLDER)
    p.add_argument("--seed", type=int, default=82750039)
    bench(p.parse_args())
