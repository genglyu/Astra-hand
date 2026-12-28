"""How long can the original feedback spin, without restarts? Same scoring per revolution."""

import argparse
import json
import time
from pathlib import Path

import mujoco as mj
import numpy as np
from demo import check_commands
from pen_balance import EXPOSURES, READS, SPAN, early
from pen_bench import signed
from pen_extend import advance, gates, replay
from pen_judge import Trial, digest, evaluate, joints
from pen_lab import BASE, U0, axis, configure
from pen_policy import ENC_TIMES, PERIOD, SETTLE, Attempt, read_camera
from pen_protocol import checksum, dump, protocol
from pen_short import BAL, EDGE, Short
from spin import FWD, SPEED

DST = BASE / "streak"
COUNTS = {"opposite": 32, "mixed": 32, "stress": 16}


def score(d, n):
    q = d["qpos"]
    v = d["qvel"]
    r = d["audit"]
    ready = d["approach"]
    x = d["start"]
    data = np.vstack([x[1:30], ready[:, 1:30]])
    cmds = d["commands"].repeat(2, axis=0)
    ar = np.vstack([ready[:, 58:], r])
    av = np.vstack([ready[:, 30:58], v])
    direction = axis(q[:, 25:])
    track = np.unwrap(np.arctan2(-direction[:, 1], direction @ FWD)) / (2 * np.pi)
    track -= track[0]
    radius = np.hypot(direction[:, 1], direction @ FWD)
    before = axis(data[:, 25:])
    old = np.hypot(before[:, 1], before @ FWD)
    z = d["z"]
    c = q[:, 22:25] * 1e3 + z[1] * direction
    speed = np.max(abs(v[:, :22]) / SPEED, 1)

    def ok(i, j):
        return bool(
            speed[i:j].max() <= 1.0
            and r[i:j, 0].min() > -0.0013
            and radius[i : j + 1].min() > 0.08
            and check_commands(joints(), cmds[i:j], q[i : j + 1]) == 0
        )

    prep = bool(
        ready[0, 58] > -1.0e-7
        and ready[:, 58].min() > -0.0013
        and ready[-1, 59] > 0.005
        and d["pair_start"]
        and old.min() > 0.08
        and (abs(ready[:, 30:52]) / SPEED).max() <= 1
        and check_commands(joints(), np.tile(U0, (SPAN, 1)), data) == 0
        and ok(0, SETTLE)
    )
    seq = []
    cycles = []
    alive = prep
    prev = SETTLE
    for k in range(n):
        t = prev + PERIOD
        turn = track[t] - track[prev]
        support = np.mean(r[prev:t, 1] > 0.005)
        active = bool(
            abs(turn - 1) < 0.125
            and abs(track[t] - (k + 1)) < 0.125
            and radius[prev : t + 1].mean() > 0.29
            and support > 0.90
            and ok(prev, t)
        )
        cycles.append(
            [
                float(turn),
                float(track[t]),
                float(radius[prev : t + 1].min()),
                float(radius[prev : t + 1].mean()),
                float(support),
            ]
        )
        alive = alive and active
        seq.append(alive)
        prev = t
    span = float(np.linalg.norm(np.ptp(c[-501:], axis=0)))
    wobble = float(np.ptp(track[-501:]) * 360)
    stop = bool(
        abs(track[-1] - n) < 0.06
        and span < 2
        and wobble < 7
        and np.mean(r[-500:, 1] > 0.005) > 0.95
        and ok(prev, len(r))
    )
    success = stop and alive
    if n == 5 and d["pair_start"] and old.min() > 0.08:
        std = evaluate(d, z)
        assert success == std["success"] and sum(seq) == std["turns"]
    return {
        "success": success,
        "turns": int(sum(seq)),
        "stop": stop,
        "net": float(track[-1]),
        "cycles": cycles,
        "prepared": prep,
        "slipped": bool(np.mean(r[-500:, 1] > 0.005) < 0.5 or c[-1, 2] < 50),
        "angle_span": wobble,
        "com_span": span,
        "peak_speed": float((abs(av[:, :22]) / SPEED).max()),
        "peak_depth_mm": float(-ar[:, 0].min() * 1e3),
        "support": float(np.mean(r[SETTLE:prev, 1] > 0.005)),
        "work_J": float(np.maximum(0.0, ar[:, 4:] * av[:, :22]).sum() * 0.001),
    }


class Streak(Trial):
    def run_long(self, z, x, seed, probe, n, steady=None, keep=False):
        m, d = self.m, self.d
        configure(m, *z, d=d)
        mj.mj_resetData(m, d)
        d.qpos[:] = x[1:30]
        d.qvel[:] = x[30:]
        g, times, reads = gates(n)
        end = g[-1] + 720
        rng = np.random.default_rng(seed)
        bias = rng.normal(0, 0.00025, 22)
        noise = bias + rng.normal(0, 0.00045, (len(ENC_TIMES), 22))
        pre = bias + rng.normal(0, 0.00045, (len(READS), 22))
        pre[-1] = noise[0]
        noise = np.vstack(
            [noise, bias + rng.normal(0, 0.00045, (len(reads) - len(noise), 22))]
        )
        approach = np.empty((SPAN, 84))
        d.ctrl[:] = probe["probe"]
        assert np.array_equal(d.ctrl, U0)
        for j in range(SPAN):
            mj.mj_step(m, d)
            approach[j] = np.r_[d.time, d.qpos, d.qvel, d.sensordata]
        start = self.contacts()[1]
        prefix = np.vstack([x[1:30], approach[:, 1:30]])
        early_rgb = np.stack([self.render(prefix, max(0, t), "rgb") for t in EXPOSURES])
        before = prefix[READS, :22] + pre
        px0 = np.stack([read_camera(i) for i in early_rgb])
        mem = early(probe, px0, before)
        agent = Attempt(self.net, mem)
        q = np.empty((end + 1, 29))
        q[0] = d.qpos
        v = np.empty((end, 28))
        r = np.empty((end, 26))
        cmd = []
        images = []
        t = i = j = 0
        for gate in g:
            assert t == gate
            while i < len(times) and (not i or times[i] + 20 <= gate):
                img = early_rgb[-1] if not i else self.render(q, times[i], "rgb")
                if keep:
                    images.append(img)
                agent.image(times[i], img)
                i += 1
            while j < len(reads) and reads[j] <= t:
                agent.joint(reads[j], q[reads[j], :22] + noise[j])
                j += 1
            block = advance(agent, self.net, gate, n, steady)
            cmd.append(block)
            for u in block:
                d.ctrl[:] = u
                for _ in range(2):
                    mj.mj_step(m, d)
                    q[t + 1] = d.qpos
                    v[t] = d.qvel
                    r[t] = d.sensordata
                    t += 1
        assert not any(w.number for w in d.warning)
        assert not (np.any(d.xfrc_applied) or np.any(d.qfrc_applied))
        assert (
            abs(d.time - 0.001 * (end + SPAN)) < 1e-8
            and t == end
            and np.isfinite(q).all()
        )
        data = {
            "commands": np.vstack(cmd),
            "pixels": np.stack(list(agent.rgb_points.values())),
            "encoders": np.stack(list(agent.encoder.values())),
            "qpos": q,
            "qvel": v,
            "audit": r,
            "approach": approach,
            "early_pixels": px0,
            "early_encoders": before,
            "pair_start": start,
            "start": x,
            "seed": seed,
            "z": z,
        }
        if keep:
            data.update(rgb=np.stack(images), early_rgb=early_rgb)
        result = score(data, n)
        result.update(
            z=z,
            early=mem,
            memory_out=agent.next_memory,
            initial_frame=digest(early_rgb[0]),
            command_hash=digest(data["commands"]),
        )
        return result, data


def perf(rows, n):
    return {
        g: {
            "count": len(a),
            "success": sum(r["success"] for r in a),
            "slips": sum(r["slipped"] for r in a),
            "both": int(
                np.asarray([r["success"] for r in a]).reshape(-1, 2).all(1).sum()
            ),
            "prefix": [sum(r["turns"] >= i for r in a) for i in range(1, n + 1)],
        }
        for g in COUNTS
        if (a := [r for r in rows if r["group"] == g])
    }


def run(opt):
    count = {g: opt.pairs or v for g, v in COUNTS.items()}
    folder = opt.folder
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / "protocol.json"
    plan = protocol(opt.seed, count)
    plan.update(
        driver=checksum(Path(__file__)),
        model=checksum(EDGE),
        probe=checksum(BAL),
        steady=checksum(opt.steady) if opt.steady else None,
        horizon=f"First exposure to a pen, one 80 ms probe, {opt.turns} turns and one brake with no reset.",
        conditions=["continuous"],
        extra="Only the first of the pre-sampled starts is used. Score each revolution including cumulative angle, and the final brake.",
        timing={
            "gates_frames_encoders_after_close": [t.tolist() for t in gates(opt.turns)]
        },
        turns=opt.turns,
    )
    if path.exists():
        assert plan == json.loads(path.read_text())
    else:
        dump(path, plan)
    net = dict(np.load(EDGE))
    probe = dict(np.load(BAL))
    steady = dict(np.load(opt.steady)) if opt.steady else None
    rig = Streak(net)
    rows = []
    tic = time.monotonic()
    fields = ["early_pixels", "early_encoders", "pixels", "encoders"]
    try:
        for g in count:
            f = folder / (g + ".jsonl")
            p = folder / (g + ".npz")
            if f.exists() and p.exists():
                data = [json.loads(s) for s in f.read_text().splitlines()]
            else:
                data = []
                traces = []
                for case in plan["cases"]:
                    if case["group"] != g:
                        continue
                    k = case["pair"]
                    for s in [-1, 1]:
                        z = signed(case, s)
                        x = np.asarray(case["x"][0])
                        seed = case["seeds"][0]
                        row, d = rig.run_long(
                            z, x, seed, probe, opt.turns, steady, keep=k == 0
                        )
                        row.update(group=g, pair=k, sign=s)
                        data.append(row)
                        traces.append(tuple(d[field] for field in fields))
                        if k == 0:
                            np.savez_compressed(folder / f"{g}_{s:+d}.npz", **d)
                            baseline = Short(net)
                            try:
                                _, standard = baseline.run_scored(probe, z, x, seed)
                            finally:
                                baseline.close()
                            assert np.array_equal(
                                standard["qpos"][:2641], d["qpos"][:2641]
                            )
                            assert np.array_equal(
                                standard["commands"][:1320], d["commands"][:1320]
                            )
                    assert data[-1]["initial_frame"] == data[-2]["initial_frame"]
                    if k % 8 == 0:
                        print(g, k, round(time.monotonic() - tic), flush=True)
                np.savez_compressed(
                    p, **dict(zip(fields, zip(*traces, strict=True), strict=True))
                )
                f.write_text(
                    "".join(json.dumps(x, allow_nan=False) + "\n" for x in data)
                )
            raw = dict(np.load(p))
            for i, r in enumerate(data):
                u, mem, m = replay(
                    net, probe, opt.turns, *[raw[t][i] for t in fields], steady
                )
                assert (
                    mem == r["early"]
                    and m == r["memory_out"]
                    and digest(u) == r["command_hash"]
                )
            rows.extend(data)
            stats = perf(rows, opt.turns)
            dump(folder / "metrics.json", stats)
            print(g, stats[g], flush=True)
    finally:
        rig.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=2870334)
    ap.add_argument("--pairs", type=int, default=0)
    ap.add_argument("--turns", type=int, default=20)
    ap.add_argument("--folder", type=Path, default=DST)
    ap.add_argument("--steady", type=Path)
    run(ap.parse_args())
