"""Two-pair transfer with the same 80 ms probe, retaining the physical camera pose."""

import argparse
import json
import time
from pathlib import Path

import mujoco as mj
import numpy as np
from demo import check_commands
from hand import ROOT, axis
from pen_balance import EXPOSURES, READS, SPAN
from pen_bench import load, signed
from pen_delay import Driver, upper_slot
from pen_dual import command, prior
from pen_judge import Trial, digest, evaluate, joints
from pen_lab import BASE, configure
from pen_live import replay
from pen_pairs import combine, place, save, stats
from pen_policy import ENC_TIMES, END, FRAME_TIMES, GATES, read_camera
from pen_protocol import checksum, dump, protocol
from pen_short import BAL
from spin import FWD, SPEED

MODEL = ROOT / "models/pen_mixed.npz"
DST = BASE / "mix"
MODES = ("index_middle", "alternate", "forget")


def freeze(name):
    net = combine(closed="upper3", follow="upperfollow")
    for prefix, meta in [("", dict(np.load(BAL))), ("up_", load("upperbal"))]:
        for k, v in meta.items():
            if k.startswith("both_") or k == "probe":
                net[prefix + k] = v
    save(net, name)


class Both(Trial):
    def __init__(self, net):
        super().__init__(net)
        self.lower = self.fingers
        self.upper = np.array(
            [
                1
                if "_index_" in self.m.body(i).name
                else 2
                if "_middle_" in self.m.body(i).name
                else 0
                for i in self.m.geom_bodyid
            ],
            dtype=np.uint8,
        )

    def take(self, z, x, seed, memory, save):
        m, d = self.m, self.d
        configure(m, *z, d=d)
        mj.mj_resetData(m, d)
        d.qpos[:] = x[1:30]
        d.qvel[:] = x[30:]
        rng = np.random.default_rng(seed)
        bias = rng.normal(0, 0.00025, 22)
        noise = bias + rng.normal(0, 0.00045, (len(ENC_TIMES), 22))
        e = bias + rng.normal(0, 0.00045, (len(READS), 22))
        e[-1] = noise[0]
        q = np.empty((SPAN + END + 1, 29))
        q[0] = d.qpos
        v = np.empty((len(q) - 1, 28))
        r = np.empty((len(q) - 1, 26))
        t = 0

        def drive(block):
            nonlocal t
            for u in block:
                d.ctrl[:] = u
                for _ in range(2):
                    mj.mj_step(m, d)
                    t += 1
                    q[t] = d.qpos
                    v[t - 1] = d.qvel
                    r[t - 1] = d.sensordata

        initial = q[0, :22] + e[0]
        start = command(self.net, initial)
        self.fingers = self.upper if upper_slot(self.net, initial) else self.lower
        drive(np.tile(start, (SPAN // 2, 1)))
        _, paired = self.contacts()
        frames = np.stack([self.render(q, max(0, t0), "rgb") for t0 in EXPOSURES])
        early_points = np.stack([read_camera(a) for a in frames])
        early_q = q[READS, :22] + e
        use = prior(self.net, early_points, early_q, memory)
        agent = Driver(self.net, use)
        cmd = []
        images = []
        i = j = 0
        for g in GATES:
            assert t == g + SPAN
            while i < len(FRAME_TIMES) and (not i or FRAME_TIMES[i] + 20 <= g):
                ms = FRAME_TIMES[i]
                frame = frames[-1] if not i else self.render(q, SPAN + ms, "rgb")
                if save:
                    images.append(frame)
                agent.image(ms, read_camera(frame))
                i += 1
            while j < len(ENC_TIMES) and ENC_TIMES[j] <= g:
                ms = ENC_TIMES[j]
                agent.joint(ms, q[SPAN + ms, :22] + noise[j])
                j += 1
            block = agent.step(g)
            cmd.append(block)
            drive(block)
        assert (
            t == END + SPAN
            and abs(d.time - 0.001 * t) < 1.0e-8
            and np.isfinite(q).all()
        )
        assert not (
            any(w.number for w in d.warning)
            or np.any(d.xfrc_applied)
            or np.any(d.qfrc_applied)
        )
        assert agent.upper == upper_slot(self.net, initial)
        commands = np.vstack(cmd)
        row = evaluate(
            {
                "qpos": q[SPAN:],
                "qvel": v[SPAN:],
                "audit": r[SPAN:],
                "commands": commands,
            },
            z,
        )
        # Only the external placement must start with zero overlap. A gripped
        # cylinder is already in contact after the scored 80 ms closure.
        reasons = [s for s in row["reasons"] if s != "overlap_at_start"]
        predepth = -r[:SPAN, 0].min() * 1.0e3
        speed = (abs(v[:SPAN, :22]) / SPEED).max()
        initial_depth = -r[0, 0] * 1.0e3
        a = axis(q[: SPAN + 1, 25:])
        violations = check_commands(joints(), np.tile(start, (SPAN, 1)), q[: SPAN + 1])
        if initial_depth >= 1.0e-4:
            reasons.append("overlap_at_start")
        if not paired or np.hypot(a @ FWD, a[:, 1]).min() <= 0.08:
            reasons.append("unstable_close")
        if predepth >= 1.3 or speed > 1 or violations:
            reasons.append("approach_limits")
        full = np.vstack([np.tile(start, (SPAN // 2, 1)), commands])
        row.update(
            reasons=reasons,
            success=not reasons,
            memory_in=use,
            memory_out=agent.agent.next_memory,
            upper=bool(agent.upper),
            held=bool(agent.agent.held),
            previous=memory,
            z=z,
            actions_sha256=digest(full),
            start_hash=digest(start),
            initial_frame=digest(frames[0]),
            peak_depth_mm=float(max(predepth, row["peak_depth_mm"])),
            peak_speed_ratio=float(max(speed, row["peak_speed_ratio"])),
            command_violations=int(violations + row["command_violations"]),
            initial_depth_mm=float(initial_depth),
        )
        stop_errors = (
            "radius_stop",
            "speed_stop",
            "penetration_stop",
            "angle_span",
            "com_span",
            "stop_support",
            "final_angle",
        )
        row["five"] = all(s in stop_errors for s in reasons)
        row["turns"] = (
            5
            if row["five"]
            else 0
            if any(not ("turn" in s or s in stop_errors) for s in reasons)
            else next(
                k - 1
                for k in range(1, 6)
                if any(s.endswith("turn" + str(k)) for s in reasons)
            )
        )
        trace = {
            "early_pixels": early_points,
            "early_encoders": early_q,
            "pixels": np.stack(list(agent.exposures.values())),
            "encoders": np.stack(list(agent.readings.values())),
        }
        if save:
            trace.update(
                qpos=q,
                qvel=v,
                commands=full,
                audit=r,
                start=x,
                z=z,
                seed=seed,
                rgb=np.stack(images),
                early_rgb=frames,
            )
        return row, trace


def bench(opt):
    folder = opt.folder
    folder.mkdir(exist_ok=True, parents=True)
    plan = protocol(opt.seed, {"opposite": opt.pairs, "mixed": opt.pairs})
    plan.update(
        conditions=list(MODES),
        model=checksum(opt.model),
        runner=checksum(Path(__file__)),
        extra="Identical initial poses to the two-slot trials. 80 ms active probe before each attempt. In the forget condition re-estimate afresh instead of keeping history.",
    )
    f = folder / "protocol.json"
    if f.exists():
        assert plan == json.loads(f.read_text())
    else:
        dump(f, plan)
    net = dict(np.load(opt.model))
    rig = Both(net)
    tic = time.monotonic()
    summary = {}
    same = None
    try:
        for mode in MODES:
            dst = folder / mode
            dst.mkdir(exist_ok=True)
            f = dst / "results.jsonl"
            pack = dst / "records.npz"
            if f.exists() and pack.exists():
                rows = [json.loads(t) for t in f.read_text().splitlines()]
            else:
                rows = []
                traces = []
                for c in plan["cases"]:
                    k = c["pair"]
                    for sign in [-1, 1]:
                        previous = None
                        for i in range(3):
                            if mode == "forget":
                                previous = None
                            x, upper = place(c, mode, i)
                            keep = (
                                k == 0 and c["group"] == "opposite" and mode != "forget"
                            )
                            row, d = rig.take(
                                signed(c, sign), x, c["seeds"][i], previous, keep
                            )
                            assert row["upper"] == upper
                            previous = row["memory_out"]
                            row.update(group=c["group"], pair=k, index=i, sign=sign)
                            rows.append(row)
                            traces.append(
                                [
                                    d[field]
                                    for field in (
                                        "early_pixels",
                                        "early_encoders",
                                        "pixels",
                                        "encoders",
                                    )
                                ]
                            )
                            if keep:
                                np.savez_compressed(
                                    dst / f"opposite_{sign:+d}_{i}.npz", **d
                                )
                    if k % 12 == 0:
                        print(
                            mode,
                            c["group"],
                            k,
                            round(time.monotonic() - tic),
                            flush=True,
                        )
                a, b, p, q = zip(*traces, strict=True)
                np.savez_compressed(
                    pack, early_pixels=a, early_encoders=b, pixels=p, encoders=q
                )
                f.write_text(
                    "".join(json.dumps(r, allow_nan=False) + "\n" for r in rows)
                )
            obs = dict(np.load(pack))
            assert len(rows) == opt.pairs * 12
            previous = None
            for j, r in enumerate(rows):
                if not r["index"] or mode == "forget":
                    previous = None
                if j % 6 == 0:
                    assert (
                        rows[j + 3]["initial_frame"] == r["initial_frame"]
                        and rows[j + 3]["start_hash"] == r["start_hash"]
                    )
                assert previous == r["previous"]
                start = command(net, obs["early_encoders"][j, 0])
                mem = prior(
                    net, obs["early_pixels"][j], obs["early_encoders"][j], previous
                )
                assert r["memory_in"] == mem
                u, previous = replay(
                    net, None, "nominal", obs["pixels"][j], obs["encoders"][j], mem
                )
                assert (
                    previous == r["memory_out"]
                    and digest(np.vstack([np.tile(start, (SPAN // 2, 1)), u]))
                    == r["actions_sha256"]
                )
            first = [r["actions_sha256"] for r in rows if not r["index"]]
            if mode == "alternate":
                same = first
            if mode == "forget":
                assert same == first
            summary[mode] = stats(rows)
            summary[mode]["held"] = sum(r["held"] for r in rows)
            summary[mode]["replays"] = len(rows)
            dump(folder / "metrics.json", summary)
            print(mode, summary[mode]["all"], flush=True)
    finally:
        rig.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=35062849)
    p.add_argument("--pairs", type=int, default=48)
    p.add_argument("--model", type=Path, default=MODEL)
    p.add_argument("--folder", type=Path, default=DST)
    p.add_argument("--freeze", action="store_true")
    opt = p.parse_args()
    if opt.freeze:
        freeze(opt.model)
    else:
        bench(opt)
