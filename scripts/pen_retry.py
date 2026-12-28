"""Three attempts in one continuous ten-second simulation, starting from a single placement."""

import argparse
import json
import time
from pathlib import Path

import mujoco as mj
import numpy as np
from hand import ROOT
from pen_again import AGAIN_ENC, AGAIN_FRAMES, Again, replay
from pen_balance import SPAN, early
from pen_bench import signed
from pen_judge import digest, evaluate
from pen_lab import BASE, U0, configure, plant
from pen_policy import END, GATES, SETTLE, read_camera
from pen_protocol import checksum, dump, protocol
from pen_runtime import replay as replay_initial
from pen_short import BAL, EDGE, Short

RESTART = ROOT / "models/pen_resume.npz"
OUT = BASE / "retry"
GROUPS = {"opposite": 48, "mixed": 48, "stress": 24}
MODES = ("carry", "forget")
KEYS = ("early_pixels", "early_encoders", "pixels", "encoders", "extra_p", "extra_q")


def new_attempt(rig, resume, z, previous, latest, noise, keep=False):
    # This is the same mjData at the very last step of the preceding brake.
    # The environment does not read out a new object or set any state.
    d, m = rig.d, rig.m
    q = np.empty((END + 1, 29))
    q[0] = d.qpos
    v = np.empty((END, 28))
    r = np.empty((END, 26))
    t = i = j = 0
    _, contact = rig.contacts()
    agent = Again(rig.net, resume, previous)
    u = []
    images = []
    for gate in GATES:
        assert t == gate
        while i < len(AGAIN_FRAMES) and AGAIN_FRAMES[i] + 20 <= t:
            k = AGAIN_FRAMES[i]
            frame = (
                rig.render(latest, len(latest) - 1 + k, "rgb")
                if k < 0
                else rig.render(q, k, "rgb")
            )
            agent.points[k] = read_camera(frame)
            if keep:
                images.append(frame)
            i += 1
        while j < len(AGAIN_ENC) and AGAIN_ENC[j] <= t:
            k = AGAIN_ENC[j]
            agent.joints[k] = q[k, :22] + noise[j]
            j += 1
        block = agent.step(t)
        u.append(block)
        for ctrl in block:
            d.ctrl[:] = ctrl
            for _ in range(2):
                mj.mj_step(m, d)
                t += 1
                q[t] = d.qpos
                v[t - 1] = d.qvel
                r[t - 1] = d.sensordata
    assert t == END and i == len(AGAIN_FRAMES) and j == len(AGAIN_ENC)
    cmd = np.vstack(u)
    data = {
        "qpos": q,
        "qvel": v,
        "commands": cmd,
        "audit": r,
        "pixels": np.stack(list(agent.points.values())),
        "encoders": np.stack(list(agent.joints.values())),
    }
    if keep:
        data["rgb"] = np.stack(images)
    row = evaluate(data, z)
    # 'overlap_at_start' rejects intersecting *external placements*. This
    # boundary is an ongoing contact. The penetration and velocity bounds
    # throughout the preceding and new segments still apply without gaps.
    reasons = [s for s in row["reasons"] if s != "overlap_at_start"]
    support = float(np.mean(r[:SETTLE, 1] > 0.005))
    if support <= 0.90 or not contact:
        reasons.append("unsupported_restart")
    row.update(
        reasons=reasons,
        success=not reasons,
        five=not any(
            s
            for s in reasons
            if s
            not in (
                "radius_stop",
                "speed_stop",
                "penetration_stop",
                "angle_span",
                "com_span",
                "stop_support",
                "final_angle",
            )
        ),
        restart_support=support,
        actions_sha256=digest(cmd),
        memory_in=previous,
    )
    # Number of valid consecutive rotations up to the first violation.
    if any(
        s.endswith("_catch") or s in ("command", "unsupported_restart") for s in reasons
    ):
        row["turns"] = 0
    else:
        row["turns"] = next(
            (
                k - 1
                for k in range(1, 6)
                if any(s.endswith("turn" + str(k)) for s in reasons)
            ),
            5,
        )
    assert row["five"] == (row["turns"] == 5)
    return row, data


def take(rig, resume, probe, z, x, seed, mode, keep):
    row, data = rig.run_scored(probe, z, x, seed, frames=keep)
    prior = row["memory_out"] if mode == "carry" else None
    rng = np.random.default_rng(seed)
    bias = rng.normal(0, 0.00025, 22)
    noise = bias + np.random.default_rng(seed + 91).normal(
        0, 0.00045, (2, len(AGAIN_ENC), 22)
    )
    assert row["mode"] == "early"
    rows = [row]
    parts = [data]
    for k in range(2):
        score, segment = new_attempt(
            rig, resume, z, prior, parts[-1]["qpos"], noise[k], keep
        )
        assert np.array_equal(parts[-1]["qpos"][-1], segment["qpos"][0])
        rows.append(score)
        parts.append(segment)
    assert abs(rig.d.time - 0.001 * (SPAN + 3 * END)) < 1.0e-8
    assert not (
        any(w.number for w in rig.d.warning)
        or np.any(rig.d.qfrc_applied)
        or np.any(rig.d.xfrc_applied)
    )
    safe = True
    for r in rows:
        safe = bool(
            safe
            and r["peak_depth_mm"] < 1.3
            and r["peak_speed_ratio"] <= 1.0
            and r["command_violations"] == 0
            and not r["slip"]
            and "overlap_at_start" not in r["reasons"]
        )
        r["admissible"] = safe
        r["qualified"] = bool(safe and r["success"])
    trace = {k: data[k] for k in KEYS[:4]}
    trace.update(
        extra_p=np.stack([s["pixels"] for s in parts[1:]]),
        extra_q=np.stack([s["encoders"] for s in parts[1:]]),
    )
    if keep:
        trace.update(
            start=x,
            z=z,
            seed=seed,
            early_rgb=data["early_rgb"],
            rgb=data["rgb"],
            extra_rgb=np.stack([s["rgb"] for s in parts[1:]]),
            commands=np.vstack(
                [np.tile(U0, (SPAN // 2, 1)), *[s["commands"] for s in parts]]
            ),
            qpos=np.vstack(
                [x[1:30], data["approach"][:, 1:30], *[s["qpos"][1:] for s in parts]]
            ),
        )
    return {
        "z": z,
        "attempts": rows,
        "mode": mode,
        "seed": seed,
        "previous": prior,
    }, trace


def verify_row(net, resume, probe, row, p):
    a, b, c = row["attempts"]
    guess = early(probe, p["early_pixels"], p["early_encoders"])
    u, mem, _ = replay_initial(net, p["pixels"], p["encoders"], guess, extracted=True)
    assert (
        guess == a["memory_in"]
        and digest(u) == a["actions_sha256"]
        and mem == a["memory_out"]
    )
    if row["mode"] == "forget":
        mem = None
    blocks = [np.tile(U0, (SPAN // 2, 1)), u]
    for j, r in enumerate((b, c)):
        cmd = replay(net, resume, p["extra_p"][j], p["extra_q"][j], mem)
        assert mem == r["memory_in"] and digest(cmd) == r["actions_sha256"]
        blocks.append(cmd)
    return np.vstack(blocks)


def audit(m, d, trace, cmd):
    assert m.nsensordata == 0 and np.array_equal(trace["commands"], cmd)
    configure(m, *trace["z"], d=d)
    mj.mj_resetData(m, d)
    d.qpos[:] = trace["start"][1:30]
    d.qvel[:] = trace["start"][30:]
    q = trace["qpos"]
    k = 0
    for u in cmd:
        d.ctrl[:] = u
        for _ in range(2):
            mj.mj_step(m, d)
            k += 1
            assert np.array_equal(q[k], d.qpos)
    assert k == SPAN + 3 * END
    for raw, px in (
        ("early_rgb", "early_pixels"),
        ("rgb", "pixels"),
        ("extra_rgb", "extra_p"),
    ):
        points = np.stack(
            [read_camera(im) for im in trace[raw].reshape(-1, 360, 480, 3)]
        )
        assert np.array_equal(
            points.reshape(trace[px].shape), trace[px], equal_nan=True
        )


def report(rows):
    s = {}
    for key in ("all", *GROUPS):
        sub = [r for r in rows if key == "all" or r["group"] == key]
        passed = np.array([[a["qualified"] for a in r["attempts"]] for r in sub])
        drop = np.array([[a["slip"] for a in r["attempts"]] for r in sub])
        cum = np.logical_or.accumulate(passed, axis=1)
        s[key] = {
            "count": len(sub),
            "by_attempt": passed.sum(0).tolist(),
            "within": cum.sum(0).tolist(),
            "paired": cum.reshape(-1, 2, 3).all(1).sum(0).tolist(),
            "all_three": int(passed.all(1).sum()),
            "slips": drop.sum(0).tolist(),
            "no_drop_within": np.logical_and(
                cum, ~np.logical_or.accumulate(drop, axis=1)
            )
            .sum(0)
            .tolist(),
        }
    return s


def run(opt):
    plan = protocol(opt.seed, {g: opt.pairs or n for g, n in GROUPS.items()})
    plan.update(
        conditions=list(MODES),
        driver=checksum(Path(__file__)),
        controller=checksum(ROOT / "scripts/pen_again.py"),
        weights={f.stem: checksum(f) for f in (EDGE, BAL, opt.resume)},
        extra="Single continuous 10160 ms trial. Initial close 80 ms. Use only first sampled x and noise seed. Same observation-driven first attempt in both arms. On two successive restarts use its updated scalar memory or clear it. No result or contact is sent to the policy.",
        horizon="No replacement. Each 3360 ms block is scored. Any previous complete slip, command/velocity/depth violation, or overlap at external placement disqualifies subsequent attempts. While restarting, require contact with both fingers at the start and support for >90% of the first 240 ms.",
        restart_timing={
            "images_ms": AGAIN_FRAMES.tolist(),
            "encoders_ms": AGAIN_ENC.tolist(),
        },
    )
    folder = opt.folder
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "protocol.json"
    if path.exists():
        assert json.loads(path.read_text()) == plan
    else:
        dump(path, plan)
    net, probe, controller = [dict(np.load(f)) for f in (EDGE, BAL, opt.resume)]
    rig = Short(net)
    model = plant(full=True, audit=False)
    raw = mj.MjData(model)
    tic = time.monotonic()
    stats = {}
    first = None
    try:
        for mode in MODES:
            dst = folder / mode
            dst.mkdir(exist_ok=True)
            f = dst / "results.jsonl"
            pack = dst / "records.npz"
            if f.exists() and pack.exists():
                rows = [json.loads(x) for x in f.read_text().splitlines()]
            else:
                rows = []
                samples = []
                for case in plan["cases"]:
                    k, g = case["pair"], case["group"]
                    for s in (-1, 1):
                        z = signed(case, s)
                        row, tr = take(
                            rig,
                            controller,
                            probe,
                            z,
                            np.asarray(case["x"][0]),
                            case["seeds"][0],
                            mode,
                            k == 0,
                        )
                        row.update(pair=k, group=g, sign=s)
                        rows.append(row)
                        samples.append(tuple(tr[key] for key in KEYS))
                        if k == 0:
                            np.savez_compressed(dst / f"{g}_{s:+d}.npz", **tr)
                    if k % 8 == 0:
                        print(mode, g, k, round(time.monotonic() - tic), flush=True)
                np.savez_compressed(
                    pack, **dict(zip(KEYS, zip(*samples, strict=True), strict=True))
                )
                f.write_text(
                    "".join(json.dumps(r, allow_nan=False) + "\n" for r in rows)
                )
            traces = dict(np.load(pack))
            reference = [r["attempts"][0]["actions_sha256"] for r in rows]
            if first is None:
                first = reference
            assert reference == first
            for i, r in enumerate(rows):
                cmd = verify_row(
                    net, controller, probe, r, {k: v[i] for k, v in traces.items()}
                )
                if not r["pair"]:
                    sample = dst / f"{r['group']}_{r['sign']:+d}.npz"
                    with np.load(sample) as trace:
                        audit(model, raw, dict(trace), cmd)
            stats[mode] = report(rows)
            stats[mode]["verified_attempts"] = 3 * len(rows)
            stats[mode]["full_sessions"] = len(GROUPS) * 2
            dump(folder / "metrics.json", stats)
            print(mode, stats[mode]["all"], flush=True)
    finally:
        rig.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pairs", type=int, default=0)
    p.add_argument("--folder", type=Path, default=OUT)
    p.add_argument("--resume", type=Path, default=RESTART)
    p.add_argument("--seed", type=int, default=7316368)
    run(p.parse_args())
