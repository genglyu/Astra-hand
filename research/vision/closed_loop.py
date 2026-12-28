"""Fresh, paired RGB-in-the-loop fixed wrist experiments.

Only this simulator integrates dynamics and renders images. Every policy call
receives encoder angles with noise and the gated image fit. Physical labels
are scored separately, after each round. A run always executes all three
rounds, so the first sensor approval can be replayed without outcome feedback.
"""

import argparse
import json
import multiprocessing as mp
from pathlib import Path
from time import monotonic

import mujoco as mj
import numpy as np
from hand import axis
from observer import accepted
from optics import AIM, H, Renderer, W
from pass_lab import SLEW
from pass_policy import FRAME, LAG, PROBE, Stream
from pen_bench import signed
from pen_judge import evaluate
from pen_lab import U0, configure, plant
from pen_policy import END
from pen_protocol import cases, checksum
from spin_camera import VIEW, feature
from turn_bank import CAMERA, CLOCK, compress

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / ".cache/vision/closed"
ACTOR = ROOT / "models/desk_spin.npz"
SEED = 38122647
PAIRS = {"opposite": 24, "mixed": 24, "stress": 12}
MODES = ("natural", "one_side", "no_image")


class WristCamera(Renderer):
    """Use the actual colliding surfaces as the grey occluding fingers.

    Renderer.image paints six rings and the separated roll stripes, projects
    using the normal 480x360 camera, and returns only RGB. No segmentation.
    """

    def __init__(self):
        m = self.m = plant(audit=False)
        self.d = mj.MjData(m)
        m.vis.global_.offwidth = W
        m.vis.global_.offheight = H
        m.vis.quality.offsamples = 2
        m.vis.headlight.ambient[:] = 0.54
        m.vis.headlight.diffuse[:] = 0.54
        m.vis.headlight.specular[:] = 0.18
        m.geom_rgba[:, :3] = 0.55
        m.geom("barrel").rgba[:] = [0.18, 0.18, 0.18, 1.0]
        self.opt = mj.MjvOption()
        self.opt.geomgroup[:] = [1, 0, 0, 1, 0, 0]
        self.opt.sitegroup[:] = 0
        self.cam = mj.MjvCamera()
        self.cam.lookat[:] = AIM
        self.render = mj.Renderer(m, height=H, width=W)

    def measure(self, q, mode, t):
        if mode == "no_image":
            return np.full((2, 2), np.nan), False
        rgb, _ = self.image(q, VIEW, dense=True)
        blocked = mode == "one_side" and 20 <= t < 2640 and (t - 20) % 480 < 200
        if blocked:
            rgb[:, : W // 2] = 95
        ends = feature(rgb)
        if ends is None:
            return np.full((2, 2), np.nan), blocked
        return accepted(ends.ravel()).reshape(2, 2), blocked


def one_round(m, d, camera, actor, state, mode):
    """d and state persist across uninterrupted rounds. No label-dependent exits."""
    fresh = state["memory"] is None
    skip = 0 if fresh else PROBE
    ctrl = Stream(actor, state["memory"])
    request = np.empty((END, 22))
    readings = np.empty((len(CLOCK), 22))
    positions = np.empty((END + 1, 29))
    speeds = np.empty((END, 28))
    audit = np.empty((END, m.nsensordata))
    probe = np.empty((PROBE, 58 + m.nsensordata))
    n_masked = n_read = 0
    for ms in range(skip, PROBE + END):
        t = ms - PROBE
        if ms % FRAME == LAG:
            state["pending"] = camera.measure(d.qpos, mode, t)
        if ms % FRAME == 0:
            ends, hidden = state["pending"]
            ctrl.image(ms - LAG, ms, ends)
            n_masked += int(hidden)
            n_read += int(hidden and np.isfinite(ends).all())
        q = d.qpos[:22] + state["bias"] + state["rng"].normal(0, 0.00036, 22)
        action = ctrl.update(ms, q)
        if t < 0:
            goal = U0
        else:
            goal = action
            request[t] = goal
            if t == 0:
                positions[0] = d.qpos
            if t % 20 == 0:
                readings[t // 20] = q
        last = state["last"]
        state["last"] = np.clip(goal, last - SLEW, last + SLEW)
        d.ctrl[:] = state["last"]
        mj.mj_step(m, d, nstep=2)
        if t < 0:
            probe[ms] = np.concatenate([[d.time], d.qpos, d.qvel, d.sensordata])
        else:
            positions[t + 1] = d.qpos
            speeds[t] = d.qvel
            audit[t] = d.sensordata
    state["memory"] = ctrl.estimate.copy()
    assert np.array_equal(request[1::2], request[::2])
    # No values below this line flow into the physical controller.
    record = {
        "qpos": positions,
        "qvel": speeds,
        "commands": request[::2],
        "audit": audit,
    }
    if fresh:
        record.update(start=state["start"], approach=probe)
    row = evaluate(record, state["z"])
    if not fresh:
        # A new round starts at ongoing contact, not a new external placement.
        reasons = [r for r in row["reasons"] if r != "overlap_at_start"]
        if (audit[:240, 1] > 0.005).mean() <= 0.90:
            reasons.append("unsupported_restart")
        row.update(success=not reasons, reasons=reasons)
    points = np.stack([ctrl.frames[int(PROBE + t)] for t in CAMERA])
    past = request[np.maximum(CLOCK - 4, 0)].copy()
    past[0] = readings[0]
    output = compress(
        readings[None],
        past[None],
        points[None],
        np.stack([ctrl.start, ctrl.estimate])[None],
        [not fresh],
        positions[None, :, 22:25] * 1e3,
        axis(positions[None, :, 25:29]),
        audit[None, :, 1],
        -audit[None, :, 0] * 1e3,
        passed=np.array([row["success"]]),
    )
    keep = (
        "success",
        "reasons",
        "slip",
        "peak_depth_mm",
        "peak_speed_ratio",
        "command_violations",
    )
    item = {k: row[k] for k in keep}
    item.update(
        masked=n_masked,
        accepted_masked=n_read,
        accepted=int(np.isfinite(points).all((-1, -2)).sum()),
        before=ctrl.start.tolist(),
        after=ctrl.estimate.tolist(),
    )
    return item, output


def episode(m, d, camera, actor, case, sign, mode):
    z = signed(case, sign)
    x = np.array(case["x"][0])
    rng = np.random.default_rng(case["seeds"][0])
    configure(m, *z, d=d)
    mj.mj_resetData(m, d)
    d.qpos[:] = x[1:30]
    d.qvel[:] = x[30:58]
    state = {
        "start": x,
        "z": z,
        "bias": rng.normal(0, 0.00022, 22),
        "rng": rng,
        "last": U0.copy(),
        "memory": None,
        # The first photograph precedes release while the pen is still being placed.
        "pending": camera.measure(d.qpos, mode, -100),
    }
    parts = [one_round(m, d, camera, actor, state, mode) for _ in range(3)]
    assert abs(d.time - (PROBE + 3 * END) / 1000) < 1e-8
    assert not any(w.number for w in d.warning)
    assert not np.any(d.qfrc_applied) and not np.any(d.xfrc_applied)
    rows, data = zip(*parts, strict=True)
    for j, row in enumerate(rows):
        if j:
            assert row["before"] == rows[j - 1]["after"]
        good = (
            row["peak_speed_ratio"] <= 1.0
            and row["peak_depth_mm"] < 1.3
            and not row["command_violations"]
            and not row["slip"]
            and "overlap_at_start" not in row["reasons"]
        )
        row["prefix_safe"] = bool(good and (j == 0 or rows[j - 1]["prefix_safe"]))
        row["qualified"] = bool(row["success"] and row["prefix_safe"])
    meta = {
        "group": case["group"],
        "pair": case["pair"],
        "sign": sign,
        "z": z,
        "mode": mode,
        "rows": rows,
    }
    return meta, {k: np.concatenate([a[k] for a in data]) for k in data[0]}


def run(part):
    out, items = part
    m = plant()
    m.opt.timestep = 0.0005
    d = mj.MjData(m)
    actor = dict(np.load(ACTOR))
    camera = WristCamera()
    tic = monotonic()
    try:
        for i, (index, c, sign, mode) in enumerate(items):
            file = out / f"{index:04d}.npz"
            if file.exists():
                continue
            meta, data = episode(m, d, camera, actor, c, sign, mode)
            tmp = file.with_suffix(".partial.npz")
            np.savez_compressed(tmp, meta=json.dumps(meta, allow_nan=False), **data)
            tmp.replace(file)
            if (i + 1) % 6 == 0 or i + 1 == len(items):
                print(index, i + 1, len(items), round(monotonic() - tic, 1), flush=True)
    finally:
        camera.close()


def main(jobs):
    manifest = {
        "seed": SEED,
        "groups": PAIRS,
        "modes": MODES,
        "actor": checksum(ACTOR),
        "script": checksum(Path(__file__)),
        "mujoco": mj.__version__,
        "numpy": np.__version__,
        "cases": cases(SEED, PAIRS),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = OUT / "protocol.json"
    content = json.dumps(manifest, indent=2, allow_nan=False) + "\n"
    if protocol.exists() and protocol.read_text() != content:
        raise ValueError("Existing active experiment has a different protocol")
    protocol.write_text(content)
    work = [
        (case, sign, name)
        for case in manifest["cases"]
        for sign in (-1, 1)
        for name in MODES
    ]
    items = [(i, *w) for i, w in enumerate(work)]
    if jobs == 1:
        run((OUT, items))
    else:
        with mp.get_context("spawn").Pool(jobs) as pool:
            pool.map(run, [(OUT, items[k::jobs]) for k in range(jobs)])
    with (OUT / "results.jsonl").open("w") as stream:
        for i, c, sign, mode in items:
            with np.load(OUT / f"{i:04d}.npz") as z:
                row = json.loads(str(z["meta"]))
                assert row["group"] == c["group"] and row["pair"] == c["pair"]
                assert row["sign"] == sign and row["mode"] == mode
                assert len(row["rows"]) == len(z["q"]) == 3
                stream.write(str(z["meta"]) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, choices=(1, 2, 3, 4), default=2)
    main(ap.parse_args().jobs)
