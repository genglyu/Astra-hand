"""Matched 10.16 s pen trials, with the existing policy and paired ballast signs."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
from time import monotonic

import mujoco as mj
import numpy as np
from glove_balance import FIT
from glove_mixed import N
from glove_mixed_load import identify
from hand import ROOT
from optics import Renderer
from pen_bench import signed
from pen_judge import digest, joints
from pen_lab import inertias, plant
from pen_policy import PERIOD, SETTLE
from pen_protocol import checksum, dump, protocol
from pen_retry import BAL, EDGE, END, RESTART, SPAN, Short, audit, take, verify_row
from spiral_drive import MODES, equipped, estimate, mechanism

OUT = ROOT / "outputs/research/spiral"
SEED = 61229107
GROUPS = {"opposite": 90, "mixed": 90, "stress": 36}
MAIN = ("stock", "direct", "calibrated")
EXTRA = ("coil", "damper", "static", "nominal", "dryfit")
MS = SPAN + END * 3
FINGERS = [0, 5, 9, 13, 17]


def manifest(seed, groups, modes, split):
    plan = protocol(seed, groups)
    plan.update(
        horizon="One placement, 80 ms closure, three consecutive 3360 ms attempts. No reset, pose edit, result feedback or interrupted effort integral. A previous loss or limit violation invalidates later success.",
        conditions=list(modes),
        extra="Additional ablations only on the first 18 pairs in each non-stress group."
        if split
        else "All selected conditions on every case.",
        weights={path.name: checksum(path) for path in (EDGE, BAL, RESTART, FIT)},
        implementations={
            n: checksum(ROOT / "scripts" / (n + ".py"))
            for n in (
                "spiral_drive",
                "spiral_spin",
                "pen_short",
                "pen_retry",
                "pen_judge",
                "pen_lab",
                "pen_balance",
                "pen_again",
                "pen_policy",
                "glove_control",
                "glove_mixed",
                "glove_cross",
                "glove_hysteresis",
                "glove_bench",
                "glove_torsion",
                "optics",
                "spin_camera",
            )
        },
        numpy=np.__version__,
        mujoco=mj.__version__,
        egl=os.environ.get("__EGL_VENDOR_LIBRARY_FILENAMES", "default"),
        joint_command_Hz=500,
        bias_delay_ms=2,
        drive_encoder_quantum_deg=0.02,
        fitted_units={},
    )
    for case in plan["cases"]:
        case["unit"] = unit = case["pair"] % N
        case["x"] = case["x"][:1]
        case["seeds"] = case["seeds"][:1]
        case["pre_ms"] = [SPAN]
        case["modes"] = list(modes)
        if split and case["group"] != "stress" and case["pair"] < N:
            case["modes"].extend(EXTRA)
        if str(unit) not in plan["fitted_units"]:
            plan["fitted_units"][str(unit)] = {
                "plant": identify(mechanism(unit)),
                "stand": identify(estimate(unit, "calibrated")),
            }
    return plan


def tag(case, side, mode):
    return f"{case['group']}_{case['pair']:03}_{side:+d}_{mode}"


def effort(drive, q, start, stop):
    w = slice(start, stop)
    t = drive.tau[w]
    p = drive.passive[w]
    dq = q[start + 1 : stop + 1, :22] - q[start:stop, :22]
    axis = np.square(t).sum(0) * 0.001
    return {
        "effort_Nm2s": float(axis.sum()),
        "by_finger_Nm2s": np.add.reduceat(axis, FINGERS).tolist(),
        "peak_Nm": float(np.max(abs(t))),
        "peak_rms_Nm": float(np.sqrt(axis.max() * 1000 / len(t))),
        "positive_J": float(np.maximum(t * dq, 0.0).sum()),
        "raw_net_J": float((t * dq).sum()),
        "passive_net_J": float((p * dq).sum()),
        "travel_rad": float(np.abs(dq).sum()),
        "saturated_joint_ms": int(drive.clips[w].sum()),
    }


class Rig:
    def __init__(self):
        self.net, self.probe, self.again = [
            dict(np.load(p)) for p in (EDGE, BAL, RESTART)
        ]
        # Compile the cameras and the two inertia reference models before
        # entering the MuJoCo process-local passive callback.
        joints()
        inertias()
        self.live = Short(self.net, rig=Renderer())
        self.rebuild = None

    def run(self, case, sign, mode):
        seed = case["seeds"][0]
        x = np.asarray(case["x"][0])
        z = signed(case, sign)
        unit = case["unit"]
        with equipped(self.live.m, self.live.d, mode, [unit], seed, ticks=MS) as (a,):
            row, trace = take(
                self.live, self.again, self.probe, z, x, seed, "carry", True
            )
        u = verify_row(self.net, self.again, self.probe, row, trace)
        q = trace["qpos"]
        assert np.array_equal(u.repeat(2, axis=0), a.u)
        assert np.array_equal(a.pos, q[:-1, :22]) and np.array_equal(q[0], x[1:30])
        row.update(
            mode=mode,
            group=case["group"],
            pair=case["pair"],
            sign=sign,
            unit=unit,
            state_sha256=digest(q),
            applied_sha256=digest(u),
            ff_sha256=digest(a.ff),
            passive_sha256=digest(a.passive),
            tau_sha256=digest(a.tau),
            drive_error_Nm=a.error,
            session=effort(a, q, 0, MS),
        )
        for k, r in enumerate(row["attempts"]):
            b = SPAN + k * END
            t = b + SETTLE
            end = t + 5 * PERIOD
            r["effort"] = effort(a, q, b, b + END)
            r["spin"] = effort(a, q, t, end)
            r["brake"] = effort(a, q, end, b + END)
            assert abs(r["torque_sq_integral"] - r["effort"]["effort_Nm2s"]) < 1e-9
            assert abs(r["positive_work_J"] - r["effort"]["positive_J"]) < 1e-9
        # The first pair of every stratum is replayed with all visual
        # meshes restored and every MuJoCo audit sensor removed.
        row["full_replay"] = case["pair"] == 0
        if row["full_replay"]:
            if self.rebuild is None:
                m = plant(full=True, audit=False)
                self.rebuild = m, mj.MjData(m)
            m, d = self.rebuild
            with equipped(m, d, mode, [unit], seed, ticks=MS) as (clone,):
                audit(m, d, trace, u)
            assert np.array_equal(a.tau, clone.tau)
            assert np.array_equal(a.passive, clone.passive)
            assert np.array_equal(a.ff, clone.ff)
        for k in ("early_rgb", "rgb", "extra_rgb"):
            if not row["full_replay"]:
                del trace[k]
        trace.update(encoder_500=a.y, bias=a.ff[::2], motor=a.tau, passive=a.passive)
        return row, trace

    def close(self):
        self.live.close()


@lru_cache(maxsize=1)
def worker():
    import atexit

    rig = Rig()
    atexit.register(rig.close)
    return rig


def complete(job):
    folder, case, sign, name = job
    path = folder / tag(case, sign, name)
    stamp = path.with_suffix(".json")
    tape = path.with_suffix(".npz")
    if stamp.exists() and tape.exists():
        r = json.loads(stamp.read_text())
    else:
        r, tape_data = worker().run(case, sign, name)
        np.savez(tape, **tape_data)
        r["trace_sha256"] = checksum(tape)
        dump(path.with_suffix(".partial"), r)
        path.with_suffix(".partial").replace(stamp)
    return (path.name, [int(x["qualified"]) for x in r["attempts"]])


def run(o):
    groups = {k: o.pairs or n for k, n in GROUPS.items()}
    modes = tuple(o.modes.split(","))
    if set(modes) - set(MODES) or len(modes) != len(set(modes)):
        raise ValueError("Specify a unique set of conditions")
    if o.split and set(modes) & set(EXTRA):
        raise ValueError("Do not repeat ablations")
    if o.pairs < 0 or o.jobs < 1:
        raise ValueError("Invalid sample size or process count")
    path = o.out / "protocol.json"
    folder = o.out / "trials"
    folder.mkdir(parents=True, exist_ok=True)
    plan = manifest(o.seed, groups, modes, o.split)
    if path.exists():
        if json.loads(path.read_text()) != plan:
            raise ValueError("Protocol changed, use another directory")
    else:
        dump(path, plan)
    jobs = [
        (folder, c, sign, mode)
        for c in plan["cases"]
        for sign in (-1, 1)
        for mode in c["modes"]
    ]
    print(
        "episodes",
        len(jobs),
        "conditions",
        modes,
        "manifest",
        checksum(path),
        flush=True,
    )
    if o.plan:
        return
    t = monotonic()
    with ProcessPoolExecutor(o.jobs, mp_context=get_context("spawn")) as pool:
        for idx, (label, ok) in enumerate(pool.map(complete, jobs), 1):
            print(idx, label, *ok, round(monotonic() - t, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--out", type=Path, default=OUT / "bench")
    p.add_argument(
        "--pairs", type=int, default=0, help="Override pairs per group for smoke tests"
    )
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--modes", default=",".join(MAIN))
    p.add_argument(
        "--split", action="store_true", help="Also run the pre-selected ablations"
    )
    p.add_argument("--plan", action="store_true")
    run(p.parse_args())
