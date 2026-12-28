"""Counterbalanced pens from the desk, two independent sets of 16 spiral axes."""

import argparse
import atexit
import json
import os
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import mujoco as mj
import numpy as np
from desk_landing import logged_score
from desk_trial import ACTOR, OFFSET, PRIOR, WEIGHTS
from glove_mixed import N
from glove_mixed_load import identify
from hand import ROOT
from hand_audit import initialize
from hand_stack import Mission
from pass_judge import audit_turn, evaluate
from pass_skill import Handoff
from pass_variation import VariedRoutes, perturbations
from pen_judge import digest
from pen_protocol import checksum, dump
from pick_check import cases
from pick_device import Audit, Device
from pick_episode import execute, score
from pick_place import HandoverSolver
from pick_slide import slide
from pick_world import build
from spiral_drive import equipped, estimate, mechanism
from spiral_spin import MAIN, OUT, tag

SENSE = ROOT / "models/turn_sense.npz"
SEED = 61229111
MODES = (*MAIN, "dryfit")
CHECK = ("q", "v", "depth", "hits", "support", "tau", "force")


def units(case):
    u = case["pair"] % N
    return [u, (u + 9) % N]


def manifest(seed, pairs):
    scene = cases(seed, {"opposite": pairs, "mixed": pairs})
    return {
        "seed": seed,
        "cases": scene,
        "grip_seed": seed + 1,
        "modes": list(MODES),
        "units": [units(c) for c in scene],
        "delta": perturbations(seed + 1, scene),
        "numpy": np.__version__,
        "mujoco": mj.__version__,
        "egl": os.environ.get("__EGL_VENDOR_LIBRARY_FILENAMES", "default"),
        "models": {f.name: checksum(f) for f in (WEIGHTS, PRIOR, ACTOR, SENSE)},
        "plant": [identify(mechanism(i)) for i in range(N)],
        "fit": [identify(estimate(i, "calibrated")) for i in range(N)],
        "scripts": {
            k: checksum(ROOT / "scripts" / (k + ".py"))
            for k in (
                "spiral_desk",
                "spiral_drive",
                "pick_episode",
                "pick_device",
                "pick_world",
                "pass_skill",
                "pass_path",
                "pass_judge",
                "pass_variation",
                "pick_eye",
                "desk_landing",
                "hand_stack",
                "pick_reach",
                "pick_place",
                "pick_shape",
            )
        },
    }


@lru_cache(maxsize=1)
def rig():
    io = Device()
    atexit.register(io.close)
    m = io.model
    right, left = m.actuator_trnid[:44, 0].reshape(2, 22)
    for data in (m.jnt_range, m.dof_damping):
        assert np.array_equal(data[right], data[left])
    return (io, *(dict(np.load(p)) for p in (WEIGHTS, ACTOR, SENSE)))


def audit_fingerprint(record):
    return {k: digest(np.asarray(getattr(record, k))) for k in CHECK}


def trial(task):
    folder, i, case, delta, mode = task
    label = tag(case, case["sign"], mode)
    path = folder / (label + ".json")
    tape = path.with_suffix(".npz")
    if path.exists() and tape.exists():
        row = json.loads(path.read_text())
    else:
        io, net, actor, observer = rig()
        m = io.model
        ik = HandoverSolver(m, prior=PRIOR)
        skill = Handoff(
            VariedRoutes(m, delta),
            actor,
            ik,
            policy="adaptive",
            observer=observer,
            stop=True,
        )
        # Prepare once. The callback starts before the first physics step,
        # after generation of the free initial state and its static forward pass.
        keep = case["pair"] == 0
        io.start(case, raw=keep)
        with equipped(m, io.d, mode, units(case), case["noise"]) as gloves:
            run = execute(
                io,
                ik,
                net,
                Mission(),
                nudge=slide,
                offset=OFFSET,
                on_held=skill,
                guidance="predict",
            )
        io.verify()
        assert all(g.n == 2 * io.tick for g in gloves)
        row = score(io, run)
        row.update(case=case, mode=mode, units=units(case), id=i, binary=False)
        evaluate(io, row)
        row["landing"] = logged_score(row, io.audit)
        row["hashes"] = audit_fingerprint(io.audit)
        row["steps"] = 2 * io.tick
        tau = np.asarray(io.audit.tau)
        row["hand_Nm2s"] = float(0.001 * np.sum(tau**2))
        row["contact_sha256"] = digest(np.asarray(io.audit.hits))
        row["first_image"] = digest(io.audit.rgb[0]) if keep and io.audit.rgb else None
        if keep:
            np.savez(tape, **io.audit.data())
        else:
            np.savez_compressed(tape, u=np.asarray(io.audit.u))
        row["tape"] = checksum(tape)
        temp = path.with_suffix(".partial")
        dump(temp, row)
        temp.replace(path)
    return (
        label,
        row["elapsed_ms"],
        int(row["acquired"]),
        int(row["transferred"]),
        int(row["success"]),
        int(row["confirmed_success"]),
        row["reason"],
    )


@lru_cache(maxsize=1)
def world():
    model = build(visual=True)
    return (
        model,
        mj.MjData(model),
        (model.actuator_gainprm.copy(), model.actuator_biasprm.copy()),
    )


def verify(task):
    folder, i, c, _delta, mode = task
    label = tag(c, c["sign"], mode)
    path = folder / (label + ".json")
    row = json.loads(path.read_text())
    assert (
        row["case"] == c
        and row["id"] == i
        and row["mode"] == mode
        and row["units"] == units(c)
    )
    tape = path.with_suffix(".npz")
    assert checksum(tape) == row["tape"]
    with np.load(tape) as src:
        controls = src["u"]
    m, d, base = world()
    initialize(m, d, c, base)
    record = Audit(m)
    record.start(d)
    assert (
        len(controls) * 2 == row["steps"]
        and not m.neq
        and not m.nmocap
        and np.array_equal(m.opt.gravity, [0.0, 0.0, -9.81])
    )
    # The stock replay has no passive callback at all.
    kit = (
        nullcontext() if mode == "stock" else equipped(m, d, mode, units(c), c["noise"])
    )
    with kit:
        for u in controls:
            d.ctrl[:] = u
            mj.mj_step(m, d)
            dep, _ = record.collect_contacts(m, d)
            mj.mj_step(m, d)
            record.after(m, d, -1.0, dep)
    assert not (
        any(w.number for w in d.warning) or d.xfrc_applied.any() or d.qfrc_applied.any()
    )
    assert audit_fingerprint(record) == row["hashes"]
    assert logged_score(row, record) == row["landing"]
    events = [e for e in row["events"] if e["state"] == "spin"]
    for event, original in zip(events, row["spin"], strict=True):
        a = audit_turn(SimpleNamespace(model=m, audit=record), event, c["z"])
        assert a == {k: v for k, v in original.items() if k != "prefix_safe"}
    return label, row["steps"], len(events)


def main(o):
    plan = manifest(o.seed, o.pairs)
    path = o.out / "protocol.json"
    folder = o.out / "trials"
    folder.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if json.loads(path.read_text()) != plan:
            raise ValueError("Different test plan")
    else:
        dump(path, plan)
    jobs = [
        (folder, i, c, plan["delta"][i // 2], mode)
        for i, c in enumerate(plan["cases"])
        for mode in MODES
    ]
    print(len(jobs), checksum(path), flush=True)
    if o.plan:
        return
    verified = []
    t = monotonic()
    with ProcessPoolExecutor(o.jobs, mp_context=get_context("spawn")) as pool:
        for j, item in enumerate(pool.map(verify if o.verify else trial, jobs), 1):
            if o.verify:
                verified.append(item)
            print(j, *item, round(monotonic() - t, 1), flush=True)
    if o.verify:
        dump(o.out / "replayed.json", verified)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pairs", type=int, default=N)
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--out", type=Path, default=OUT / "desk")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--plan", action="store_true")
    main(p.parse_args())
