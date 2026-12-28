"""Rebuild full T800 trials from the initial placement and actuator signals only.

No recorded joint angles or object states are written into the simulation.
Every recorded row has one 1 ms motor packet and two 0.5 ms physical steps.
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np
from hand_stats import records
from pass_judge import audit_turn
from pen_protocol import checksum, dump
from pick_device import Audit
from pick_world import NQ, OUT, build, reset


def initialize(m, d, case, base):
    m.actuator_gainprm[:], m.actuator_biasprm[:] = base
    m.geom("barrel").solref[0] = 0.003
    if case.get("perturb") == "hardware":
        rng = np.random.default_rng(case["noise"])
        rng.normal(0.0, 0.00022, 44)
        f = rng.uniform(0.93, 1.07, 44)
        m.actuator_gainprm[:44, 0] *= f
        m.actuator_biasprm[:44, 1] *= f
        m.geom("barrel").solref[0] = 0.004
    reset(
        m,
        d,
        case["xy"],
        case["yaw"],
        case["z"],
        height=case["height"],
        roll=case["roll"],
    )
    pen = m.body("pen")
    leaf = m.bvh_aabb[m.body_bvhadr[pen.id]]
    np.testing.assert_allclose(
        leaf[:3] + pen.ipos,
        m.geom_aabb[m.geom("barrel").id, :3],
        atol=1.0e-14,
        rtol=0.0,
    )


def compare(actual, reference, name):
    a, b = np.asarray(actual), np.asarray(reference)
    assert a.shape == b.shape, name
    err = float(np.max(np.abs(a - b))) if a.size else 0.0
    if not np.isfinite(err) or err > 1.0e-9:
        raise AssertionError((name, err))
    return err


def replay(m, d, base, row, file):
    c = row["case"]
    initialize(m, d, c, base)
    audit = Audit(m)
    audit.start(d)
    check = {}
    with np.load(file, allow_pickle=False) as src:
        motor = src["u"]
        assert len(motor) == row["elapsed_ms"]
        assert motor.shape[1] == m.nu and np.isfinite(motor).all()
        assert not m.neq and not m.nmocap and m.opt.timestep == 0.0005
        np.testing.assert_array_equal(m.opt.gravity, [0.0, 0.0, -9.81])
        # The only optional auxiliary motors translate the table. Never
        # allow an actuator for the free pen, an attachment or applied force.
        assert m.nq in (NQ + 7, NQ + 9) and m.nu == m.nq - 7
        for j in range(m.nu):
            assert m.actuator_trntype[j] == mj.mjtTrn.mjTRN_JOINT
            assert m.actuator_trnid[j, 0] != m.body_jntadr[m.body("pen").id]
        assert not np.any(d.qfrc_applied) and not np.any(d.xfrc_applied)
        if m.nu > NQ:
            stimulus = np.zeros_like(motor[:, NQ:])
            for start, ms, x, y in c.get("disturbance", ()):
                t = np.clip((np.arange(len(motor)) - start) / ms, 0.0, 1.0)
                stimulus += (t * t * (3.0 - 2 * t))[:, None] * np.array([x, y]) * 0.001
            check["fixture"] = compare(motor[:, NQ:], stimulus, "fixture")
        for u in motor:
            d.ctrl[:] = u
            mj.mj_step(m, d)
            depth, _ = audit.collect_contacts(m, d)
            mj.mj_step(m, d)
            audit.after(m, d, -1.0, depth)
        assert not any(w.number for w in d.warning)
        assert abs(d.time - len(motor) * 0.001) < 1.0e-8
        assert not np.any(d.qfrc_applied) and not np.any(d.xfrc_applied)
        for key in ("q", "v", "depth", "force", "tau", "support", "hits"):
            check[key] = compare(getattr(audit, key), src[key], key)
    spin_count = 0
    if "spin" in row:
        fixture = SimpleNamespace(model=m, audit=audit)
        events = [e for e in row["events"] if e["state"] == "spin"]
        for e, r in zip(events, row["spin"], strict=True):
            observed = audit_turn(fixture, e, c["z"])
            if observed != {k: v for k, v in r.items() if k != "prefix_safe"}:
                raise AssertionError((file, e["t"], "turn metrics differ"))
            spin_count += 1
    return {
        "archive": file.name,
        "sha256": checksum(file),
        "id": row["id"],
        "turns_scored": spin_count,
        "duration_ms": len(motor),
        "max_error": check,
    }


def audit(root):
    protocol = json.loads((root / "protocol.json").read_text())
    moving = any("disturbance" in c for c in protocol["cases"])
    m = build(visual=True, moving=moving)
    d = mj.MjData(m)
    defaults = (m.actuator_gainprm.copy(), m.actuator_biasprm.copy())
    out = []
    for row in records(root):
        c = row["case"]
        name = root / (c["group"] + f"_{c['pair']}_{c['sign']:+d}.npz")
        if not name.exists():
            continue
        result = replay(m, d, defaults, row, name)
        print(
            root.name,
            name.name,
            result["duration_ms"],
            max(result["max_error"].values()),
            flush=True,
        )
        out.append(result)
    assert len(out) > 0
    dump(
        root / "audit.json",
        {
            "version": mj.__version__,
            "n": len(out),
            "protocol_sha256": checksum(root / "protocol.json"),
            "world": checksum(Path(__file__).with_name("pick_world.py")),
            "total_ms": sum(x["duration_ms"] for x in out),
            "gravity": m.opt.gravity.tolist(),
            "timestep": m.opt.timestep,
            "cases": out,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path, nargs="*", default=[OUT / "desk"])
    a = p.parse_args()
    for path in a.folder:
        audit(path)
