"""One-piece 191 test object. Fixed wrist, full contact, single unassisted hold."""

import argparse
import json
from dataclasses import asdict, replace
from functools import lru_cache
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
from time import monotonic

import mujoco as mj
import numpy as np
from demo import check_commands
from glove_accuracy import reference_model
from glove_contact import CUT, rotation_error
from glove_control import Glove
from glove_cross import digest
from glove_cycles import block
from glove_mixed import N, controller, mixed_hand
from glove_mixed_load import identify
from glove_model import write_json
from glove_phase import Sequence
from glove_prop191 import PROFILE
from glove_reopen import conditions
from glove_reserve import collect
from glove_rig import SHAPES
from hand import ROOT
from spin import SPEED

OUT = ROOT / "outputs/glove/prop191"
SEED = 93356142
WEIGHTS = (180, 450, 1000, 3000)
METHODS = ("stock", "matched", "transfer", "stock_cut", "spring_cut")
LIFT = Sequence.support_ms


@lru_cache(maxsize=N)
def device(unit):
    return mixed_hand(unit), controller(unit, "chosen")


def settings(spec, method):
    plain = method in ("stock", "stock_cut")
    percent = 50 if method in ("stock", "matched") else 0
    power = "sudden" if method.endswith("_cut") else "powered"
    c = conditions(spec, power, 100, False)
    return replace(
        c,
        spring=1.0,
        scatter=0.0,
        viscous=0.0,
        thumb=1.0,
        ratios=None,
        springs=not plain,
        system="stock" if plain else "spiral",
        end_stops=False,
    ), percent


def components(unit, plain):
    if plain:
        return None, None
    prop, fit = device(unit)
    return fit, Glove(prop, viscous=1.0)


def signature(path):
    return sha256(path.read_bytes()).hexdigest()


def motion(q, origin):
    ref = q[origin, 22:]
    a = q[origin:, 22:]
    return (
        np.linalg.norm(a[:, :3] - ref[:3], axis=1) * 1000,
        rotation_error(a[:, 3:], ref[3:]),
    )


def diagnostic(c, meta, r, archive):
    q, tau = r["q"], r["tau"]
    b = int(r["stop"])
    assert b == CUT + 30000
    # No lucky choice of reference pose during slip. Use the first
    # unsupported instant following withdrawal of the two bearing surfaces.
    contacts = r["contacts"]
    free = np.flatnonzero(contacts[LIFT:CUT, 6] <= 0.01)
    at = int(LIFT + free[0]) if len(free) else LIFT
    w = slice(at, b)
    drift, angle = motion(q[: b + 1], at)
    external = contacts[w, 6]
    hand_force = contacts[w, :6].sum(1)
    pose = (drift <= 10) & (angle <= 10)
    breach = np.flatnonzero(~pose)
    captured = bool(
        len(free)
        and external.max() <= 0.01
        and hand_force.min() > 1.0
        and drift.max() < 35.0
    )
    speed = float(np.max(abs(r["vel"][:b]) / SPEED))
    worst = float(np.maximum(contacts[w, 9], contacts[w, 10]).max())
    n = CUT if c.off else b
    m = reference_model(True)[0]
    names = [m.joint(i).name for i in range(22)]
    illegal = check_commands(names, r["command"][:n], q[: n + 1])
    valid = speed <= 1.0 and worst < 1.3 and not illegal
    active = slice(CUT + 1500, b)
    clipped = np.abs(tau[CUT:b]) >= r["limit"] - 1e-6
    # Matched durations, no early termination on any drop or power loss.
    x = {
        "release_ms": at if len(free) else None,
        "lift_mm": float(drift.max()),
        "lift_deg": float(angle.max()),
        "first_over_ms": int(breach[0]) if len(breach) else None,
        "grip_10s_deg": float(angle[CUT + 10000 - at]),
        "grip_30s_deg": float(angle[-1]),
        "pre_cut_deg": float(angle[CUT - at]),
        "pre_cut_mm": float(drift[CUT - at]),
        "floor_or_stage_ms": int(np.count_nonzero(external > 0.01)),
        "support_after_lift_N": float(external.max()),
        "supported_N": float(hand_force.min()),
        "held": captured,
        "pose": bool(captured and pose.all()),
        "legal_motion": valid,
        "hold_command_violations": illegal,
        "depth_mm": worst,
        "speed_ratio": speed,
        "static_axis_Nm2": (tau[active] ** 2).mean(0).tolist(),
        "hold_positive_J": float(
            np.maximum(0, tau[CUT:b] * np.diff(q[CUT : b + 1, :22], axis=0)).sum()
        ),
        "peak_hold_Nm": float(np.max(abs(tau[CUT:b]))),
        "saturated_ms": int(clipped.any(axis=1).sum()),
        "saturated_axis_ms": clipped.sum(axis=0).tolist(),
        "hand_normal_N": contacts[active, :6].mean(0).tolist(),
        "hold_state_sha256": digest(q[: b + 1]),
        "hold_tau_sha256": digest(tau[:b]),
        "peak_preload_Nm": float(abs(r["passive"][CUT:b]).max()),
        "trace": [
            [
                i,
                float(drift[CUT + i - at]),
                float(angle[CUT + i - at]),
                float((tau[CUT + i : CUT + i + 1000] ** 2).sum(1).mean())
                if i < 30000
                else None,
            ]
            for i in range(0, 30001, 1000)
        ],
    }
    assert meta["external"] == 0 and meta["actuator_replay_error_Nm"] < 1e-10
    if c.off:
        assert not np.any(tau[CUT:b])
    if archive is not None:
        np.savez(
            archive,
            **{
                k: r[k]
                for k in (
                    "q",
                    "tau",
                    "vel",
                    "passive",
                    "feed",
                    "command",
                    "authority",
                    "contacts",
                    "ref",
                    "stop",
                    "limit",
                )
            },
        )
        x["archive_sha256"] = signature(archive)
    return x


def jobs(n, seed, references=True):
    for unit, c in block("cylinder", n, seed):
        for shape, grams, modes in [
            *((PROFILE, g, METHODS) for g in WEIGHTS),
            *((s, 180, ("stock", "transfer")) for s in SHAPES if references),
        ]:
            for method in modes:
                item = replace(c, shape=shape, mass=grams * 0.001, radius=24.0)
                config, reserve = settings(item, method)
                name = f"{shape}_{grams:04}_{unit:02}_{method}"
                yield name, unit, grams, method, config, reserve


def run(job):
    folder, record, (key, unit, grams, method, c, percent) = job
    path = folder / (key + ".json")
    archive = path.with_suffix(".npz") if unit < record else None
    if path.exists() and (archive is None or archive.is_file()):
        row = json.loads(path.read_text())
        if row["test"] != asdict(c):
            raise ValueError("Saved experiment has different conditions")
    else:
        plain = c.system == "stock"
        fit, physical = components(unit, plain)
        row = collect(
            c,
            "stock" if plain else "fitted",
            percent,
            clearance=None if c.off else True,
            diagnose=lambda spec, meta, record: diagnostic(spec, meta, record, archive),
            reference_law=fit,
            test_spring=physical,
        )
        assert np.isclose(
            sum(row["static_axis_Nm2"]), row["static_cost_Nm2"], atol=1e-12, rtol=0
        )
        row.update(
            key=key,
            unit=unit,
            grams=grams,
            method=method,
            shape=c.shape,
            mechanism=None if plain else identify(device(unit)[0]),
            calibration=identify(fit),
            success=bool(row["pose"] and row["legal_motion"]),
        )
        temp = path.with_suffix(".partial")
        write_json(temp, row)
        temp.replace(path)
    return key, row["held"], row["success"], row["lift_deg"], row["static_cost_Nm2"]


def protocol(n=N, seed=SEED, references=True):
    return {
        "hands": n,
        "seed": seed,
        "references": references,
        "numpy": np.__version__,
        "mujoco": mj.__version__,
        "implementations": {
            name: signature(ROOT / "scripts" / ("glove_" + name + ".py"))
            for name in (
                "prop191",
                "hold191",
                "rig",
                "contact",
                "cycles",
                "phase",
                "support",
                "reserve",
                "mixed",
                "servo",
                "reopen",
                "control",
                "bench",
                "accuracy",
            )
        },
        "plants": [identify(device(i)[0]) for i in range(n)],
        "controllers": [identify(device(i)[1]) for i in range(n)],
        "cases": [key for key, *_ in jobs(n, seed, references)],
    }


def main(o):
    if not 1 <= o.units <= N or not 0 <= o.record <= o.units:
        raise ValueError("Invalid hand count")
    plan = protocol(o.units, o.seed, not o.no_reference)
    path = o.out / "protocol.json"
    if path.exists() and json.loads(path.read_text()) != plan:
        raise ValueError("Changed experiment, choose a new folder")
    write_json(path, plan)
    folder = o.out / "trials"
    folder.mkdir(exist_ok=True)
    tasks = [
        (folder, o.record, job) for job in jobs(o.units, o.seed, not o.no_reference)
    ]
    print(len(tasks), "episodes", signature(path), flush=True)
    if o.plan:
        return
    now = monotonic()
    with get_context("spawn").Pool(o.jobs) as pool:
        for i, result in enumerate(pool.imap_unordered(run, tasks), 1):
            print(i, *result, round(monotonic() - now, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--units", type=int, default=N)
    p.add_argument("--record", type=int, default=1)
    p.add_argument("--out", type=Path, default=OUT / "hold")
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--no-reference", action="store_true")
    p.add_argument("--plan", action="store_true")
    main(p.parse_args())
