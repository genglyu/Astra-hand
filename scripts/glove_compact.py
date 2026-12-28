"""Export a portable projection controller for the nonlinear spiral study."""

import argparse
import shutil
from pathlib import Path

import numpy as np
from glove_accuracy import STEP, Case, calibration, program, reference_model, simulate
from glove_export import REPO, pack_tree, save_package, validate_tree
from glove_hysteresis import Spiral, nominal
from glove_inverse import HandTree
from glove_isolation import OUT
from glove_servo import BALANCED, CAPPED

DEST = REPO / "deploy/spiral_edge"


def export(dest):
    dest.mkdir(parents=True, exist_ok=True)
    m, _ = reference_model(True)
    tables = pack_tree(m)
    err = validate_tree(HandTree(tables), m)
    tab = calibration(True, True)
    del tab["law"]
    tables.update(tab)
    tables["profile"] = "spiral"
    tables.update({"law_" + k: v for k, v in nominal("memory", 1.0).items()})
    np.savez_compressed(dest / "calibration.npz", **tables)
    for name in ("inverse", "runtime", "control", "servo"):
        path = Path(__file__).with_name("glove_" + name + ".py")
        shutil.copyfile(path, dest / path.name)
    manifest = {
        "profile": "spiral",
        "control": "CAPPED",
        "rne_examples": 1024,
        "rne_max_abs_Nm": err,
        "gravity_m_s2": m.opt.gravity.tolist(),
        "period_ms": STEP,
        "joints": [m.joint(i).name for i in range(22)],
        "tests": {},
    }
    inputs, refs = {}, {}
    trials = (
        (
            "extend",
            Case(
                seed=1754632,
                end="edge",
                duration=750,
                scatter=0.1,
                scale=1.1,
                damping=-0.15,
                encoder_ms=14,
                transmit_ms=8,
                estimate_ms=6,
                noise_deg=0.03,
                quantum_deg=0.05,
            ),
        ),
        (
            "reverse",
            Case(
                seed=1754633,
                end="micro",
                duration=230,
                scatter=0.13,
                scale=0.92,
                damping=0.11,
                encoder_ms=4,
                transmit_ms=4,
                estimate_ms=6,
            ),
        ),
    )
    for name, spec, balanced in [
        (name, spec, enabled) for enabled in (False, True) for name, spec in trials
    ]:
        if balanced:
            name += "_balanced"
        _, z = simulate(
            spec, "drive", BALANCED if balanced else CAPPED, damper=1.0, spiral=Spiral()
        )
        q, v, a, _ = program(spec)
        np.testing.assert_array_equal(z["reference"], q)
        i = np.arange(0, len(q) - 1 - spec.transmit_ms, STEP)
        t = np.maximum(i - spec.encoder_ms, 0)
        k = np.minimum(i + spec.estimate_ms + STEP // 2, len(q) - 1)
        inputs.update(
            {
                name + "_enc": z["sensors"][i],
                name + "_reference": q[t],
                name + "_target": q[k],
                name + "_velocity": v[k],
                name + "_acceleration": a[k],
            }
        )
        refs.update(
            {
                name + "_" + key: z[key][i + spec.transmit_ms]
                for key in ("command", "feed")
            }
        )
        manifest["tests"][name] = {
            "mode": "drive",
            "balanced": balanced,
            "n": len(i),
            "age_s": 0.001 * (spec.encoder_ms + spec.estimate_ms),
        }
    save_package(dest, manifest, inputs, refs, OUT / "portable/runtime.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dest", type=Path, default=DEST)
    export(p.parse_args().dest)
