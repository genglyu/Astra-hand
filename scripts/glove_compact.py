"""Export a portable projection controller for the nonlinear spiral study."""

import argparse
import hashlib
import shutil
from pathlib import Path

import numpy as np
from glove_accuracy import STEP, Case, calibration, program, reference_model, simulate
from glove_export import REPO, pack_tree, save_package, validate_tree
from glove_hysteresis import Spiral, reference
from glove_inverse import HandTree
from glove_isolation import OUT
from glove_servo import BALANCED, CAPPED

DEST = REPO / "deploy/spiral_edge"


def checked_profile(path):
    """Check the Wave axis, angle and passivity conventions before packaging a fit."""
    from glove_identify import GRID, WIDTHS
    from glove_torsion import ASSISTED
    from spin import HIGH, LOW

    with np.load(path, allow_pickle=False) as arrays:
        law = dict(arrays)
    n, r = len(ASSISTED), len(WIDTHS)
    shapes = {
        "joints": (n,),
        "q0": (),
        "dq": (),
        "Nm": (n, len(GRID)),
        "J": (n, len(GRID)),
        "Ns": (n,),
        "drag": (n, len(GRID)),
        "width": (r, n),
        "plateau": (r, n),
        "initial": (n,),
        "range_rad": (n, 2),
    }
    if law.keys() != shapes.keys() or any(
        law[k].shape != shape
        or law[k].dtype.kind not in ("iu" if k == "joints" else "f")
        or not np.isfinite(law[k]).all()
        for k, shape in shapes.items()
    ):
        raise ValueError("Expected all 16 fitted axes from glove_identify")
    if not np.array_equal(law["joints"], ASSISTED):
        raise ValueError("Wrong joint order for the Wave spiral calibration")
    lo, hi = law["range_rad"].T
    if not (
        np.allclose(
            law["q0"] + np.arange(len(GRID)) * law["dq"], GRID, rtol=0, atol=1e-12
        )
        and (lo >= GRID[0]).all()
        and (hi <= GRID[-1]).all()
        and (lo <= LOW[ASSISTED]).all()
        and (hi >= HIGH[ASSISTED]).all()
    ):
        raise ValueError(
            "Bench motion must cover the entire software travel in radians"
        )
    t = law["Nm"]
    if (
        np.any(np.diff(t, axis=1) > 1e-12)
        or np.any(law["Ns"] < 0)
        or np.any(law["plateau"] < 0)
        or not np.array_equal(law["width"], np.tile(WIDTHS[:, None], (1, n)))
        or np.any(law["initial"])
        or np.any(law["drag"])
        or np.any(law["J"] < 0)
        or not np.allclose(
            np.diff(law["J"], axis=1),
            -0.5 * (t[:, :-1] + t[:, 1:]) * law["dq"],
            atol=1e-12,
            rtol=0,
        )
    ):
        raise ValueError("Inconsistent spring energy, damping or slip data")
    return law


def export(dest, *, identified=None, unit_seed=None, sizing=None):
    custom = identified is not None or sizing is not None
    if identified is not None and sizing is not None:
        raise ValueError("Do not rescale a measured table")
    if unit_seed is not None and identified is None:
        raise ValueError("A virtual bench unit needs a separately identified profile")
    if custom and dest.resolve() == DEST.resolve():
        raise ValueError("Choose a separate --dest for an identified unit")
    if custom and dest.is_dir():
        allowed = {
            "calibration.npz",
            "inputs.npz",
            "reference.npz",
            "manifest.json",
            "glove_inverse.py",
            "glove_runtime.py",
            "glove_servo.py",
            "glove_control.py",
        }
        if any(f.name not in allowed or f.is_symlink() for f in dest.iterdir()):
            raise ValueError("Use a dedicated directory for each replay package")
    config = Spiral()
    if sizing is not None:
        from glove_balance import absolute

        config = Spiral(ratios=absolute(sizing))
    law = (
        checked_profile(identified)
        if identified is not None
        else reference(config, 1.0)
    )
    dest.mkdir(parents=True, exist_ok=True)
    m, _ = reference_model(True)
    tables = pack_tree(m)
    err = validate_tree(HandTree(tables), m)
    tab = calibration(True, True)
    del tab["law"]
    tables.update(tab)
    tables["profile"] = "spiral"
    tables.update({"law_" + k: v for k, v in law.items()})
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
    if sizing is not None:
        manifest["sizing"] = {
            "sha256": hashlib.sha256(sizing.read_bytes()).hexdigest(),
            "joints": law["joints"].tolist(),
            "absolute_scale": config.ratios,
        }
    if identified is not None:
        manifest["fit"] = {
            "sha256": hashlib.sha256(identified.read_bytes()).hexdigest(),
            "virtual_bench_seed": unit_seed,
            "plant": "asymmetric_bench" if unit_seed is not None else "random_spiral",
            "joints": law["joints"].tolist(),
            "sliders": law["width"].shape[0],
            "range_rad": law["range_rad"].tolist(),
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
        # Never use the fitted controller table as its own test plant.
        options = {"spiral": config}
        if identified is not None:
            from glove_hysteresis import plant

            if unit_seed is None:
                model = plant(spec, Spiral(), 1.0)
            else:
                from glove_bench import unknown
                from glove_control import Glove

                model = Glove(unknown(unit_seed), viscous=1.0)
            options = {"reference_law": law, "test_spring": model}
        _, z = simulate(
            spec, "drive", BALANCED if balanced else CAPPED, damper=1.0, **options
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
    out = dest.with_suffix(".runtime.json") if custom else OUT / "portable/runtime.json"
    save_package(dest, manifest, inputs, refs, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dest", type=Path, default=DEST)
    p.add_argument(
        "--identified", type=Path, help="Full 16-axis fit from glove_identify.py"
    )
    p.add_argument(
        "--unit-seed",
        type=int,
        help="Synthetic bench plant seed, for reproducing tests only",
    )
    p.add_argument(
        "--sizing",
        type=Path,
        help="Nominal table with individual Wave spring strength settings",
    )
    args = p.parse_args()
    export(
        args.dest,
        identified=args.identified,
        unit_seed=args.unit_seed,
        sizing=args.sizing,
    )
