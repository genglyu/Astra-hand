"""Export and cross-check a self-contained NumPy servo for the right Wave."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import mujoco as mj
import numpy as np
from glove_accuracy import (
    ROOT,
    STEP,
    Case,
    calibration,
    measure,
    pose,
    program,
    readings,
    reference_model,
)
from glove_contact import CONTACT, Test
from glove_inverse import HandTree
from glove_study import rne
from hand import ROOT as REPO

DEST = REPO / "deploy/glove_edge"


def skew(v):
    x, y, z = v
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def pack_tree(m):
    if (
        m.nv != 22
        or m.nq != m.nv
        or np.any(m.jnt_type != mj.mjtJoint.mjJNT_HINGE)
        or np.max(abs(m.jnt_axis - [0.0, 0.0, 1.0])) > 1e-12
        or np.any(m.jnt_pos)
        or np.any(m.qpos0)
        or np.any(m.body_gravcomp)
    ):
        raise ValueError("Expected the Wave 01 zero-offset Z-hinge model.")
    n = m.nv
    parent = np.full(n, n, int)
    inertia = np.zeros((n, 6, 6))
    X0 = np.zeros_like(inertia)
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    r = d.xmat.reshape(-1, 3, 3)
    ir = d.ximat.reshape(-1, 3, 3)
    owner = np.full(m.nbody, n, int)
    for b in range(1, m.nbody):
        p = owner[m.body_parentid[b]]
        if m.body_dofnum[b]:
            assert m.body_dofnum[b] == 1
            j = m.body_dofadr[b]
            pb = 0 if p == n else m.jnt_bodyid[p]
            parent[j] = p
            E = r[b].T @ r[pb]
            offset = r[pb].T @ (d.xpos[b] - d.xpos[pb])
            X0[j, :3, :3] = E
            X0[j, 3:, 3:] = E
            X0[j, 3:, :3] = -E @ skew(offset)
        else:
            j = p
        owner[b] = j
        if j == n:
            continue
        anchor = m.jnt_bodyid[j]
        mass = m.body_mass[b]
        rot = r[anchor].T @ ir[b]
        S = skew(r[anchor].T @ (d.xipos[b] - d.xpos[anchor]))
        inertia[j, :3, :3] += rot @ np.diag(m.body_inertia[b]) @ rot.T - mass * S @ S
        inertia[j, :3, 3:] += mass * S
        inertia[j, 3:, :3] -= mass * S
        inertia[j, 3:, 3:] += mass * np.eye(3)
    return {
        "parent": parent,
        "X0": X0,
        "inertia": inertia,
        "gravity": m.opt.gravity.copy(),
        "armature": m.dof_armature.copy(),
        "damping": m.dof_damping.copy(),
    }


def validate_tree(tree, m, n=1024):
    rng = np.random.default_rng(15307549)
    err = 0.0
    d = mj.MjData(m)
    y = np.empty(m.nv)
    for _ in range(n):
        q = rng.uniform(*m.jnt_range.T)
        v = rng.uniform(-5.0, 5.0, 22)
        a = rng.uniform(-80.0, 80.0, 22)
        expected = tree.torque(q, v, a)
        rne(m, d, q, v, a, y)
        reference = y + m.dof_armature * a + m.dof_damping * v
        err = max(err, float(abs(expected - reference).max()))
    if err > 1.0e-10:
        raise AssertionError(err)
    return err


def export(dest):
    dest.mkdir(parents=True, exist_ok=True)
    m, _ = reference_model(False)
    tables = pack_tree(m)
    err = validate_tree(HandTree(tables), m)
    tab = calibration()
    law = tab.pop("law")
    tables.update(tab)
    tables.update(open_drive=pose(True, True)[0], open_local=pose(False, True)[0])
    tables.update({"law_" + k: x for k, x in law.items() if k != "name"})
    np.savez_compressed(dest / "calibration.npz", **tables)
    for name in ("inverse", "runtime", "control", "servo"):
        path = Path(__file__).with_name("glove_" + name + ".py")
        shutil.copyfile(path, dest / path.name)
    metrics = json.loads((ROOT / "blind/nominal/metrics.json").read_text())
    manifest = {
        "rne_examples": 1024,
        "rne_max_abs_Nm": err,
        "gravity_m_s2": m.opt.gravity.tolist(),
        "period_ms": STEP,
        "joints": [m.joint(i).name for i in range(22)],
        "tests": {},
    }
    inputs = {}
    refs = {}
    for tag in ["work_local", "edge_drive"]:
        row = metrics[tag]
        c = Case(**row["case"])
        z = np.load(ROOT / "blind/nominal" / (tag + ".npz"))
        q, v, a, _ = program(c)
        np.testing.assert_array_equal(q, z["reference"])
        # Preserve only consumed encoder samples and desired trajectories.
        # Exclude the very last tick if it cannot reach the simulated motor.
        i = np.arange(0, len(q) - 1 - c.transmit_ms, STEP)
        t = (i - c.encoder_ms).clip(min=0)
        k = np.minimum(i + c.estimate_ms + STEP // 2, len(q) - 1)
        inputs.update(
            {
                tag + "_enc": z["sensors"][i],
                tag + "_reference": q[t],
                tag + "_target": q[k],
                tag + "_velocity": v[k],
                tag + "_acceleration": a[k],
            }
        )
        refs.update(
            {
                tag + "_command": z["command"][i + c.transmit_ms],
                tag + "_feed": z["feed"][i + c.transmit_ms],
            }
        )
        manifest["tests"][tag] = {
            "mode": row["mode"],
            "n": len(i),
            "age_s": 0.001 * (c.encoder_ms + c.estimate_ms),
        }
    for tag, label in (
        ("reopen_drive", "cylinder_preload_cut"),
        ("reopen_local", "cylinder_cut_local_native"),
        ("smooth_drive", "cylinder_soft_cut_drive"),
        ("staged_drive", "cylinder_stage_cut_drive"),
        ("staged_local", "cylinder_stage_cut_local"),
    ):
        folder = (
            "staged"
            if tag.startswith("staged")
            else ("restore" if tag == "smooth_drive" else "bench")
        )
        path = CONTACT / folder / label
        c = Test(**json.loads(path.with_suffix(".json").read_text())["test"])
        case = c.readings
        with np.load(path.with_suffix(".npz")) as f:
            q = f["q"][:, :22]
            i = np.arange(int(f["stop"]), len(q) - 1 - c.transmit_ms, STEP)
            noise = readings(case, len(q) - 1)
            inputs[tag + "_enc"] = measure(q[i - c.encoder_ms], noise[i], c.quantum_deg)
            refs[tag + "_command"] = f["command"][i + c.transmit_ms]
            refs[tag + "_feed"] = f["feed"][i + c.transmit_ms]
            if c.ramp_ms:
                refs[tag + "_authority"] = f["authority"][i]
        manifest["tests"][tag] = {
            "mode": c.interface,
            "n": len(i),
            "release": True,
            "soft": bool(c.ramp_ms),
            "staged": bool(c.lead_ms),
            "age_s": 0.001 * (c.encoder_ms + case.estimate_ms),
            "encoder_ms": c.encoder_ms,
            "estimate_ms": case.estimate_ms,
        }
    save_package(dest, manifest, inputs, refs, ROOT / "blind/runtime.json")


def save_package(dest, manifest, inputs, refs, out):
    np.savez_compressed(dest / "inputs.npz", **inputs)
    np.savez_compressed(dest / "reference.npz", **refs)
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("Inverse dynamics error", manifest["rne_max_abs_Nm"], flush=True)
    proc = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            "import sys,runpy; sys.path.insert(0,'.'); runpy.run_path('glove_runtime.py',run_name='__main__')",
        ],
        cwd=dest,
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"},
    )
    if proc.returncode:
        raise RuntimeError(proc.stderr)
    print(proc.stdout)
    metrics = json.loads(proc.stdout)
    if not metrics["numpy_only"]:
        raise AssertionError("Portable controller imported a simulation or ML library")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, indent=2) + "\n")
    with zipfile.ZipFile(
        dest.with_suffix(".zip"), "w", compression=zipfile.ZIP_DEFLATED
    ) as f:
        for path in sorted(dest.iterdir()):
            if path.suffix in (".py", ".npz", ".json", ".md"):
                f.write(path, dest.name + "/" + path.name)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dest", type=Path, default=DEST)
    export(p.parse_args().dest)
