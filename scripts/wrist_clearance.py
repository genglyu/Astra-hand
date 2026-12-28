"""Check the wrist bracket against the original T800 and Wave surface triangles.

Sample both independent wrist angles every millisecond. Compare the small
MuJoCo actuator collision model with actual visible forearm geometry.
This is a screening test, not a mechanical or optical fit certificate.
"""

import argparse
import hashlib
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np
from hand import ROOT
from magic_model import OUT
from scipy.spatial.transform import Rotation
from wrist_sensor import LOW, P, parts

REPORT = OUT / "wrist_clearance.json"
FCL = ROOT / ".cache/metrology/bin/python"
DUAL = ("passleft", "passright", "dualleft", "dualright", "roundtrip")
TRANSFER = ("wristrise", "cups", "nailpick", "scanpick", "edgepick")


def jobs():
    for name in DUAL:
        for side in ("left", "right"):
            yield name, side, "dual"
    yield "lowdrop", "right", "low"
    yield "catchdrop", "right", "original"
    for name in TRANSFER:
        yield name, "right", "low"
        yield name, "right", "original"


@lru_cache(maxsize=3)
def model(style):
    if style == "dual":
        from dual_trial import model

        return model(True)
    from magic_coin import model

    return model(True, wrist=True, low=style == "low")


def triangle_mesh(m, geom):
    i = m.geom(geom).id
    mesh = m.geom_dataid[i]
    a = m.mesh_vertadr[mesh]
    b = m.mesh_faceadr[mesh]
    v = m.mesh_vert[a : a + m.mesh_vertnum[mesh]].astype(float)
    f = m.mesh_face[b : b + m.mesh_facenum[mesh]]
    A = Rotation.from_quat(m.geom_quat[i], scalar_first=True).as_matrix()
    return (v @ A.T + m.geom_pos[i]) * 1e3, f


def motion(name, style):
    if style == "low" and name in TRANSFER:
        with np.load(OUT / "wrist_transfer.npz") as src:
            return src[name + "_pose_1ms"]
    with np.load(OUT / (name + ".npz")) as src:
        return src["qpos"][:: round(0.001 / float(src["dt"]))]


def positions(m, style, side):
    d = mj.MjData(m)
    mj.mj_fwdPosition(m, d)
    prefix = "left_" if side == "left" else ""
    pose = d.body(side + "_hand_C_MC")
    A = pose.xmat.reshape(3, 3)
    out = {}
    for tag in ["arm", "body", "lens", "sleeve", "flange"] + (
        [] if style == "dual" else ["ring"]
    ):
        key = prefix + ("rig_" if tag in ("arm", "body", "lens") else "adapter_") + tag
        i = m.geom(key).id
        kind = mj.mjtGeom(m.geom_type[i]).name.split("mjGEOM_")[-1].lower()
        out[tag] = (
            kind,
            m.geom_size[i] * 1e3,
            A.T @ d.geom_xmat[i].reshape(3, 3),
            A.T @ (d.geom_xpos[i] - pose.xpos) * 1e3,
        )
    mirror = np.diag([1.0, -1.0 if side == "left" else 1.0, 1.0])
    start, center, _ = parts(P if style == "original" else LOW, flange=True)
    for tag, z in [("pivot", -2.75), ("setback", -4.0)]:
        start[2] = z
        s = mirror @ start
        c = mirror @ center
        length = np.linalg.norm(s - c)
        quat = np.zeros(4)
        mj.mju_quatZ2Vec(quat, (s - c) / length)
        out[tag] = (
            "capsule",
            np.r_[2.5, length * 0.5, 0.0],
            Rotation.from_quat(quat, scalar_first=True).as_matrix(),
            (s + c) * 0.5,
        )
    if style == "dual":
        for k in [1, 3]:
            np.testing.assert_allclose(out["arm"][k], out["pivot"][k], atol=1e-9)
    for tag, r, z0, z1, x in [
        ("narrow", 6.0, -51.5, -3.5, 0.0),
        ("plate", 22.0, -3.5, 0.0, 0.0),
        ("offset", 4.5, -37.0, -3.5, 16.5),
    ]:
        out[tag] = (
            "cylinder",
            np.r_[r, (z1 - z0) * 0.5, 0.0],
            np.eye(3),
            np.r_[x, 0.0, (z1 + z0) * 0.5],
        )
    vectors = list(zip(*out.values(), strict=True))
    return {
        "parts": np.array(list(out)),
        "kinds": np.array(vectors[0]),
        "sizes": np.array(vectors[1]),
        "R": np.array(vectors[2]),
        "p": np.array(vectors[3]),
    }


def prepare(job):
    name, side, style = job
    m = model(style)
    d = mj.MjData(m)
    lr = side[0].upper()
    idx = [
        m.joint(f"J{j:02d}_WRIST_{k}_{lr}").id
        for k, j in zip(
            ("PITCH", "ROLL"), (18, 19) if side == "left" else (32, 33), strict=True
        )
    ]
    joints = motion(name, style)[:, idx]
    db = positions(m, style, side)
    k = m.body(side + "_hand_C_MC").id
    ids = [k, m.body("LINK_WRIST_PITCH_" + lr).id, m.body("LINK_ELBOW_YAW_" + lr).id]
    angles = np.empty((len(joints), 3, 3, 3))
    points = np.empty((len(joints), 3, 3))
    # The two specified joints are the only ones that can move the payload
    # relative to these two shells. Use body-local mesh vertices to avoid
    # float32 rounding when subtracting large world coordinates.
    for i, values in enumerate(joints):
        d.qpos[idx] = values
        mj.mj_kinematics(m, d)
        angles[i] = d.xmat[ids].reshape(3, 3, 3)
        points[i] = d.xpos[ids] * 1000.0
    for j, tag in enumerate(("palm", "pitch", "forearm")):
        n = m.body(ids[j]).name
        geom = n + "_visual_000" if j == 0 else "t800_" + n
        db[tag + "_v"], db[tag + "_f"] = triangle_mesh(m, geom)
        end = len(joints) if j else 1
        U = angles[:end, j].transpose(0, 2, 1)
        db[tag + "_R"] = U @ angles[:end, 0]
        db[tag + "_p"] = np.einsum("ijk,ik->ij", U, points[:end, 0] - points[:end, j])
    ref = {
        "task": name,
        "side": side,
        "style": style,
        "samples": len(joints),
        "angle_range_rad": [joints.min(0).tolist(), joints.max(0).tolist()],
        "sha256": hashlib.sha256(
            b"".join(db[k].tobytes() for k in sorted(db))
        ).hexdigest(),
    }
    return ref, db


def measure(job):
    ref, db = prepare(job)
    with TemporaryDirectory(dir=ROOT / ".cache") as tmp:
        file = Path(tmp) / "local.npz"
        np.savez(file, **db)
        subprocess.run(
            [str(FCL), str(Path(__file__).with_name("wrist_triangles.py")), str(file)],
            check=True,
        )
        result = json.loads(file.with_suffix(".json").read_text())
    print(
        *job,
        [
            (tag, round(v["min_surface_gap_mm"], 3), v["intersecting_samples"])
            for tag, v in result["forearm"].items()
            if tag in ("arm", "sleeve", "flange", "pivot", "offset")
        ],
        flush=True,
    )
    return ref | result


def summary(rows):
    out = {}
    for job, row in zip(jobs(), rows, strict=True):
        assert tuple(row[k] for k in ("task", "side", "style")) == job
        section = out.setdefault(row["style"], {})
        for mesh in ("palm", "forearm", "pitch"):
            for tag, v in row[mesh].items():
                key = mesh + "_" + tag
                if key not in section:
                    section[key] = {
                        "min_mm": float("inf"),
                        "intersections": 0,
                        "worst": "",
                        "tasks_with_intersections": [],
                    }
                record = section[key]
                if v["min_surface_gap_mm"] < record["min_mm"]:
                    record.update(
                        min_mm=v["min_surface_gap_mm"],
                        worst=list(job[:2]) + [v["at_ms"]],
                    )
                if v["intersecting_samples"]:
                    record["intersections"] += v["intersecting_samples"]
                    record["tasks_with_intersections"].append(list(job[:2]))
    return out


def record(workers=3, check=False, rescan=False, dual_only=False):
    if dual_only and (not check or rescan):
        raise ValueError("Use dual_only for input verification only")
    if check:
        data = json.loads(REPORT.read_text())
        assert summary(data["trials"]) == data["summary"]
        for job, r in zip(jobs(), data["trials"], strict=True):
            if dual_only and job[2] != "dual":
                continue
            ref, _ = prepare(job)
            assert {k: r[k] for k in ref} == ref
        print(
            "Verified",
            "dual" if dual_only else "all",
            "input meshes, 1 ms wrist transforms and summaries",
        )
        if not rescan:
            return
    if not FCL.is_file():
        raise FileNotFoundError("Run ./run.sh setup --metrology")
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(measure, jobs()))
    result = {
        "origin": "simulation",
        "sample_ms": 1,
        "trials": rows,
        "summary": summary(rows),
    }
    if check:
        assert result == data
    else:
        REPORT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--check", action="store_true")
    p.add_argument("--rescan", action="store_true")
    record(**vars(p.parse_args()))
