"""Compile force laws and a lumped, fixed-link inertia overlay for Wave 01."""

import argparse
import json
import os
from functools import lru_cache
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from glove_elastic import (
    AA,
    DEPTH,
    FE,
    MIDDLE_LEAF,
    OUT,
    PIP,
    ROOT_LEAF,
    SCALE,
    SPIRAL,
    calibration_path,
)
from hand import LEFT_URDF, URDF, wave_xml

NS = "urn:astra-hand:glove:v2"
ET.register_namespace("glove", NS)


def rotor(q, trim=0.0, source="rotor"):
    # q rotates PP toward -y. The FEA coordinate rotates in the opposite sense.
    angle = -(np.asarray(q) - trim)
    r, s, e = table(source)
    return -np.interp(angle, r, s), np.interp(angle, r, e)


@lru_cache(maxsize=8)
def table(source):
    data = json.loads(calibration_path(OUT / "fea" / (source + ".json")).read_text())
    assert data["width"] == SPIRAL.radial and data["turns"] == SPIRAL.turns
    rows = np.asarray(
        [[0.0, 0.0, 0.0]]
        + [[v["angle_deg"], v["torque"], v["energy"]] for v in data["rows"]]
    )
    rows = rows[rows[:, 0].argsort()]
    factor = SCALE**2 * DEPTH / data["depth"]
    return np.deg2rad(rows[:, 0]), rows[:, 1] * factor, rows[:, 2] * factor


def curves(index="center", trim=(0.0, 0.0, 0.0, 0.0), *, side=True, leaves=True):
    if np.max(np.abs(trim)) > 2 or len(trim) != 4:
        raise ValueError("Trim in degrees, max 2 per finger")
    q = np.deg2rad(np.arange(-230, 1031) * 0.1)
    joints, tau, energy, drag, viscous = [], [], [], [], []
    for k in range(4):
        if side and (k != 0 or index != "free"):
            t, e = rotor(q, np.deg2rad(trim[k]))
            joints.append(int(AA[k]))
            tau.append(t)
            energy.append(e)
            # Unit case: 2 mNm of dry drag at the journal.
            drag.append(np.full_like(q, 0.002))
            viscous.append(0.006)
        if leaves and (k != 0 or index == "full"):
            for j, blade, b in [
                (FE[k], ROOT_LEAF, 0.008),
                (PIP[k], MIDDLE_LEAF, 0.002),
            ]:
                theta = np.clip(q, np.deg2rad(blade.minimum), np.deg2rad(blade.maximum))
                x = blade.total(theta)
                joints.append(int(j))
                tau.append(x["torque"])
                energy.append(x["energy"])
                # Sliding force per stack in N, not per lamina.
                drag.append(0.001 * blade.slope(theta))
                viscous.append(b)
    return {
        "index": index,
        "trim_deg": list(trim),
        "joints": joints,
        "q0": float(q[0]),
        "dq": float(q[1] - q[0]),
        "Nm": np.asarray(tau),
        "J": np.asarray(energy),
        "drag": np.asarray(drag),
        "Ns": viscous,
    }


def mass_distribution(d):
    """Neutral assembly in body-local SI. Ribbons lumped to their guide holders.

    Use the same explicit mass for the strip even if a mesh is tessellated.
    A distortion-free fixed mass child avoids changing collision BVH frames.
    """
    from glove_parts import MATERIAL

    d.pose(np.zeros(22))
    buckets = {}
    records = []
    for i in getattr(d, "digits", range(4)):
        F = d.frames(i)
        for p in d.module(i):
            b = d.parents[i][p.holder]
            T = d.inv[b] @ F[p.holder]
            mesh = p.mesh().copy().apply_transform(T)
            mass = mesh.volume * MATERIAL[p.kind][1]
            if not np.isclose(mass, p.grams, atol=1e-7) or mass <= 0:
                raise RuntimeError((p.name, mass, p.grams))
            mesh.density = MATERIAL[p.kind][1]
            records.append(
                {
                    "finger": i,
                    "holder": p.holder,
                    "part": p.name,
                    "type": p.kind,
                    "mass_g": p.grams,
                    "link": d.m.body(b).name,
                }
            )
            if hasattr(d, "halves") and p.kind in ("root", "middle"):
                # Clamp-to-clamp stock follows each adjacent link in two
                # halves. This is a neutral-pose lumping of a moving bow.
                pieces = []
                for holder, part in d.halves(i, p):
                    link = d.parents[i][holder]
                    t = d.inv[link] @ F[p.holder]
                    segment = part.mesh().copy().apply_transform(t)
                    segment.density = MATERIAL[p.kind][1]
                    pieces.append(segment.mass)
                    buckets.setdefault(link, []).append(segment)
                np.testing.assert_allclose(sum(pieces), p.grams, rtol=2e-6)
                records[-1]["lumped_split_g"] = pieces
            else:
                buckets.setdefault(b, []).append(mesh)
    mounts = {}
    for b, parts in buckets.items():
        mm = sum(v.mass for v in parts)
        com = sum(v.mass * v.center_mass for v in parts) / mm
        tensor = np.zeros((3, 3))
        for v in parts:
            a = v.center_mass - com
            tensor += v.moment_inertia + v.mass * (
                np.eye(3) * np.dot(a, a) - np.outer(a, a)
            )
        assert np.linalg.eigvalsh(tensor).min() > 0.0
        mounts[d.m.body(b).name] = {
            "mass_kg": float(mm * 0.001),
            "center_m": (com * 0.001).tolist(),
            "inertia": (tensor * 1e-9).tolist(),
        }
    return {
        "hand": d.side,
        "index": d.index,
        "grams": sum(a["mass_g"] for a in records),
        "parts": records,
        "mounts": mounts,
    }


def write_json(path, x):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(x, indent=2, allow_nan=False) + "\n")


def vec(a):
    return " ".join(f"{x:.13g}" for x in a)


def install(root, masses):
    for link, row in masses["mounts"].items():
        parent = root.find(f"worldbody//body[@name='{link}']")
        if parent is None:
            raise KeyError(link)
        B = ET.SubElement(parent, "body", name="glove_" + link)
        inertia = np.asarray(row["inertia"])[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]
        ET.SubElement(
            B,
            "inertial",
            pos=vec(row["center_m"]),
            mass=str(row["mass_kg"]),
            fullinertia=vec(inertia),
        )
    return root


def overlay(left, masses, profile, path):
    src = LEFT_URDF if left else URDF
    root = ET.parse(src).getroot()
    compiler = root.find("mujoco/compiler")
    compiler.attrib.pop("meshdir", None)
    compiler.attrib.update(strippath="false", fusestatic="false")
    for mesh in root.iter("mesh"):
        ref = src.parent / "meshes" / Path(mesh.get("filename")).name
        if not ref.is_file():
            raise FileNotFoundError(ref)
        mesh.set("filename", os.path.relpath(ref, path.parent))
    for link in root.findall("link"):
        for j, mat in enumerate(link.findall("visual/material")):
            if not mat.get("name"):
                mat.set("name", link.get("name") + "_v" + str(j))
    for name, r in masses["mounts"].items():
        link = ET.SubElement(root, "link", name="glove_" + name)
        inertial = ET.SubElement(link, "inertial")
        ET.SubElement(inertial, "origin", xyz=vec(r["center_m"]))
        ET.SubElement(inertial, "mass", value=str(r["mass_kg"]))
        attrs = {
            "i" + a + b: str(r["inertia"][i][j])
            for i, a in enumerate("xyz")
            for j, b in enumerate("xyz")
            if i <= j
        }
        ET.SubElement(inertial, "inertia", **attrs)
        joint = ET.SubElement(root, "joint", name="mount_" + name, type="fixed")
        ET.SubElement(joint, "parent", link=name)
        ET.SubElement(joint, "child", link="glove_" + name)
    import mujoco as mj
    from glove_parts import robot

    m, _ = robot(left)
    for i, j in enumerate(profile["joints"]):
        joint = root.find(f"joint[@name='{m.joint(j).name}']")
        ET.SubElement(
            joint,
            "{" + NS + "}table",
            file=path.stem + ".npz",
            row=str(i),
            axis="centering" if j in AA or j == 1 else "flexion",
        )
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    assert mj.MjModel.from_xml_path(str(path)).nq == 22


def export(left, index):
    import mujoco as mj
    from glove_parts import Datum

    d = Datum(left=left, index=index)
    out = OUT / "model" / f"{d.side}_{index}"
    profile = curves(index)
    masses = mass_distribution(d)
    write_json(out.with_suffix(".json"), masses)
    np.savez_compressed(out.with_suffix(".npz"), **profile)
    overlay(left, masses, profile, out.with_suffix(".urdf"))
    m = mj.MjModel.from_xml_string(
        ET.tostring(install(wave_xml(left=left), masses), encoding="unicode")
    )
    assert m.nq == 22
    np.testing.assert_allclose(
        m.body_mass.sum() - d.m.body_mass.sum(), masses["grams"] * 0.001, atol=1e-8
    )
    print(
        out.name,
        round(masses["grams"], 2),
        len(masses["parts"]),
        len(profile["joints"]),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--left", action="store_true")
    p.add_argument(
        "--index",
        nargs="+",
        choices=["center", "free", "full"],
        default=["center", "free", "full"],
    )
    o = p.parse_args()
    for index in o.index:
        export(o.left, index)
