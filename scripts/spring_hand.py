"""Switchable flexion bias for the Wave 01 and the two T800 wrists.

The URDF extension describes the elastic elements. Convert it explicitly
to native MuJoCo springref/stiffness. The vendor models stay unchanged.
"""

import argparse
import json
import os
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from hand import LEFT_URDF, ROOT, URDF, wave_xml
from pen_lab import compact

OUT = ROOT / "outputs/v4/spring"
NS = "urn:astra-hand:passive:v1"
TAG = "{" + NS + "}spring"
ET.register_namespace("astra", NS)

# Endpoint, torsional stiffness, added damping. Radians, Nm/rad, Nm s/rad.
# Proposed engineering values, not vendor or spacesuit specifications.
PROTOTYPE = {
    "thumb_CMC_FE": (1.47, 0.32, 0.048),
    "thumb_MCP_FE": (0.53, 0.16, 0.018),
    "thumb_IP": (1.04, 0.060, 0.009),
    "MCP_FE": (1.36, 0.24, 0.027),
    "PIP": (1.50, 0.092, 0.012),
    "DIP": (0.92, 0.033, 0.005),
}


def spring_ratio(name, gain):
    if gain == "split":
        return 0.35 if name.split("_")[1] in ("ring", "pinky") else 1.5
    return float(gain)


def design(left=False, gain=1.0):
    """Read the original dissipation. Apply assistance only on flexion axes."""
    base = wave_xml(left=left)
    m = mj.MjModel.from_xml_string(ET.tostring(compact(base), encoding="unicode"))
    d = {}
    for i in range(m.njnt):
        joint = m.joint(i).name
        _, finger, key = joint.split("_", 2)
        if finger == "thumb":
            key = "thumb_" + key
        if key not in PROTOTYPE:
            continue
        ref, k, b = PROTOTYPE[key]
        assert m.jnt_range[i, 0] <= ref <= m.jnt_range[i, 1]
        d[joint] = {
            "reference": ref,
            "stiffness": k * spring_ratio(joint, gain),
            "added_damping": b * spring_ratio(joint, gain),
            "native_damping": float(m.dof_damping[i]),
            "friction": float(m.dof_frictionloss[i]),
        }
    assert len(d) == 15
    return d


def extend(urdf, spec):
    for name, v in spec.items():
        j = urdf.find(f"joint[@name='{name}']")
        assert j is not None and j.get("type") == "revolute"
        d = j.find("dynamics")
        if d is None:
            d = ET.SubElement(j, "dynamics")
        d.set("damping", str(v["native_damping"] + v["added_damping"]))
        d.set("friction", str(v["friction"]))
        ET.SubElement(
            j,
            TAG,
            reference=str(v["reference"]),
            stiffness=str(v["stiffness"]),
            added_damping=str(v["added_damping"]),
        )
    return urdf


def read(path):
    springs = {}
    for joint in ET.parse(path).findall("joint"):
        spring = joint.find(TAG)
        if spring is None:
            continue
        v = {k: float(a) for k, a in spring.items()}
        dy = joint.find("dynamics")
        v["native_damping"] = float(dy.get("damping")) - v["added_damping"]
        v["friction"] = float(dy.get("friction"))
        springs[joint.get("name")] = v
    return springs


def install(root, spec):
    for name, v in spec.items():
        j = root.find(f"worldbody//joint[@name='{name}']")
        if j is None:
            raise KeyError(name)
        j.set("springref", str(v["reference"]))
        j.set("stiffness", str(v["stiffness"]))
        j.set("damping", str(v["native_damping"] + v["added_damping"]))
        j.set("frictionloss", str(v["friction"]))
    return root


def save(root, path):
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def standalone(src):
    urdf = ET.parse(src).getroot()
    compiler = urdf.find("mujoco/compiler")
    compiler.attrib.pop("meshdir", None)
    compiler.attrib.update(strippath="false", fusestatic="false")
    for mesh in urdf.iter("mesh"):
        path = src.parent / "meshes" / Path(mesh.get("filename")).name
        assert path.is_file(), path
        mesh.set("filename", os.path.relpath(path, OUT))
    for link in urdf.findall("link"):
        for j, mat in enumerate(link.findall("visual/material")):
            if not mat.get("name"):
                mat.set("name", link.get("name") + "_v" + str(j))
    return urdf


def relative(root):
    compiler = root.find("compiler")
    paths = {
        key: compiler.attrib.pop(key, "")
        for key in ("meshdir", "texturedir", "assetdir")
    }
    for asset in root.find("asset"):
        val = asset.get("file")
        if val:
            base = paths.get(asset.tag + "dir") or paths["assetdir"]
            file = Path(base) / val
            assert file.is_file(), file
            asset.set("file", os.path.relpath(file, OUT))
    return root


def export(stem, spec, urdf, root):
    path = OUT / (stem + ".urdf")
    xml = OUT / (stem + ".xml")
    save(extend(urdf, spec), path)
    springs = read(path)
    assert sorted(springs) == sorted(spec)
    (OUT / (stem + ".json")).write_text(json.dumps(springs, indent=2) + "\n")
    save(relative(install(root, springs)), xml)
    raw = mj.MjModel.from_xml_path(str(path))
    m = mj.MjModel.from_xml_path(str(xml))
    assert raw.njnt == m.njnt and len(springs) == np.count_nonzero(m.jnt_stiffness)
    d = mj.MjData(m)
    ids = [m.joint(k).id for k in springs]
    qi = m.jnt_qposadr[ids]
    vi = m.jnt_dofadr[ids]
    errs = []
    for frac in (0.0, 0.45, 0.85, 1.0):
        d.qpos[qi] = frac * m.qpos_spring[qi]
        mj.mj_forward(m, d)
        want = np.array(
            [
                s["stiffness"] * (s["reference"] - q)
                for s, q in zip(springs.values(), d.qpos[qi], strict=True)
            ]
        )
        errs.append(abs(want - d.qfrc_spring[vi]).max())
    assert max(errs) < 1e-10
    return {
        "dof": m.nv,
        "springs": len(springs),
        "max_torque_error_Nm": float(max(errs)),
        "native_urdf_reader_springs": int(np.count_nonzero(raw.jnt_stiffness)),
    }


def build(t800=False):
    OUT.mkdir(exist_ok=True, parents=True)
    data = {}
    for left, src, stem in ((False, URDF, "right"), (True, LEFT_URDF, "left")):
        data[stem] = export(stem, design(left), standalone(src), wave_xml(left=left))
        tag = stem + "_split"
        data[tag] = export(
            tag, design(left, "split"), standalone(src), wave_xml(left=left)
        )
    if t800:
        from t800_model import assemble
        from t800_model import build as robot
        from t800_urdf import make

        urdf = make(OUT, robot(wrists=True), True)
        data["dual_rgb"] = export(
            "dual_rgb", {**design(), **design(True)}, urdf, assemble(wrists=True)
        )
    (OUT / "model_checks.json").write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--t800", action="store_true")
    build(ap.parse_args().t800)
