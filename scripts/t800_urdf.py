"""Compose the two native Wave URDFs with the serial T800, and verify FK.

Keep the URDF's fixed pad and fingertip frames. The contact simulations
use the high-fidelity MJCFs, which have different inertia/mesh resolution.
The URDF is for kinematics and planning. Mesh references are relative to
the generated URDF and point into the two pinned local checkouts.
"""

import argparse
import json
import os
import tempfile
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from hand import LEFT_URDF, URDF
from scipy.spatial.transform import Rotation
from t800_dual import LEFT_LINK, LEFT_PALM
from t800_model import CACHE, ENGINE, LINK, OUT, PALM, ROBOT, build, text
from wrist_sensor import CAM, LEFT_CAM, LEFT_RIG, RIG

REPORT = OUT.parent / "magic/dual_urdf.json"
SIDES = (
    (LEFT_URDF, LEFT_LINK, LEFT_PALM, LEFT_RIG, LEFT_CAM),
    (URDF, LINK, PALM, RIG, CAM),
)


def axes(quat):
    return Rotation.from_quat(quat, scalar_first=True).as_matrix()


def origin(parent, xyz, rotation):
    return ET.SubElement(
        parent,
        "origin",
        xyz=text(xyz),
        rpy=text(Rotation.from_matrix(rotation).as_euler("xyz")),
    )


def fixed(robot, parent, child, xyz, rotation):
    joint = ET.SubElement(robot, "joint", name=child + "_fixed", type="fixed")
    ET.SubElement(joint, "parent", link=parent)
    ET.SubElement(joint, "child", link=child)
    origin(joint, xyz, rotation)


def mount_parts(robot, model, name):
    # The roll joint remains in place. Its housing is now our adapter.
    body = model.body(name)
    link = ET.SubElement(robot, "link", name=name)
    inertial = ET.SubElement(link, "inertial")
    origin(inertial, body.ipos, axes(body.iquat))
    ET.SubElement(inertial, "mass", value=str(float(body.mass[0])))
    ix, iy, iz = body.inertia
    ET.SubElement(
        inertial,
        "inertia",
        ixx=str(ix),
        iyy=str(iy),
        izz=str(iz),
        ixy="0",
        ixz="0",
        iyz="0",
    )

    def part(label, center, rotation, rgba, shape, **dimensions):
        for tag in ("visual", "collision"):
            node = ET.SubElement(link, tag)
            origin(node, center, rotation)
            ET.SubElement(ET.SubElement(node, "geometry"), shape, **dimensions)
            if tag == "visual":
                material = ET.SubElement(node, "material", name=label + "_material")
                ET.SubElement(material, "color", rgba=text(rgba))

    for g in np.flatnonzero(model.geom_bodyid == body.id):
        geom = model.geom(g)
        R = axes(geom.quat)
        item = (geom.name, geom.pos, R, geom.rgba)
        if model.geom_type[g] == mj.mjtGeom.mjGEOM_BOX:
            part(*item, "box", size=text(2 * geom.size))
        else:
            assert model.geom_type[g] in (
                mj.mjtGeom.mjGEOM_CYLINDER,
                mj.mjtGeom.mjGEOM_CAPSULE,
            )
            part(
                *item,
                "cylinder",
                radius=str(geom.size[0]),
                length=str(2 * geom.size[1]),
            )
            if model.geom_type[g] == mj.mjtGeom.mjGEOM_CAPSULE:
                for k in (-1, 1):
                    part(
                        geom.name + ("_start" if k == -1 else "_end"),
                        geom.pos + k * R[:, 2] * geom.size[1],
                        R,
                        geom.rgba,
                        "sphere",
                        radius=str(geom.size[0]),
                    )


def make(directory, model, wrists):
    robot = ET.parse(ROBOT).getroot()
    robot.set("name", "t800_dual_wave")
    compiler = ET.Element("mujoco")
    ET.SubElement(
        compiler,
        "compiler",
        strippath="false",
        discardvisual="false",
        fusestatic="false",
        balanceinertia="true",
    )
    robot.insert(0, compiler)
    removed = {LINK, LEFT_LINK}
    for joint in robot.findall("joint"):
        if joint.get("name")[:3] in {f"J{n}" for n in (*range(20, 27), *range(34, 41))}:
            removed.add(joint.find("child").get("link"))
            robot.remove(joint)
    assert len(removed) == 16
    for link in robot.findall("link"):
        if link.get("name") in removed:
            robot.remove(link)

    def relative(node, path):
        if not path.is_file():
            raise FileNotFoundError(path)
        node.set("filename", os.path.relpath(path, directory))

    for mesh in robot.iter("mesh"):
        path = ENGINE / mesh.get("filename")
        relative(mesh, path.with_suffix(".obj") if path.suffix == ".dae" else path)
    for src, wrist, palm, rig, cam in SIDES:
        hand = ET.parse(src).getroot()
        for mesh in hand.iter("mesh"):
            relative(mesh, src.parent / "meshes" / Path(mesh.get("filename")).name)
        mount_parts(robot, model, wrist)
        robot.extend(hand.findall("link") + hand.findall("joint"))
        for name in (palm, rig) if wrists else (palm,):
            b = model.body(name)
            fixed(robot, wrist, name, b.pos, axes(b.quat))
        if wrists:
            mount_parts(robot, model, rig)
            frame = cam + "_optical"
            ET.SubElement(robot, "link", name=frame)
            lens = model.camera(cam)
            fixed(robot, rig, frame, lens.pos, axes(lens.quat) @ np.diag([1, -1, -1]))
    for link in robot.findall("link"):
        for i, material in enumerate(link.findall("visual/material")):
            if not material.get("name"):
                material.set("name", f"{link.get('name')}_color_{i}")
    # Keep the links before joints for single-pass URDF readers.
    for joint in robot.findall("joint"):
        robot.remove(joint)
        robot.append(joint)
    ET.indent(robot)
    return robot


def validate(path, ref, wrists):
    r = ET.parse(path).getroot()
    links = [l.get("name") for l in r.findall("link")]
    parents = [e.get("link") for e in r.findall("joint/parent")]
    children = [e.get("link") for e in r.findall("joint/child")]
    assert set(links) - set(children) == {"LINK_BASE"}
    assert len(links) == len(set(links)) and len(children) == len(links) - 1
    assert set(parents + children) <= set(links)
    assert all((path.parent / e.get("filename")).is_file() for e in r.iter("mesh"))
    m = mj.MjModel.from_xml_path(str(path))
    assert m.njnt == m.nq == ref.nq == 73
    names = [ref.joint(i).name for i in range(ref.njnt)]
    target = np.array([m.joint(name).qposadr[0] for name in names])
    assert len(set(target)) == len(target)
    limit = float(np.max(np.abs(ref.jnt_range - m.jnt_range[target])))
    common = [ref.body(i).name for i in range(1, ref.nbody)]
    to_ref = np.array([ref.body(n).id for n in common])
    to_dst = np.array([m.body(n).id for n in common])
    a, b = mj.MjData(ref), mj.MjData(m)
    positions = []
    angles = []
    camera_errors = []
    axis_errors = []
    # Only the left finger links have rotated local axes in the vendor
    # XML. A local -Z hinge there is a +Z hinge in the native URDF.
    # Keep the two meshes and their own frames intact, compare physical
    # joint axes in the base frame independently of this bookkeeping.
    fingers = [
        ref.body(int(ref.jnt_bodyid[i])).name
        for i in range(ref.njnt)
        if names[i].startswith("left_")
    ]
    assert len(fingers) == 22
    conversion = np.array(
        [
            np.diag([1.0, -1.0, -1.0]) if name in fingers else np.eye(3)
            for name in common
        ]
    )
    rng = np.random.default_rng(725069)
    samples = np.vstack(
        [
            np.zeros(ref.nq),
            rng.uniform(ref.jnt_range[:, 0], ref.jnt_range[:, 1], size=(32, ref.nq)),
        ]
    )
    for q in samples:
        a.qpos[:] = q
        b.qpos[target] = q
        for model, d in ((ref, a), (m, b)):
            mj.mj_kinematics(model, d)
            mj.mj_camlight(model, d)
        translation = a.body("LINK_BASE").xpos - b.body("LINK_BASE").xpos
        positions.append(
            np.linalg.norm(a.xpos[to_ref] - translation - b.xpos[to_dst], axis=1) * 1000
        )
        ra, rb = [x.reshape(-1, 3, 3) for x in (a.xmat[to_ref], b.xmat[to_dst])]
        axis_errors.append(np.linalg.norm(a.xaxis - b.xaxis[target], axis=1))
        ra = ra @ conversion
        angles.append(
            np.rad2deg(Rotation.from_matrix(ra.transpose(0, 2, 1) @ rb).magnitude())
        )
        if wrists:
            for k in (CAM, LEFT_CAM):
                fr = b.body(k + "_optical")
                np.testing.assert_allclose(
                    fr.xmat.reshape(3, 3),
                    a.camera(k).xmat.reshape(3, 3) @ np.diag([1, -1, -1]),
                    atol=1e-11,
                )
                camera_errors.append(
                    np.linalg.norm(fr.xpos + translation - a.camera(k).xpos) * 1000
                )
    result = {
        "revolute": m.njnt,
        "links": len(links),
        "fixed": len(children) - m.njnt,
        "mesh_references": len(r.findall(".//mesh")),
        "common_link_frames": len(common),
        "fk_samples": len(samples),
        "max_origin_mm": float(np.max(positions)),
        "worst_origin": common[np.argmax(np.max(positions, axis=0))],
        "max_angle_deg": float(np.max(angles)),
        "max_axis_unit_vector_error": float(np.max(axis_errors)),
        "left_finger_frames": fingers,
        "left_finger_urdf_to_mjcf": np.diag([1.0, -1.0, -1.0]).tolist(),
        "qpos_ids_by_joint": {
            name: {"mjcf": i, "urdf_in_mujoco": int(target[i])}
            for i, name in enumerate(names)
        },
        "worst_orientation": common[np.argmax(np.max(angles, axis=0))],
        "max_limit_difference_rad": limit,
        "max_optical_origin_mm": float(max(camera_errors)) if camera_errors else None,
        "mass_kg": float(m.body_mass.sum()),
        "high_fidelity_mass_kg": float(ref.body_mass.sum()),
    }
    print(
        path,
        {k: v for k, v in result.items() if not isinstance(v, (list, dict))},
        flush=True,
    )
    assert result["max_axis_unit_vector_error"] < 0.0001
    assert (
        result["max_origin_mm"] < 0.01
        and result["max_angle_deg"] < 0.01
        and limit < 0.0001
    )
    assert not camera_errors or max(camera_errors) < 1e-8
    return result


def export(check=False):
    data = {
        "purpose": "kinematics",
        "origin": "simulation",
        "base": "LINK_BASE",
        "seed": 725069,
    }
    CACHE.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=CACHE) as temp:
        for wrists, name in ((False, "dual"), (True, "dual_rgb")):
            directory = Path(temp) if check else CACHE
            path = directory / (name + ".urdf")
            model = build(wrists=wrists)
            root = make(directory, model, wrists)
            ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
            data[name] = validate(path, model, wrists)
    if check:
        assert data == json.loads(REPORT.read_text())
    else:
        REPORT.parent.mkdir(exist_ok=True, parents=True)
        REPORT.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    export(**vars(p.parse_args()))
