from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WAVE = ROOT / "assets/sharpa/wave_01"
MODEL = (
    WAVE
    / "sharpa_wave_high_fidelity/right_sharpa_wave_high_fidelity/right_sharpa_wave.xml"
)
URDF = WAVE / "right_sharpa_wave/right_sharpa_wave.urdf"
LEFT_MODEL = (
    WAVE
    / "sharpa_wave_high_fidelity/left_sharpa_wave_high_fidelity/left_sharpa_wave.xml"
)
LEFT_URDF = WAVE / "left_sharpa_wave/left_sharpa_wave.urdf"
DT = 0.001
# Measurement volumes (link-local centre and half-size in mm). They are
# massless, have no collision geometry, and do not select contacts by object.
PADS = {
    "right_index_PP": ((48, 8, 1), (6, 3, 7)),
    "right_index_MP": ((7, -1, -8), (7, 7, 3)),
    "right_middle_PP": ((48, -8, 1), (6, 3, 7)),
    "right_middle_MP": ((7, -1, 8), (7, 7, 3)),
}


def wave_xml(*, left=False):
    model_path, urdf = (LEFT_MODEL, LEFT_URDF) if left else (MODEL, URDF)
    tree = ET.parse(model_path)
    root = tree.getroot()
    comp = root.find("compiler")
    for k in ["meshdir", "texturedir"]:
        comp.set(k, str(model_path.parent / comp.get(k)))
    limits = {
        j.get("name"): float(j.find("limit").get("effort"))
        for j in ET.parse(urdf).findall("joint")
        if j.find("limit") is not None
    }
    for a in root.find("actuator"):
        effort = limits[a.get("joint")]
        a.set("forcerange", f"{-effort} {effort}")
    ET.SubElement(
        root,
        "option",
        timestep=str(DT),
        integrator="implicitfast",
        cone="elliptic",
        impratio="5",
        gravity="-9.81 0 0",
    )
    return root


def model(side_pads=False, *, slug_mm=None, audit=False, as_xml=False):
    """The optional internal cylindrical weight displaces 4 g of shell mass."""
    root = wave_xml()
    body = ET.SubElement(
        root.find("worldbody"), "body", name="pen", pos=".022 0 .171", quat="1 -1 0 0"
    )
    ET.SubElement(body, "freejoint", name="free_pen")
    ET.SubElement(
        body,
        "geom",
        name="barrel",
        type="capsule",
        size=".006 .065",
        mass=".014" if slug_mm is None else ".010",
        rgba="1 .3 .1 1",
        priority="1",
        solref=".003 1",
        friction=".7 .0002 .0001",
        condim="4",
    )
    if slug_mm is not None:
        if not np.isfinite(slug_mm) or abs(slug_mm) > 57:
            raise ValueError("Weight must fit inside the straight section")
        ET.SubElement(
            body,
            "geom",
            name="insert",
            type="cylinder",
            size=".0032 .008",
            pos=f"0 0 {slug_mm * 0.001:.12g}",
            mass=".004",
            contype="0",
            conaffinity="0",
            group="4",
            rgba="0 0 0 0",
        )
    if side_pads:
        sensors = ET.SubElement(root, "sensor")
        for link, (pos, radius) in PADS.items():
            site = "pad_" + link
            body = root.find(f".//body[@name='{link}']")
            ET.SubElement(
                body,
                "site",
                name=site,
                type="box",
                pos=" ".join(str(x * 0.001) for x in pos),
                size=" ".join(str(x * 0.001) for x in radius),
                rgba="0 .8 .6 .25",
                group="4",
            )
            ET.SubElement(sensors, "touch", name=site, site=site)
    if audit:
        if side_pads:
            raise ValueError("Offline training labels are separate from the pad model")
        sensors = ET.SubElement(root, "sensor")
        ET.SubElement(
            sensors, "contact", name="depth", data="dist", reduce="mindist", num="1"
        )
        ET.SubElement(
            sensors,
            "contact",
            name="load",
            data="force",
            reduce="maxforce",
            num="1",
            geom1="barrel",
        )
        for actuator in root.find("actuator"):
            ET.SubElement(sensors, "actuatorfrc", actuator=actuator.get("name"))
    if as_xml:
        return root
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def axis(q):
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack(
        [2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], axis=-1
    )
