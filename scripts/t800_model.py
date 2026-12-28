"""T800 Pro with a left and a right Wave 01, supported at the pelvis.

The paired configuration replaces both factory hands while keeping both
native wrists. Pass dual=False only for controllers and recordings that
still have the historical 58-channel layout. Mounting dimensions are
simulation assumptions.
"""

import argparse
from functools import lru_cache
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from fruit import specimen as fruit
from hand import ROOT, wave_xml
from hand import model as pen
from poker_robust import CONTROL, read
from scipy.spatial.transform import Rotation
from snap import model as cards
from tricks import specimen as token

ENGINE = ROOT / "assets/engineai/t800pro/t800pro_43dof"
ROBOT = ENGINE / "urdf/serial_t800pro.urdf"
REVISION = "c392a4dc95e3666db7fc746f3c4c3cd0e2dedb5e"
OUT = ROOT / "outputs/v3/t800"
CACHE = ROOT / ".cache/t800"
LINK = "LINK_WRIST_ROLL_R"
PALM = "right_hand_C_MC"
ARM_NAMES = (
    "SHOULDER_PITCH",
    "SHOULDER_ROLL",
    "SHOULDER_YAW",
    "ELBOW_PITCH",
    "ELBOW_YAW",
    "WRIST_PITCH",
    "WRIST_ROLL",
)
RIGHT = tuple(f"J{j + 27:02d}_{n}_R" for j, n in enumerate(ARM_NAMES))
LEFT = tuple(f"J{j + 13:02d}_{n}_L" for j, n in enumerate(ARM_NAMES))
HEAD = ("J41_HEAD_PITCH", "J42_HEAD_YAW")
EXTENSION = 0.072
ADAPTER_MASS = 0.090
BASE_Z = 1.01509
TASKS = ("empty", "toss", "apple", "ball", "pen", "poker", "walk")
# Reflected inertias are engineering assumptions, not identified gains.
ARMATURE = {
    415: 0.15,
    370: 0.13,
    222: 0.09,
    160: 0.045,
    52: 0.009,
    5: 0.004,
    1.1: 0.0005,
}


def text(v):
    return " ".join(f"{float(x):.16g}" for x in v)


def vec(e, k, default="0 0 0"):
    return np.fromstring(default if e is None else e.get(k, default), sep=" ")


def pose(parent):
    org = parent.find("origin")
    return {
        "pos": text(vec(org, "xyz")),
        "quat": text(
            Rotation.from_euler("xyz", vec(org, "rpy")).as_quat(scalar_first=True)
        ),
    }


def coords(m):
    return np.array([m.joint(k).qposadr[0] for k in RIGHT])


@lru_cache
def source():
    if not ROBOT.is_file():
        raise FileNotFoundError(
            "Use ./run.sh setup-t800 to fetch EngineAI's T800 Pro model."
        )
    return ET.parse(ROBOT).getroot()


def mount(*, left=False):
    # Reconstruct palm axes in the native wrist frame using the URDF
    # knuckle separation and middle finger's direction at zero flexion.
    def org(j):
        return vec(source().find(f"joint[@name='{j}']/origin"), "xyz")

    z = org("J26_MIDDLE_TIP_L" if left else "J40_MIDDLE_TIP_R")
    z = z / np.linalg.norm(z)
    # In Wave's left palm frame the index is on the negative Y side.
    y = (
        org("J25_MIDDLE_BASE_L") - org("J23_INDEX_BASE_L")
        if left
        else org("J37_INDEX_BASE_R") - org("J39_MIDDLE_BASE_R")
    )
    x = np.cross(y, z)
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])


def vendor_mass():
    return {
        l.get("name"): float(l.find("inertial/mass").get("value"))
        for l in source().findall("link")
    }


def stage(task):
    if task == "empty":
        return wave_xml()
    if task == "pen":
        return pen(slug_mm=49, as_xml=True)
    if task in ("apple", "ball"):
        return fruit(task, as_xml=True)
    if task in ("toss", "walk"):
        return token(task, as_xml=True)
    if task == "poker":
        a = read(CONTROL)
        return cards(
            **{
                k: a[k]
                for k in ("size", "mass", "dt", "friction", "grip", "torsion", "roll")
            },
            as_xml=True,
        )
    raise ValueError(task)


def visual_file(link):
    mesh = link.find("visual/geometry/mesh")
    if mesh is None:
        return None
    file = ENGINE / mesh.get("filename")
    if file.suffix == ".dae":
        file = file.with_suffix(".obj")
    return file


def add_inertia(body, link):
    src = link.find("inertial")
    mass = src.find("mass").get("value")
    if float(mass) <= 0:
        return
    f = src.find("inertia")
    a, b, c, d, e, g = (
        float(f.get(k)) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")
    )
    mat = np.array([[a, d, e], [d, b, g], [e, g, c]])
    ori = src.find("origin")
    R = Rotation.from_euler("xyz", vec(ori, "rpy")).as_matrix()
    J = R @ mat @ R.T
    ET.SubElement(
        body,
        "inertial",
        mass=mass,
        pos=text(vec(ori, "xyz")),
        fullinertia=text(J[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]),
    )


def color(name):
    if any(
        s in name
        for s in (
            "WRIST_PITCH",
            "HEAD_PITCH",
            "SHOULDER_ROLL",
            "ELBOW_PITCH",
            "HIP_ROLL",
            "ANKLE",
            "KNEE",
            "BASE",
        )
    ):
        return ".13 .17 .22 1"
    if "TIP" in name:
        return ".24 .30 .39 1"
    return ".65 .72 .81 1"


def assemble(task="empty", visual=True, *, dual=True, wrists=False):
    root = stage(task)
    root.set("model", f"T800 Pro - Wave 01 - {task}")
    root.find("option").set("gravity", "0 0 -9.81")
    if task in ("poker", "toss", "walk"):
        ET.SubElement(root.find("option"), "flag", warmstart="disable")
    root.find("compiler").set("inertiafromgeom", "auto")
    asset = root.find("asset")
    world = root.find("worldbody")
    wave = world.find(f"body[@name='{PALM}']")
    world.remove(wave)
    native = source()
    links = {l.get("name"): l for l in native.findall("link")}
    edges = {}
    for j in native.findall("joint"):
        edges.setdefault(j.find("parent").get("link"), []).append(j)
    base = ET.Element("body", name="LINK_BASE", pos=f"0 0 {BASE_Z}")
    world.insert(0, base)

    def visit(name, body):
        link = links[name]
        if name == LINK:
            R = mount()
            qq = text(Rotation.from_matrix(R).as_quat(scalar_first=True))
            ET.SubElement(
                body,
                "inertial",
                mass=str(ADAPTER_MASS),
                pos=text(R[:, 2] * 0.046),
                quat=qq,
                diaginertia="0.000032 0.000032 0.000014",
            )
            for tag, r, lo, hi, rgba in [
                ("sleeve", 0.013, 0.016, 0.064, ".145 .18 .24 1"),
                ("flange", 0.022, 0.064, 0.072, ".46 .54 .63 1"),
                ("ring", 0.0136, 0.053, 0.057, ".02 .70 .72 1"),
            ]:
                ET.SubElement(
                    body,
                    "geom",
                    name=f"adapter_{tag}",
                    type="cylinder",
                    size=text([r, (hi - lo) / 2]),
                    pos=text(R[:, 2] * (lo + hi) / 2),
                    quat=qq,
                    rgba=rgba,
                    group="1",
                    **({"contype": "0", "conaffinity": "0"} if tag == "ring" else {}),
                )
            wave.set("pos", text(EXTENSION * R[:, 2]))
            wave.set("quat", qq)
            body.append(wave)
            ET.SubElement(
                wave,
                "site",
                name="wave_mount",
                pos="0 0 0",
                size="0.001",
                rgba="0 0 0 0",
                group="4",
            )
            return
        add_inertia(body, link)
        geom = visual_file(link)
        mesh = "t800_" + name
        collision = link.findall("collision")
        if geom is not None and "O2S" not in name:
            if visual or any(c.find("geometry/mesh") is not None for c in collision):
                ET.SubElement(asset, "mesh", name=mesh, file=str(geom), inertia="shell")
            if visual:
                ET.SubElement(
                    body,
                    "geom",
                    name=mesh,
                    type="mesh",
                    mesh=mesh,
                    group="1",
                    mass="0",
                    contype="0",
                    conaffinity="0",
                    rgba=color(name),
                    **pose(link.find("visual")),
                )
        if "O2S" in name and name.endswith(("RGB", "LIDAR")):
            ET.SubElement(
                body,
                "site",
                name=name + "_optical",
                size=".001",
                group="4",
                rgba="0 0 0 0",
            )
            if name.endswith("RGB"):
                ET.SubElement(
                    body, "camera", name=name[5:].lower(), quat="0 1 0 0", fovy="72"
                )
        for k, c in enumerate(collision):
            shape = c.find("geometry")[0]
            opts = {"type": shape.tag}
            if shape.tag == "sphere":
                opts.update(size=shape.get("radius"))
            elif shape.tag == "cylinder":
                opts.update(
                    size=text(
                        [float(shape.get("radius")), float(shape.get("length")) / 2]
                    )
                )
            elif shape.tag == "box":
                opts.update(size=text(vec(shape, "size") / 2))
            elif shape.tag == "mesh":
                opts.update(mesh=mesh)
            else:
                raise ValueError(shape.tag)
            ET.SubElement(
                body,
                "geom",
                name=f"c_{name}_{k}",
                group="3",
                mass="0",
                rgba=".18 .44 .56 .3",
                **opts,
                **pose(c),
            )
        for joint in edges.get(name, []):
            child = joint.find("child").get("link")
            node = ET.SubElement(body, "body", name=child, **pose(joint))
            if joint.get("type") != "fixed":
                limit = joint.find("limit")
                magnitude = float(limit.get("effort"))
                label = joint.get("name")
                limits = text([-magnitude, magnitude])
                a = ARMATURE.get(magnitude, 0.003)
                ET.SubElement(
                    node,
                    "joint",
                    name=label,
                    type="hinge",
                    axis=joint.find("axis").get("xyz"),
                    limited="true",
                    range=limit.get("lower") + " " + limit.get("upper"),
                    armature=str(a),
                )
                ET.SubElement(
                    root.find("actuator"),
                    "motor",
                    name=label + "_tau",
                    joint=label,
                    ctrllimited="true",
                    ctrlrange=limits,
                    forcelimited="true",
                    forcerange=limits,
                )
            visit(child, node)

    visit("LINK_BASE", base)
    ET.SubElement(
        world,
        "geom",
        name="floor",
        type="plane",
        size="3 3 .03",
        rgba=".23 .28 .33 1",
        group="2",
        contype="0",
        conaffinity="0",
    )
    ET.SubElement(root, "statistic", center=".1 0 1.2", extent="2.1")
    if dual:
        from t800_dual import replace_left

        replace_left(root, task)
    if wrists:
        if not dual:
            raise ValueError("Paired cameras require the two-hand rig")
        from wrist_sensor import attach

        for left in (False, True):
            attach(root, low=True, left=left, flange=True)
    return root


def build(task="empty", visual=True, *, dual=True, wrists=False):
    root = assemble(task, visual, dual=dual, wrists=wrists)
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    count = 73 if dual else 58
    assert m.njnt == count + (0 if task == "empty" else 2 if task == "poker" else 1)
    assert m.nsensor == m.neq == 0 and m.nu == count
    return m


def save(task, *, dual=True, wrists=False):
    CACHE.mkdir(exist_ok=True, parents=True)
    prefix = "dual_rgb_" if wrists else "dual_" if dual else ""
    path = CACHE / (prefix + task + ".xml")
    root = assemble(task, dual=dual, wrists=wrists)
    ET.indent(root)
    path.write_text(ET.tostring(root, encoding="unicode"))
    m = mj.MjModel.from_xml_path(str(path))
    print(path, m.njnt, "joints", m.nu, "actuators", m.ngeom, "geoms")
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("task", nargs="?", choices=TASKS, default="empty")
    ap.add_argument(
        "--single", action="store_true", help="Rebuild legacy 58-actuator scenes"
    )
    ap.add_argument(
        "--wrists",
        action="store_true",
        help="Add two calibrated palm-facing RGB cameras",
    )
    a = ap.parse_args()
    if a.single and a.wrists:
        ap.error("--wrists requires the two-hand rig")
    save(a.task, dual=not a.single, wrists=a.wrists)
