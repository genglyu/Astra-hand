"""Native, independently actuated left and right Wave 01 on T800 Pro.

The original right-only trajectory layout remains available for old motor
tapes. The paired model always has 73 scalar actuators. Its two arms use
their own URDF joint axes, and both Wave XMLs keep their own collision mesh,
inertia, inter-link filters and position gains.
"""

import argparse
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from hand import wave_xml
from scipy.spatial.transform import Rotation
from t800_model import ADAPTER_MASS, EXTENSION, LINK, PALM, build, mount, text

LEFT_LINK = "LINK_WRIST_ROLL_L"
LEFT_PALM = "left_hand_C_MC"
NATIVE = np.r_[:20, 42:49, 71:73]
FROM_SINGLE = np.r_[:20, 27:34, 56:58]
LH = np.arange(20, 42)
RH = np.arange(49, 71)
AL = np.arange(13, 20)
AR = np.arange(42, 49)
HEAD = np.arange(71, 73)
INDICES = {"left": LH, "right": RH}
PALMS = {"left": LEFT_PALM, "right": PALM}
NQ = 73
# External dimensions in mm, relative to each Wave base. The connection
# to the internal roll bearing is not supplied by the vendor URDF.
ADAPTER = (("sleeve", 6.0, -51.5, -3.5), ("flange", 22.0, -3.5, 0.0))


def mount_hand(link, hand, left):
    B = mount(left=left)
    qq = text(Rotation.from_matrix(B).as_quat(scalar_first=True))
    # Remove stock finger tree and roll-link payload, keep the real roll DOF.
    for node in list(link):
        if node.tag != "joint":
            link.remove(node)
    assert len(link.findall("joint")) == 1
    ET.SubElement(
        link,
        "inertial",
        mass=str(ADAPTER_MASS),
        pos=text(B[:, 2] * 0.046),
        quat=qq,
        diaginertia=".000032 .000032 .000014",
    )
    for tag, r, a, b in ADAPTER:
        ET.SubElement(
            link,
            "geom",
            type="cylinder",
            name=("left_" if left else "") + "adapter_" + tag,
            size=text([r * 0.001, (b - a) * 0.0005]),
            pos=text(B[:, 2] * (EXTENSION + (a + b) * 0.0005)),
            quat=qq,
            group="1",
            rgba=".145 .18 .24 1" if tag == "sleeve" else ".46 .54 .63 1",
        )
    hand.set("pos", text(B[:, 2] * EXTENSION))
    hand.set("quat", qq)
    if left:
        ET.SubElement(
            hand,
            "site",
            name="left_wave_mount",
            pos="0 0 0",
            size=".001",
            group="4",
            rgba="0 0 0 0",
        )
    link.append(hand)


def replace_left(root, task):
    left = wave_xml(left=True)
    if ET.tostring(left.find("default")) != ET.tostring(wave_xml().find("default")):
        raise ValueError(
            "The two Wave default classes differ. Reconcile them before merging."
        )
    root.set("model", f"T800 Pro - left and right Wave 01 - {task}")
    assets = root.find("asset")
    comp = left.find("compiler")
    for e in left.find("asset"):
        if e.get("file"):
            prefix = comp.get("meshdir" if e.tag == "mesh" else "texturedir")
            e.set("file", str(Path(prefix) / e.get("file")))
        if e.tag in {"texture", "material"}:
            e.set("name", "left_" + e.get("name"))
            for node in e.iter():
                if node.get("texture"):
                    node.set("texture", "left_" + node.get("texture"))
        assets.append(e)
    hand = left.find("worldbody/body")
    for geom in hand.iter("geom"):
        if geom.get("material"):
            geom.set("material", "left_" + geom.get("material"))
    old = root.find(f".//body[@name='{LEFT_LINK}']")
    remove = {e.get("name") for e in old.findall("body//joint")}
    assert len(remove) == 7
    for e in old.iter("geom"):
        m = e.get("mesh")
        if m:
            node = assets.find(f"mesh[@name='{m}']")
            if node is not None:
                assets.remove(node)
    mount_hand(old, hand, True)
    right = root.find(f".//body[@name='{LINK}']")
    mount_hand(right, right.find(f"body[@name='{PALM}']"), False)
    act = root.find("actuator")
    for u in list(act):
        if u.get("joint") in remove:
            act.remove(u)
    for i, u in enumerate(left.find("actuator")):
        act.insert(22 + i, u)
    assert len(act) == NQ
    root.find("contact").extend(left.find("contact"))
    if task != "empty":
        # Benchmark the two installed hands under a faster simulated end stop.
        # Keep the original gains and joint ranges on both sides. Empty and
        # dual-wrist coin scenes retain the vendor's original stop parameters.
        dt = float(root.find("option").get("timestep"))
        for joint in root.findall("worldbody//joint"):
            name = joint.get("name", "")
            if name.startswith(("left_", "right_")):
                margin = (
                    0.0037 if name.endswith("_pinky_CMC") and dt >= 0.001 else 0.00012
                )
                joint.set("margin", str(margin))
                joint.set("solreflimit", text([max(0.001, 2.0 * dt), 1.0]))


def validate(m):
    assert m.nu == NQ and m.neq == 0 and m.nsensor == 0
    np.testing.assert_array_equal(m.actuator_trnid[:, 0], np.r_[RH, LH, NATIVE])
    assert all(m.joint(j).name.startswith("left_") for j in LH)
    assert all(m.joint(j).name.startswith("right_") for j in RH)
    assert all(
        m.joint(i).name.replace("left_", "right_") == m.joint(j).name
        for i, j in zip(LH, RH, strict=True)
    )
    np.testing.assert_array_equal(m.jnt_range[LH], m.jnt_range[RH])
    for pair in (m.actuator_forcerange, m.actuator_ctrlrange, m.actuator_gainprm):
        np.testing.assert_array_equal(pair[:22], pair[22:44])
    for word in ("WRIST_ROLL", "WRIST_PITCH"):
        assert sum(word in m.joint(i).name for i in range(NQ)) == 2
    return m


def compare():
    from magic_drop_plan import FOLD, GRIP, SPREAD
    from t800_model import HEAD as H
    from t800_model import LEFT, RIGHT

    m = validate(build(dual=True))
    mirror = np.diag([1.0, -1.0, 1.0])
    np.testing.assert_allclose(mount(left=True), mirror @ mount() @ mirror, atol=1e-12)
    assert np.array_equal(
        [m.joint(t).id for t in (*LEFT, *RIGHT, *H)], np.r_[AL, AR, HEAD]
    )
    d = mj.MjData(m)
    markers = ["hand_C_MC", "thumb_DP", "index_DP", "middle_DP", "ring_DP", "pinky_DP"]
    errors = []
    for q in [np.zeros(22), GRIP, FOLD, SPREAD]:
        d.qpos[LH] = d.qpos[RH] = q
        mj.mj_kinematics(m, d)
        for key in markers:
            errors.append(
                float(
                    np.linalg.norm(
                        d.body("left_" + key).xpos
                        - mirror @ d.body("right_" + key).xpos
                    )
                )
                * 1e3
            )
    masses = {s: float(m.body(v).subtreemass[0]) * 1e3 for s, v in PALMS.items()}
    print(
        "73 actuators, Wave mass in g",
        masses,
        "max mirror residual at 24 link origins, mm",
        max(errors),
    )
    assert max(errors) < 0.01
    return m


def manifest(m):
    """Machine-readable routing for the empty model with both optical payloads."""
    from dual_trial import velocity_limits
    from wrist_sensor import CAM, LEFT_CAM, LOW, SIZE, UV, F, R

    validate(m)
    assert m.nq == m.nv == NQ and m.ncam == 4
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    mj.mj_camlight(m, d)
    wrists = {}
    for side, link, cam in [("right", LINK, CAM), ("left", LEFT_LINK, LEFT_CAM)]:
        mirror = np.diag([1.0, -1.0 if side == "left" else 1.0, 1.0])
        b = d.body(PALMS[side])
        A = b.xmat.reshape(3, 3)
        eye = m.camera(cam).id
        optical = A.T @ d.cam_xmat[eye].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
        pos = A.T @ (d.cam_xpos[eye] - b.xpos) * 1e3
        np.testing.assert_allclose(pos, mirror @ LOW, atol=1e-9)
        np.testing.assert_allclose(optical, mirror @ R @ mirror, atol=1e-10)
        assert np.linalg.det(optical) > 0.99999
        wrists[side] = {
            "wrist": link,
            "palm": PALMS[side],
            "palm_mass_with_fingers_kg": float(m.body(PALMS[side]).subtreemass[0]),
            "adapter_mass_kg": ADAPTER_MASS,
            "adapter_length_mm": 1000 * EXTENSION,
            "palm_to_wrist_rotation": mount(left=side == "left").tolist(),
            "palm_origin_in_wrist_mm": (1000 * m.body(PALMS[side]).pos).tolist(),
            "camera": cam,
            "camera_assembly_kg": float(m.body(m.cam_bodyid[eye]).mass[0]),
            "optical_to_palm_rotation": optical.round(12).tolist(),
            "optical_origin_in_palm_mm": pos.round(10).tolist(),
        }
    speeds = velocity_limits(m)
    # Verify each channel against its own transmission. Perturbing a finger
    # setpoint must not directly drive another digit or the opposite hand.
    channels = []
    for i in range(m.nu):
        j = int(m.actuator_trnid[i, 0])
        channels.append(
            {
                "ctrl": i,
                "actuator": m.actuator(i).name,
                "joint": m.joint(j).name,
                "qpos": int(m.jnt_qposadr[j]),
                "qvel": int(m.jnt_dofadr[j]),
                "command_unit": "rad" if i < 44 else "Nm",
                "command_range": m.actuator_ctrlrange[i].tolist(),
                "actuator_range_Nm": m.actuator_forcerange[i].tolist(),
                "joint_range_rad": m.jnt_range[j].tolist(),
                "velocity_limit_rad_s": float(speeds[j]),
            }
        )
        d.ctrl[:] = 0.0
        d.ctrl[i] = 0.01
        mj.mj_forward(m, d)
        active = np.flatnonzero(abs(d.qfrc_actuator) > 1.0e-12)
        if active.tolist() != [j] or d.qfrc_actuator[j] <= 0.0:
            raise ValueError(f"Incorrect routing on channel {i}")
    return {
        "origin": "MuJoCo simulation",
        "fixed_body": "LINK_BASE",
        "gravity_m_s2": m.opt.gravity.tolist(),
        "convention": "Indices are zero-based. Column vectors. Optical axes right, down, forward. Unflipped RGB.",
        "size_px": list(SIZE),
        "K": [
            [float(F), 0.0, float(UV[0])],
            [0.0, float(F), float(UV[1])],
            [0.0, 0.0, 1.0],
        ],
        "cameras": [m.camera(i).name for i in range(m.ncam)],
        "wrists": wrists,
        "channels": channels,
    }


def mapping(check=False):
    from magic_model import OUT

    path = OUT / "dual_rig.json"
    layout = manifest(build(wrists=True))
    if check:
        assert json.loads(path.read_text()) == layout
    else:
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(json.dumps(layout, indent=2, allow_nan=False) + "\n")
    print("73 tested command channels and two wrist RGB extrinsics", path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--all", action="store_true")
    p.add_argument(
        "--mapping",
        action="store_true",
        help="Export the paired channel and camera map",
    )
    p.add_argument(
        "--check",
        action="store_true",
        help="Recompute the archived channel and camera map",
    )
    args = p.parse_args()
    compare()
    if args.check or args.mapping:
        mapping(args.check)
    if args.all:
        from t800_model import TASKS

        for key in TASKS:
            m = validate(build(key, dual=True))
            print(key, m.nq, m.nv, m.nu)
