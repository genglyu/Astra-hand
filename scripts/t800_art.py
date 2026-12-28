"""Studio views of simulated T800 Pro poses; no keyframing or object-dependent warps."""

from math import radians
from pathlib import Path
from xml.etree import ElementTree as ET

import bpy as b
import numpy as np
from chop_views import PROFILES
from mathutils import Quaternion, Vector

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "assets/engineai/t800pro/t800pro_43dof"


def assembly(key, nodes, paint, cylinder):
    if key == "pinch":
        from magic_art import decorate

        return decorate(key, nodes, paint, cylinder)
    ceramic = paint("Pearl white", (0.58, 0.636, 0.72), 0.48, 0.27)
    silver = paint("Brushed alloy", (0.43, 0.48, 0.54), 0.88, 0.24)
    dark = paint("Matte graphite", (0.037, 0.049, 0.076), 0.42, 0.34)
    trim = paint("Joint rings", (0.012, 0.017, 0.025), 0.31, 0.32)
    visor = paint("Visor", (0.003, 0.009, 0.021), 0.31, 0.13)
    copper = paint("Connector", (0.58, 0.166, 0.075), 0.82, 0.22)
    glow = paint("Interface lights", (0.044, 0.65, 0.94), 0.14, 0.21)
    bsdf = glow.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Emission Color"].default_value = (0.015, 0.72, 1.0, 1.0)
    bsdf.inputs["Emission Strength"].default_value = 2.9

    def style(name):
        if "灯" in name:
            return glow
        if "银" in name:
            return silver
        if "铜" in name:
            return copper
        if "灰" in name:
            return dark
        if "黑色面罩" in name:
            return visor
        if "黑" in name:
            return trim
        return ceramic

    for link in ET.parse(ENGINE / "urdf/serial_t800pro.urdf").findall("link"):
        name = link.get("name")
        if (
            name not in nodes
            or name == "LINK_WRIST_ROLL_R"
            or (name == "LINK_WRIST_ROLL_L" and "left_hand_C_MC" in nodes)
        ):
            continue
        shape = link.find("visual/geometry/mesh")
        if shape is None or name.startswith("LINK_O2S"):
            continue
        f = (ENGINE / shape.get("filename")).with_suffix(".obj")
        # Resolve face groups from the source. Several OBJ files reference
        # legacy MTLs that are absent in the official package.
        raw = f.read_text().splitlines()
        keys = list(dict.fromkeys(x[7:] for x in raw if x.startswith("usemtl ")))
        tmp = ROOT / ".cache/t800"
        tmp.mkdir(parents=True, exist_ok=True)
        staging = tmp / (name + ".obj")
        mtl = tmp / (name + ".mtl")
        aliases = {k: f"paint{j}" for j, k in enumerate(keys)}

        def convert(line, mtl=mtl, aliases=aliases):
            if line.startswith("mtllib "):
                return "mtllib " + mtl.name
            if line.startswith("usemtl "):
                return "usemtl " + aliases[line[7:]]
            return line

        mtl.write_text(
            "".join(f"newmtl {v}\nKd 0.55 0.65 0.72\n\n" for v in aliases.values())
        )
        staging.write_text("\n".join(map(convert, raw)) + "\n")
        b.ops.wm.obj_import(
            filepath=str(staging), forward_axis="Y", up_axis="Z", global_scale=10
        )
        for obj in list(b.context.selected_objects):
            obj.parent = nodes[name]
            for slot in obj.material_slots:
                tag = slot.material.name.split(".")[0] if slot.material else ""
                if tag.startswith("paint"):
                    slot.material = style(keys[int(tag[5:])])
                else:
                    slot.material = ceramic
            if not obj.material_slots:
                obj.data.materials.append(ceramic)
        b.ops.object.shade_smooth_by_angle(angle=radians(43))
    # The axis of the sleeve is the fitted palm +Z. Lengths agree with the collision model.
    if "left_hand_C_MC" in nodes:
        for side in ("left", "right"):
            hand = nodes[side + "_hand_C_MC"]
            cylinder(hand, -27.5, 6.0, 48.0, dark, 0.48)
            cylinder(hand, -1.75, 22.0, 3.5, silver, 0.45)
    else:
        hand = nodes["right_hand_C_MC"]
        cylinder(hand, -32.0, 13.0, 48.0, dark, 0.95)
        cylinder(hand, -4.0, 22.0, 8.0, silver, 1.1)
        cylinder(hand, -17.0, 13.6, 4.0, glow, 0.35)
        cylinder(hand, -9.4, 15.5, 2.6, trim, 0.4)
    if key in (
        "rise",
        "guidedrise",
        "pinch",
        "drop",
        "leveldrop",
        "catchdrop",
        "dualleft",
        "dualright",
        "passleft",
        "roundtrip",
        "passright",
        "lowdrop",
        "peekdrop",
        "widedrop",
        "palmdrop",
        "wristdrop",
        "delayed",
        "wristrise",
        "cups",
        "nailpick",
        "edgepick",
        "scanpick",
    ):
        from magic_art import decorate

        decorate(key, nodes, paint, cylinder)
    elif key in PROFILES:
        from chop_art import decorate

        decorate(nodes, paint, cylinder, key)
    elif key == "pen":
        from stage_art import pen

        pen(nodes["pen"], paint, cylinder)
    elif key in ("toss", "walk"):
        from stage_art import coin

        coin(nodes["coin"], paint, cylinder)
    elif key in ("apple", "ball"):
        from surface import decorate

        decorate(key, nodes["item"], paint)
    elif key == "poker":
        from card_art import cards

        parents = {}
        for name in ("red", "black"):
            ob = b.data.objects.new(name + " ink", None)
            b.context.scene.collection.objects.link(ob)
            ob.parent = nodes[name]
            ob.rotation_euler[2] = -np.pi * 0.5
            ob.scale = (63.5 / 63, 88.9 / 88, 0.32 / 1.2)
            parents[name] = ob
        cards(parents, paint)


def optics(key, cam, scene, view, light):
    for obj in list(scene.objects):
        if obj.type == "LIGHT":
            obj.hide_render = True
    light((9, -6, 23), 3800, 8, (0.91, 0.95, 1.0), (1, -1, 12))
    light((13, 7, 15), 2100, 7, (1.0, 0.88, 0.72), (3, 0, 13))
    light((-4, 6, 22), 3850, 7, (0.61, 0.76, 1.0), (0, 0, 13))
    light((0, -10, 14), 1600, 6, (0.34, 0.57, 1.0), (1, 0, 12))
    light((6, -3, 21), 560, 3.5, (1.0, 0.96, 0.91), (5, -2, 13))
    scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.38
    # Thin curved sweep avoids a horizon line.
    vertices = []
    levels = [(25.0, 0.0), (-2.0, 0.0)]
    for t in np.linspace(0.0, np.pi / 2, 48)[1:]:
        levels.append((-2 - 1.3 * np.sin(t), 1.3 * (1.0 - np.cos(t))))
    levels.append((-3.3, 6.0))
    for x, z in levels:
        for y in (-30, 30):
            vertices.append((10 * x, 10 * y, 10 * z - 0.006))
    faces = [(i, i + 1, i + 3, i + 2) for i in range(0, len(vertices) - 2, 2)]
    mesh = b.data.meshes.new("sweep")
    mesh.from_pydata(vertices, [], faces)
    panel = b.data.objects.new("cyclorama", mesh)
    if view in ("flank", "operate", "insidearm"):
        panel.rotation_euler.z = radians(-74.0)
    scene.collection.objects.link(panel)
    mat = b.data.materials.new("backdrop")
    mat.use_nodes = True
    main = mat.node_tree.nodes["Principled BSDF"]
    main.inputs["Base Color"].default_value = (0.023, 0.04, 0.073, 1)
    main.inputs["Roughness"].default_value = 0.9
    panel.data.materials.append(mat)
    if key in (
        "rise",
        "guidedrise",
        "pinch",
        "drop",
        "leveldrop",
        "catchdrop",
        "dualleft",
        "dualright",
        "passleft",
        "roundtrip",
        "passright",
        "lowdrop",
        "peekdrop",
        "widedrop",
        "palmdrop",
        "wristdrop",
        "delayed",
        "wristrise",
        "cups",
        "nailpick",
        "edgepick",
        "scanpick",
    ):
        from magic_art import VIEWS

        at, eye, width = VIEWS[key][view]
        panel.rotation_euler.z = np.arctan2(eye[1] - at[1], eye[0] - at[0])
    elif key in PROFILES:
        from chop_views import VIEWS

        at, eye, width = VIEWS[view]
    elif view == "wide":
        if key == "pen":
            at = (0.016, -0.123, 1.454)
            eye = (2.21, 0.055, 1.67)
            width = 1.48
        elif key == "poker":
            at = (0.135, -0.048, 1.395)
            eye = (1.74, 0.29, 1.75)
            width = 1.355
        elif key == "toss":
            at = (0.161, -0.125, 1.314)
            eye = (2.18, 0.223, 1.6)
            width = 1.795
        elif key == "walk":
            at = (0.18, -0.115, 1.365)
            eye = (1.86, 0.464, 1.93)
            width = 1.61
        else:
            at = (0.16, -0.109, 1.313)
            eye = (1.92, 0.49, 1.676)
            width = 1.776
    elif view == "body":
        at = (0.07, -0.083, 0.944)
        eye = (3.54, -0.56, 1.46)
        width = 3.59
    elif view == "rear":
        at = (0.496, -0.088, 1.44)
        eye = (-0.31, -0.71, 1.83)
        width = 0.47
    elif key == "poker":
        at = (0.531, -0.073, 1.426)
        eye = (1.74, 0.29, 1.75)
        width = 0.434
    elif key == "pen":
        at = (0.215, -0.306, 1.648)
        eye = (0.599, 0.783, 2.06)
        width = 0.668
    elif key == "walk":
        at = (0.568, -0.192, 1.397)
        eye = (1.28, -0.483, 2.45)
        width = 0.524
    elif key == "toss":
        at = (0.555, -0.312, 1.164)
        eye = (0.924, 0.724, 1.54)
        width = 0.51
    else:
        at = (0.519, -0.268, 1.218)
        eye = (1.32, 0.47, 2.23)
        width = 0.684
    cam.location = Vector(eye) * 10.0
    cam.rotation_euler = (
        (Vector(at) * 10 - cam.location).to_track_quat("-Z", "Y").to_euler()
    )
    cam.data.lens = 36.0 * (Vector(eye) - Vector(at)).length / width
    cam.data.shift_x = 0.0
    return Quaternion((1, 0, 0, 0))
