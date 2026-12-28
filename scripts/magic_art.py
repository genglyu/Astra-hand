"""Prop meshes use a single set of measured contact dimensions in millimetres."""

import json
from pathlib import Path

import bpy as b
import numpy as np

CACHE = Path(__file__).resolve().parents[1] / ".cache/magic"
CARD_VIEWS = {
    "close": ((0.459, -0.118, 1.249), (1.49, 0.024, 1.388), 0.317),
    "rear": ((0.451, -0.112, 1.25), (0.18, 0.004, 1.364), 0.318),
    "back": ((0.451, -0.112, 1.25), (0.05, 0.353, 1.445), 0.335),
    "face": ((0.46, -0.109, 1.244), (1.588, 0.388, 1.251), 0.368),
    "wide": ((0.201, -0.093, 1.346), (1.975, 0.71, 1.668), 1.441),
}
VIEWS = {"rise": CARD_VIEWS, "guidedrise": CARD_VIEWS, "wristrise": CARD_VIEWS}
VIEWS["drop"] = {
    "close": ((0.433, -0.016, 1.354), (1.53, -0.155, 2.27), 0.576),
    "front": ((0.437, -0.008, 1.351), (1.63, 0.24, 2.72), 0.557),
    "wide": ((0.225, 0.0, 1.377), (1.91, 0.42, 1.83), 1.41),
    "tip": ((0.455, -0.064, 1.348), (1.036, -0.385, 2.228), 0.187),
    "inside": ((0.415, -0.092, 1.322), (-0.12, -0.19, 2.33), 0.321),
    "top": ((0.44, -0.01, 1.343), (0.74, 0.13, 2.672), 0.592),
}
VIEWS["pinch"] = {
    "close": ((-0.012, 0.0, 1.294), (0.38, -0.234, 1.393), 0.218),
    "side": ((-0.005, 0.0, 1.298), (0.543, -0.056, 1.38), 0.193),
    "front": ((-0.008, 0.0, 1.294), (0.076, -0.556, 1.40), 0.220),
    "wide": ((-0.058, 0.0, 1.316), (0.178, -0.517, 1.47), 0.329),
    "edge": ((-0.022, 0.0, 1.338), (0.03, -0.358, 1.378), 0.083),
    "tip": ((0.0, 0.0, 1.302), (0.422, -0.022, 1.384), 0.090),
}
VIEWS["leveldrop"] = VIEWS["drop"]
VIEWS["wristdrop"] = VIEWS["delayed"] = VIEWS["lowdrop"] = VIEWS["catchdrop"] = VIEWS[
    "peekdrop"
] = VIEWS["widedrop"] = VIEWS["palmdrop"] = {
    **VIEWS["drop"],
    "body": ((0.195, -0.015, 1.415), (1.85, 0.58, 1.655), 1.43),
    "unit": ((0.402, -0.061, 1.284), (0.62, 1.032, 1.926), 0.293),
    "base": ((0.380, -0.075, 1.252), (0.733, 0.626, 2.036), 0.178),
    "hold": ((0.392, -0.172, 1.245), (0.501, 0.848, 1.61), 0.30),
    "plate": ((0.391, -0.17, 1.221), (0.906, 0.553, 2.418), 0.308),
    "glance": ((0.401, -0.167, 1.253), (0.535, 0.458, 2.416), 0.28),
}
for key, side in (("dualleft", 1.0), ("dualright", -1.0)):
    VIEWS[key] = {
        "body": ((0.21, 0.0, 1.407), (2.03, -side * 0.39, 1.775), 1.39),
        "close": ((0.432, 0.0, 1.334), (1.54, 0.16 * side, 2.443), 0.644),
        "tip": ((0.459, 0.069 * side, 1.321), (0.93, 0.78 * side, 2.36), 0.332),
        "top": ((0.419, 0.0, 1.346), (0.55, -0.1 * side, 2.7), 0.733),
        "plate": ((0.441, 0.0, 1.28), (1.0, 0.13 * side, 2.58), 0.71),
        "wide": ((0.13, 0.0, 0.965), (3.1, -side * 1.2, 1.59), 3.75),
    }
for key, side in (("passleft", 1.0), ("passright", -1.0)):
    VIEWS[key] = {
        "body": ((0.235, 0.0, 1.40), (2.1, -side * 0.32, 1.84), 1.38),
        "close": ((0.442, 0.022 * side, 1.32), (0.66, 1.05 * side, 1.977), 0.462),
        "tip": ((0.441, -0.001 * side, 1.318), (0.66, 1.05 * side, 1.977), 0.192),
        "front": ((0.441, -0.001 * side, 1.318), (1.48, 0.05 * side, 1.57), 0.315),
        "top": ((0.441, 0.03 * side, 1.325), (1.19, -0.19 * side, 2.41), 0.51),
        "side": ((0.441, -0.001 * side, 1.318), (0.915, 1.06 * side, 1.48), 0.278),
        "wide": ((0.13, 0.0, 0.965), (3.1, -side * 1.2, 1.59), 3.75),
    }
VIEWS["roundtrip"] = {
    **VIEWS["passleft"],
    "close": ((0.447, 0.02, 1.319), (0.942, 1.139, 1.51), 0.348),
    "angle": ((0.447, 0.02, 1.319), (0.889, 1.081, 1.676), 0.364),
}
VIEWS["cups"] = {
    "front": ((0.47, -0.29, 1.186), (1.105, -1.385, 1.632), 0.39),
    "closer": ((0.47, -0.29, 1.187), (1.101, -1.382, 1.424), 0.36),
    "thumb": ((0.47, -0.29, 1.191), (0.855, -1.264, 1.784), 0.425),
    "wide": ((0.224, -0.160, 1.323), (1.949, -0.825, 1.786), 1.71),
    "behind": ((0.47, -0.29, 1.185), (-0.06, 0.606, 1.568), 0.399),
}
VIEWS["nailpick"] = {
    "action": ((0.403, -0.271, 1.105), (0.699, -1.472, 1.536), 0.302),
    "front": ((0.41, -0.274, 1.118), (0.654, -1.54, 1.427), 0.276),
    "back": ((0.41, -0.273, 1.116), (0.514, 0.782, 1.526), 0.289),
    "low": ((0.41, -0.29, 1.104), (0.605, -1.22, 1.226), 0.226),
    "side": ((0.41, -0.274, 1.118), (1.416, -0.666, 1.587), 0.29),
    "tip": ((0.407, -0.316, 1.077), (0.416, -1.12, 1.219), 0.102),
    "wide": ((0.201, -0.127, 1.285), (1.733, -1.13, 1.641), 1.612),
}
VIEWS["scanpick"] = {
    **VIEWS["nailpick"],
    "survey": ((0.381, -0.28, 1.163), (0.682, -1.578, 1.768), 0.501),
}
VIEWS["edgepick"] = {
    "front": ((0.382, -0.37, 1.058), (0.325, -1.486, 1.294), 0.298),
    "slant": ((0.38, -0.37, 1.058), (-0.055, -1.491, 1.54), 0.302),
    "over": ((0.395, -0.369, 1.053), (0.183, -0.825, 2.245), 0.315),
    "end": ((0.38, -0.37, 1.053), (-0.5, 0.544, 1.463), 0.296),
    "tip": ((0.413, -0.342, 1.041), (0.41, -1.536, 1.225), 0.118),
    "wide": ((0.284, -0.19, 1.29), (1.523, -1.573, 1.701), 1.72),
}


def mesh(parent, name, vertices, faces, material):
    model = b.data.meshes.new(name)
    model.from_pydata((np.array(vertices) * 0.01).tolist(), [], faces)
    ob = b.data.objects.new(name, model)
    b.context.scene.collection.objects.link(ob)
    ob.parent = parent
    model.materials.append(material)
    return ob


def box(parent, name, p, h, material, bevel=0.0):
    v = np.array(
        [
            [-1, -1, -1],
            [1, -1, -1],
            [1, 1, -1],
            [-1, 1, -1],
            [-1, -1, 1],
            [1, -1, 1],
            [1, 1, 1],
            [-1, 1, 1],
        ]
    )
    faces = [
        (4, 5, 6, 7),
        (0, 3, 2, 1),
        (0, 1, 5, 4),
        (1, 2, 6, 5),
        (2, 3, 7, 6),
        (3, 0, 4, 7),
    ]
    ob = mesh(parent, name, v * h + p, faces, material)
    if bevel:
        mod = ob.modifiers.new("Edge", "BEVEL")
        mod.width = bevel * 0.01
        mod.segments = 4
        mod.harden_normals = True
        ob.modifiers.new("Crisp edges", "WEIGHTED_NORMAL")
    return ob


def texture(paint, name):
    mat = paint(name, (1.0, 1.0, 1.0), 0.0, 0.52)
    nodes = mat.node_tree.nodes
    own = nodes.new("ShaderNodeTexImage")
    own.image = b.data.images.load(str(CACHE / (name + ".png")), check_existing=True)
    own.extension = "EXTEND"
    mat.node_tree.links.new(
        own.outputs["Color"], nodes["Principled BSDF"].inputs["Base Color"]
    )
    return mat


def print_faces(ob, inks, start=0.0, end=1.0):
    uv = ob.data.uv_layers.new(name="Sheet")
    for j, mat in enumerate(inks):
        ob.data.materials.append(mat)
        poly = ob.data.polygons[j]
        poly.material_index = j + 1
        for k in poly.loop_indices:
            i = ob.data.loops[k].vertex_index % 4
            uv.data[k].uv = ((i in (1, 2)) != bool(j), start if i in (0, 1) else end)


def playing_card(nodes, paint, data, which="card"):
    paper = paint("Cut edge", (0.95, 0.855, 0.70), 0.0, 0.56)
    inks = texture(paint, "ace"), texture(paint, "verso")
    if "second" in data and which == "card":
        inks = inks[::-1]
    elif which == "second":
        inks = inks[0], texture(paint, "case")
    w, h, t = data["stock"]["card_mm"]
    n = len(data[which])
    for i, name in enumerate(data[which]):
        ob = box(
            nodes[name],
            "Card stock",
            [0.0, 0.0, 0.0],
            [w / 2, h / (n * 2), t / 2],
            paper,
        )
        print_faces(ob, inks, i / n, (i + 1) / n)


def deck(nodes, paint, parts):
    blue = paint("Linen case", (0.007, 0.029, 0.095), 0.04, 0.39)
    foil = paint("Gold foil", (0.96, 0.63, 0.223), 0.76, 0.35)
    ivory = paint("Edges", (0.928, 0.833, 0.702), 0.0, 0.54)
    parent = nodes["packet"]
    for name, (p, h) in parts.items():
        obj = box(parent, name, p, h, blue, 0.11 if name == "faces" else 0.065)
        if name == "faces":
            print_faces(obj, [texture(paint, "case")])
            # Edge detail is visible at the open end of the box.
            box(
                parent,
                "Pack edge",
                [0.0, p[1] + h[1] + 0.002, p[2] - 0.19],
                [31.7, 0.002, h[2] - 0.27],
                ivory,
            )
            for i in range(1, 55):
                box(
                    parent,
                    "Page",
                    [0.0, p[1] + h[1] + 0.005, p[2] - h[2] + i * 0.2],
                    [31.65, 0.001, 0.01],
                    blue,
                )
            for side in (-1, 1):
                for e in (-40.8, -39.0, 39.0, 40.8):
                    box(
                        parent,
                        "Gilt edge",
                        [side * (h[0] + 0.002), e, p[2]],
                        [0.003, 0.24, h[2] - 0.08],
                        foil,
                    )
    for y in (-42.8, 43.55):
        box(parent, "Gilt border", [0.0, y, -0.645], [30.0, 0.26, 0.006], foil)
    for x in (-30.0, 30.0):
        box(parent, "Gilt border", [x, 0.375, -0.645], [0.26, 43.175, 0.006], foil)


def brass(parent, paint, cylinder, points):
    """Actual polygonal bevel and face, with a shallow decorative compass rose."""
    gold = paint("Satin brass", (0.964, 0.51, 0.074), 0.70, 0.285)
    bright = paint("Burnished rim", (0.99, 0.775, 0.327), 0.76, 0.22)
    shade = paint("Mint recess", (0.426, 0.152, 0.011), 0.63, 0.38)
    v = np.asarray(points)
    n = len(v) // 4
    faces = [tuple(reversed(range(n))), tuple(range(n, 2 * n))]
    for i, j in [(0, 2), (2, 3), (3, 1)]:
        for a in range(n):
            c = (a + 1) % n
            faces.append((i * n + a, i * n + c, j * n + c, j * n + a))
    ob = mesh(parent, "Coin", v, faces, gold)
    ob.data.materials.append(bright)
    for face in list(ob.data.polygons)[2:]:
        face.material_index = 1
    h = np.max(v[:, 2])
    for s in (-1.0, 1.0):
        cylinder(parent, s * (h + 0.002), 12.19, 0.006, shade)
        cylinder(parent, s * (h + 0.005), 11.83, 0.006, bright)
        cylinder(parent, s * (h + 0.008), 11.18, 0.006, gold)
        # Radial tick marks are superficial relief, under 20 microns.
        for count, a0, a1, width, mat in [
            (40, 12.48, 13.09, 0.22, shade),
            (20, 9.88, 10.69, 0.29, bright),
        ]:
            vv = []
            ff = []
            for i in range(count):
                a = 2 * np.pi * i / count
                e = np.r_[np.cos(a), np.sin(a)]
                side = width * np.r_[-e[1], e[0]] / 2
                start = len(vv)
                order = np.arange(start, start + 4)
                ff.append(tuple(order if s > 0 else order[::-1]))
                vv.extend(
                    np.r_[p, s * (h + 0.012)]
                    for p in [
                        a0 * e - side,
                        a1 * e - side,
                        a1 * e + side,
                        a0 * e + side,
                    ]
                )
            mesh(parent, "Dial", vv, ff, mat)
        for offset, rad, z, mat in [
            (0.0, 9.07, 0.013, shade),
            (0.17, 7.4, 0.015, bright),
        ]:
            a = np.arange(16) * np.pi / 8 + offset
            r = rad * np.tile([1.0, 0.335, 0.686, 0.335], 4)
            vertices = np.c_[r * np.cos(a), r * np.sin(a), np.full(16, s * (h + z))]
            mesh(parent, "Relief", vertices, [tuple(range(16))[:: int(s)]], mat)
        cylinder(parent, s * (h + 0.015), 1.78, 0.006, gold)


def sensor(parent, paint, cylinder, data):
    from mathutils import Matrix, Vector

    start, center, lens = np.array(data["parts"])
    A = np.array(data["orientation"])
    shell = paint("Housing", (0.006, 0.36, 0.321), 0.37, 0.24)
    glass = paint("Lens glass", (0.005, 0.032, 0.078), 0.56, 0.085)
    metal = paint("Rim", (0.065, 0.103, 0.157), 0.79, 0.27)
    silver = paint("Retainer", (0.72, 0.83, 0.92), 0.87, 0.265)

    def place(ob, position, rotation):
        ob.location = Vector(position * 0.01)
        ob.rotation_mode = "QUATERNION"
        ob.rotation_quaternion = rotation

    q = Matrix(A).to_quaternion()
    stem = cylinder(
        parent,
        0.0,
        data.get("radius", 3.0),
        np.linalg.norm(center - start),
        metal,
        0.26,
    )
    place(stem, (start + center) / 2, Vector(center - start).to_track_quat("Z", "Y"))
    place(
        box(parent, "Camera", [0.0, 0.0, 0.0], [7.0, 7.0, 5.0], shell, 1.1), center, q
    )
    for z, r, h, mat in [
        (0.0, 4.5, 2.9, metal),
        (1.325, 4.0, 0.225, silver),
        (1.41, 3.65, 0.08, glass),
    ]:
        place(cylinder(parent, 0.0, r, h, mat, 0.08), lens + A[:, 2] * z, q)
    for i in (-1, 1):
        for j in (-1, 1):
            place(
                cylinder(parent, 0.0, 0.64, 0.16, silver, 0.07),
                center + A @ np.r_[i * 5.0, j * 5.0, 5.0],
                q,
            )


def decorate(key, nodes, paint, cylinder):
    data = json.loads((CACHE / (key + "_data.json")).read_text())
    if "nails" in data:
        resin = paint("Honey resin", (0.988, 0.492, 0.148), 0.16, 0.24)
        for part, (p, q) in data["nails"].items():
            nail = mesh(nodes[part], "Nail", p, q, resin)
            for face in nail.data.polygons:
                face.use_smooth = True
    if "table" in data:
        from mathutils import Quaternion

        t = data["table"]
        base = b.data.objects.new("Table", None)
        b.context.scene.collection.objects.link(base)
        base.rotation_mode = "QUATERNION"
        base.rotation_quaternion = Quaternion(t["quat"])
        base.location = np.array(t["pos"]) * 10.0
        x, y, z = t["half_mm"]
        mat = paint("Slate", (0.019, 0.083, 0.101), 0.015, 0.61)
        wood = paint("Walnut", (0.125, 0.055, 0.027), 0.095, 0.322)
        box(base, "Surface", [0, 0, z - 1.5], [x, y, 1.5], mat, 0.25)
        box(base, "Edge", [0, 0, -1.5], [x, y, z - 1.5], wood, 1.25)
        for i in [-1, 1]:
            for j in [-1, 1]:
                box(
                    base,
                    "Leg",
                    [i * (x - 41), j * (y - 42), -z - 512],
                    [15, 15, 512],
                    wood,
                    3.0,
                )
    for camera in data.get("cameras", ()):
        sensor(nodes[camera["name"]], paint, cylinder, camera)
    if "camera" in data:
        camera = data["camera"]
        sensor(nodes[camera["name"]], paint, cylinder, camera)
    if "light_guides" in data:
        from mathutils import Vector

        guides = data["light_guides"]
        support = nodes[guides["name"]]
        coating = paint("Optical mounts", (0.013, 0.44, 0.386), 0.38, 0.24)
        glass = paint("Fiber windows", (0.016, 0.028, 0.036), 0.28, 0.11)
        for name, point, size in guides["boxes"]:
            box(support, name, point, size, coating, 0.1)
        for x, z, a, c in guides["lanes"]:
            for y in (a, c):
                window = cylinder(support, 0.0, 0.295, 0.03, glass, 0.02)
                window.location = Vector([x * 0.01, y * 0.01, z * 0.01])
                window.rotation_mode = "QUATERNION"
                window.rotation_quaternion = Vector([0.0, 1.0, 0.0]).to_track_quat(
                    "Z", "X"
                )
    if "vessel" in data:
        cups(nodes, paint, cylinder, data["vessel"])
    if "rim" in data:
        brass(nodes["token"], paint, cylinder, data["rim"])
    if "packet" in data:
        deck(nodes, paint, data["packet"])
    if "card" in data:
        playing_card(nodes, paint, data)
    if "second" in data:
        playing_card(nodes, paint, data, "second")
        mount = nodes["right_hand_C_MC"]
        cylinder(mount, -7, 25.0, 14.0, paint("Ring", (0.15, 0.22, 0.29), 0.85), 1.0)
        cylinder(
            mount, -17.0, 27.0, 7.0, paint("Clamp", (0.022, 0.034, 0.068), 0.75), 0.6
        )
        cylinder(
            mount, -23.0, 25.0, 5.0, paint("Adapter", (0.08, 0.46, 0.73), 0.2), 0.5
        )
        cylinder(
            mount,
            -198.0,
            24.0,
            346.0,
            paint("Fixed support", (0.059, 0.082, 0.115), 0.28),
            1.25,
        )


def cups(nodes, paint, cylinder, shape):
    """An open frustum with a continuous inner wall. Bands are surface colors."""
    from mathutils import Matrix

    n = shape["facets"]
    h = shape["height"]
    inside = shape["inside"]
    gold = paint("Gold line", (0.933, 0.558, 0.189), 0.75, 0.245)
    enamel = paint("Midnight blue satin", (0.025, 0.118, 0.279), 0.34, 0.295)
    lining = paint("Interior", (0.024, 0.06, 0.18), 0.12, 0.55)
    edge = paint("Glazed lip", (0.16, 0.43, 0.801), 0.49, 0.227)
    mat = paint("Deep green felt", (0.014, 0.081, 0.081), 0.01, 0.76)
    trim = paint("Dark wood edge", (0.069, 0.035, 0.019), 0.18, 0.33)
    scarlet = paint("Scarlet", (0.775, 0.016, 0.007), 0.0, 0.64)
    scarlet.node_tree.nodes["Principled BSDF"].inputs[
        "Sheen Weight"
    ].default_value = 0.15
    plate = b.data.objects.new("Table", None)
    b.context.scene.collection.objects.link(plate)
    plate.rotation_mode = "QUATERNION"
    plate.rotation_quaternion = Matrix(shape["axes"]).to_quaternion()
    plate.location = np.array(shape["table"]) * 10.0
    box(plate, "Felt", [0, 0, -1.5], [240, 200, 1.5], mat, 1.0)
    box(plate, "Wood", [0, 0, -15.5], [240, 200, 12.5], trim, 2.2)
    for x in [-212, 212]:
        for y in [-172, 172]:
            box(plate, "Foot", [x, y, -564], [16, 16, 536], trim, 2.2)
    for name in ("lower", "cover"):
        # Traverse the lip, outside, bottom and inner wall. Shift inwards
        # by the actual radial thickness on the complete inner surface.
        verts, faces, mats = [], [], []
        ring = np.arange(n) * 2.0 * np.pi / n + np.pi / n

        def add(z, wall, verts=verts, ring=ring):
            r = (shape["outer"] - shape["slope"] * z - wall) / np.cos(np.pi / n)
            verts.extend([[r * np.cos(t), r * np.sin(t), z] for t in ring])

        def bridge(j, k, material, faces=faces, mats=mats):
            for s in range(n):
                t = (s + 1) % n
                faces.append((j * n + s, j * n + t, k * n + t, k * n + s))
                mats.append(material)

        add(0.0, shape["wall"])
        for j, (z, material) in enumerate(
            [
                (0.0, 1),
                (1.2, 1),
                (2.0, 2),
                (3.3, 0),
                (3.75, 2),
                (h - 3.0, 0),
                (h - 2.4, 2),
                (h - 0.8, 0),
                (h, 1),
            ],
            1,
        ):
            add(z, 0.0)
            bridge(j - 1, j, material)
        faces.append(tuple(range(j * n, (j + 1) * n)))
        mats.append(0)
        add(inside, shape["wall"])
        faces.append(tuple(reversed(range((j + 1) * n, (j + 2) * n))))
        mats.append(3)
        bridge(j + 1, 0, 3)
        ob = mesh(nodes[name], "Open cup", verts, faces, enamel)
        for shade in (edge, gold, lining):
            ob.data.materials.append(shade)
        for poly, mi in zip(ob.data.polygons, mats):
            poly.material_index = mi
        mod = ob.modifiers.new("Polish", "BEVEL")
        mod.width = 0.0022
        mod.segments = 3
        mod.angle_limit = 0.21
        mod.harden_normals = True
        ob.modifiers.new("Normals", "WEIGHTED_NORMAL")
        # Two screen-printed circles on the solid outside of the base.
        for r, surface, z in ((20.0, gold, h + 0.001), (19.37, enamel, h + 0.004)):
            cylinder(nodes[name], z, r, 0.002, surface)
    for name in ("seen", "hidden"):
        b.ops.mesh.primitive_uv_sphere_add(
            segments=64, ring_count=40, radius=shape["ball"] * 0.01
        )
        obj = b.context.object
        obj.parent = nodes[name]
        obj.data.materials.append(scarlet)
        b.ops.object.shade_smooth()
