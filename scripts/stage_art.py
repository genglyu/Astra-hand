"""Decorations local to simulated rigid bodies. Coordinates in mm, Blender scene 10:1."""

from math import cos, pi, sin

import bpy as b
import numpy as np
from mathutils import Matrix, Quaternion, Vector


def bevel(obj, r):
    if r:
        mod = obj.modifiers.new("soft edge", "BEVEL")
        mod.segments = 4
        mod.width = 0.01 * r
        mod.harden_normals = True
        obj.modifiers.new("normals", "WEIGHTED_NORMAL")
    return obj


def shape(parent, xy, z, h, material, r=0):
    n = len(xy)
    verts = [
        (0.01 * x, 0.01 * y, 0.01 * a) for a in (z - h / 2, z + h / 2) for x, y in xy
    ]
    faces = [list(range(n - 1, -1, -1)), list(range(n, n + n))]
    faces.extend([(i, (i + 1) % n, (i + 1) % n + n, i + n) for i in range(n)])
    mesh = b.data.meshes.new("stamp")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = b.data.objects.new("stamp", mesh)
    b.context.scene.collection.objects.link(obj)
    obj.data.materials.append(material)
    obj.parent = parent
    return bevel(obj, r)


def block(parent, center, size, mat, r=0):
    x, y, z = center
    w, h, t = size
    outline = [
        (x + i * w * 0.5, y + j * h * 0.5)
        for i, j in [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    ]
    return shape(parent, outline, z, t, mat, r)


def ray(parent, angle, lo, hi, width, z, mat):
    e = np.array([cos(angle), sin(angle)])
    v = np.array([-e[1], e[0]]) * (width / 2)
    return shape(
        parent, [lo * e - v, hi * e - v, hi * e + v, lo * e + v], z, 0.035, mat, 0.01
    )


def coin(parent, paint, cylinder):
    gold = paint("Amber gold", (0.97, 0.51, 0.071), 0.71, 0.23)
    pale = paint("Gold highlights", (1.0, 0.83, 0.43), 0.54, 0.26)
    back = paint("Dark blue enamel", (0.018, 0.115, 0.35), 0.34, 0.18)
    face = paint("Vermilion enamel", (0.54, 0.056, 0.011), 0.38, 0.27)
    dark = paint("Edge milling", (0.29, 0.12, 0.03), 0.61, 0.27)
    cylinder(parent, 0.0, 15.79, 2.83, gold, 0.31)
    for s, mat in [(1, face), (-1, back)]:
        cylinder(parent, s * 1.408, 13.94, 0.039, mat, 0.014)
        cylinder(parent, s * 1.429, 11.73, 0.018, pale)
        cylinder(parent, s * 1.439, 11.41, 0.015, mat)
        for j in range(40):
            ang = j * 2 * pi / 40
            ray(
                parent, ang, 12.27, 13.53 if j % 5 == 0 else 13.0, 0.39, s * 1.437, pale
            )
    for j in range(36):
        ray(parent, j * pi / 18, 15.65, 15.811, 0.39, 0.0, dark).scale.z = 46.0
    # Contrasting radial sun and five-point star make the two faces legible while rolling.
    cylinder(parent, 1.465, 5.14, 0.056, pale, 0.025)
    for j in range(12):
        a = j * pi / 6
        A = np.array([cos(a), sin(a)])
        N = np.array([-A[1], A[0]])
        shape(
            parent,
            [6.1 * A - 1.07 * N, 10.35 * A, 6.1 * A + 1.07 * N],
            1.47,
            0.065,
            pale,
            0.02,
        )
    points = []
    for j in range(10):
        a = pi / 2 + j * pi / 5
        radius = 10.3 if j % 2 == 0 else 4.15
        points.append((radius * cos(a), radius * sin(a)))
    shape(parent, points, -1.464, 0.055, pale, 0.02)


def toy(parent, paint):
    grip = paint("Grip", (0.021, 0.047, 0.119), 0.16, 0.39)
    blue = paint("Ocean", (0.01, 0.089, 0.32), 0.18, 0.41)
    warm = paint("Foam trim", (1.0, 0.27, 0.006), 0.1, 0.32)
    cyan = paint("Foam", (0.017, 0.70, 0.81), 0.13, 0.38)
    ivory = paint("Ink", (0.86, 0.97, 0.93), 0.16, 0.29)
    handle = [(-7, -69), (7, -69), (8, -65), (8, -9), (-8, -9), (-8, -65)]
    outline = [
        (-11, -9),
        (11, -9),
        (16, 7),
        (14, 44),
        (8, 70),
        (5, 74),
        (-5, 74),
        (-8, 70),
        (-14, 44),
        (-16, 7),
    ]
    shape(parent, handle, 0.0, 8.0, grip, 1.85)
    shape(parent, outline, 0.0, 8.0, cyan, 2.6)
    for y in range(-62, -12, 7):
        block(parent, (0, y, 0), (16.05, 3.2, 8.08), blue, 1.42)
    block(parent, (0, -11, 0), (18, 6.5, 8.22), warm, 1.62)
    block(parent, (0, -66, 0), (15.1, 5.0, 8.15), warm, 1.83)
    for s in [-1, 1]:
        z = 4.01 * s
        shape(parent, [(-9, -4), (9, -4), (11, 4), (0, 13), (-11, 4)], z, 0.055, blue)
        for y in [11, 19, 27]:
            shape(
                parent,
                [
                    (-8, y - 3),
                    (0, y + 2),
                    (8, y - 3),
                    (8, y + 1),
                    (0, y + 6),
                    (-8, y + 1),
                ],
                z,
                0.039,
                ivory if y == 27 else blue,
            )
        block(parent, (0, 59, z), (14.0, 5.0, 0.044), warm)
        block(parent, (0, 65, z), (12.0, 2.0, 0.044), ivory)


def pen(parent, paint, cylinder):
    from spin_camera import BAND_WIDTH_MM, BANDS_MM, RAILS, TINTS

    base = paint("Satin graphite", (0.055, 0.073, 0.09), 0.44, 0.29)
    cylinder(parent, 0, 6.0, 142.0, base, 5.95)
    for j, (z, color) in enumerate(zip(BANDS_MM, TINTS)):
        tint = paint("Axial code " + str(j), 0.012 + 0.92 * color, 0.1, 0.29)
        cylinder(parent, z, 6.045, BAND_WIDTH_MM, tint, 0.05)
    for j, color in enumerate(RAILS):
        tint = paint("Roll code " + str(j), 0.008 + 0.89 * color, 0.1, 0.28)
        a = j * pi * 0.5
        for z in [-51.5, -35.0, 35.0, 51.5]:
            b.ops.mesh.primitive_cube_add(size=1.0)
            obj = b.context.object
            obj.parent = parent
            obj.location = (0.060 * cos(a), 0.060 * sin(a), z * 0.01)
            obj.rotation_euler[2] = a
            obj.scale = (0.0011, 0.0184, 0.08)
            obj.data.materials.append(tint)


def decorate(key, nodes, paint, cylinder):
    if key.startswith(("snap", "poker")):
        from snap_art import paint_cards

        paint_cards(key, nodes, paint)
    elif key in ("walk", "toss"):
        coin(nodes["coin"], paint, cylinder)
    elif key == "prop":
        toy(nodes["prop"], paint)
    elif key.startswith("orbit"):
        pen(nodes["pen"], paint, cylinder)
    else:
        from card_art import cards

        cards(nodes, paint)


def camera_view(key, camera, view):
    rot = Quaternion((0, 1, 0), -pi * 0.5)
    if key.startswith(("snap", "poker")):
        from snap_art import setup

        return setup(key, camera)
    if key == "walk":
        rot = Matrix(
            ((0, -1, 0), (sin(0.3), 0, cos(0.3)), (-cos(0.3), 0, sin(0.3)))
        ).to_quaternion()
        aim = (0.0, 1.075, 0.31)
        side = (0.29, -0.85, 1.35) if view == 0 else (0.15, -0.4, 1.75)
        width = 2.72 if view == 0 else 1.72
    elif key == "toss":
        aim = (-1.22, 0.15, 0.574)
        side = (0.28, -1.0, 0.437) if view == 0 else (-0.5, 1.0, 0.55)
        width = 3.61
    elif key == "prop":
        aim = (-1.15, 0.075, 0.922)
        side = (-1.72, -0.84, 0.41) if view == 0 else (1.0, 1.0, 0.85)
        width = 5.48
    elif key.startswith("orbit"):
        rot = Quaternion((0, 1, 0), 0.0)
        aim = (0.13, -0.04, 1.20) if key != "orbit_side" else (0.13, 0.08, 1.32)
        side = (0.57, -0.79, 0.42) if view == 0 else (0.60, 0.76, 0.38)
        width = 4.34
    else:
        from card_art import framing

        aim, side, width, rot = framing(view)
    camera.data.lens = 78
    camera.data.shift_x = 0.0
    camera.location = Vector(aim) + Vector(side).normalized() * (
        width * camera.data.lens / 36.0
    )
    camera.rotation_euler = (
        (Vector(aim) - camera.location).to_track_quat("-Z", "Y").to_euler()
    )
    return rot
