"""Blender materials for the chopstick trial. Units below are in millimeters."""

from pathlib import Path

import bpy as b
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]


def flat_section(parent, material, dimensions):
    """Match the rounded-square collision hull, including the short flat faces."""
    half, fillet, start, end = dimensions
    points = []
    for z in (start, end):
        for quadrant in range(4):
            for a in np.linspace(0, np.pi / 2, 5):
                x = half - fillet + fillet * np.cos(a)
                y = half - fillet + fillet * np.sin(a)
                for _ in range(quadrant):
                    x, y = -y, x
                points.append((x * 0.01, y * 0.01, z * 0.01))
    n = len(points) // 2
    faces = [tuple(reversed(range(n))), tuple(range(n, 2 * n))]
    for i in range(n):
        j = (i + 1) % n
        faces.append((i, j, j + n, i + n))
    mesh = b.data.meshes.new("Rounded facets")
    mesh.from_pydata(points, [], faces)
    ob = b.data.objects.new("Bamboo flats", mesh)
    b.context.scene.collection.objects.link(ob)
    ob.parent = parent
    ob.data.materials.append(material)
    for face in mesh.polygons[2:]:
        face.use_smooth = True


def decorate(nodes, paint, cylinder, category="standard"):
    slate = paint("Slate", (0.042, 0.075, 0.112), 0.23, 0.42)
    rail = paint("Anodized edge", (0.13, 0.19, 0.26), 0.86, 0.25)
    inset = paint("Satin rim", (0.53, 0.64, 0.70), 0.74, 0.28)
    cyan = paint("Landing zone", (0.04, 0.76, 0.62), 0.22, 0.3)
    ink = paint("Origin", (0.27, 0.49, 0.73), 0.38, 0.35)
    caramel = paint("Amber sample", (0.97, 0.17, 0.016), 0.06, 0.43)
    band = paint("Charcoal ferrule", (0.019, 0.023, 0.03), 0.45, 0.3)
    copper = paint("Brass inlay", (0.93, 0.61, 0.184), 0.75, 0.25)
    wood = paint("Bamboo", (0.65, 0.274, 0.084), 0.02, 0.34)
    tree = wood.node_tree
    coords = tree.nodes.new("ShaderNodeTexCoord")
    scale = tree.nodes.new("ShaderNodeVectorMath")
    scale.operation = "MULTIPLY"
    scale.inputs[1].default_value = (9.0, 9.0, 2.0)
    tree.links.new(coords.outputs["Generated"], scale.inputs[0])
    noise = tree.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 1.7
    noise.inputs["Detail"].default_value = 3.5
    tree.links.new(scale.outputs[0], noise.inputs["Vector"])
    ramp = tree.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.30, 0.107, 0.029, 1.0)
    ramp.color_ramp.elements[1].color = (0.93, 0.554, 0.205, 1.0)
    tree.links.new(noise.outputs["Fac"], ramp.inputs[0])
    tree.links.new(
        ramp.outputs["Color"], tree.nodes["Principled BSDF"].inputs["Base Color"]
    )

    def box(p, size, material, r, parent=None):
        b.ops.mesh.primitive_cube_add(size=1.0, location=np.asarray(p) * 0.01)
        ob = b.context.object
        ob.dimensions = Vector(size) * 0.01
        b.ops.object.transform_apply(location=False, rotation=False, scale=True)
        ob.data.materials.append(material)
        if parent:
            ob.parent = parent
        bev = ob.modifiers.new("Round over", "BEVEL")
        bev.width = r * 0.01
        bev.segments = 6
        bev.harden_normals = True
        ob.modifiers.new("Normals", "WEIGHTED_NORMAL")
        return ob

    box((0.0, 0.0, 0.0), (24.0, 24.0, 24.0), caramel, 0.36, nodes["bite"])
    for side, accent in [("near", cyan), ("far", copper)]:
        part = nodes[side]
        cylinder(part, 0.0, 4.0, 204.0, wood, 3.985)
        cylinder(part, -89.0, 4.015, 18.0, band, 0.18)
        for z in [-81.0, -97.0, -75.0]:
            cylinder(part, z, 4.022, 1.28, accent, 0.12)
        # The inlays are purely visual.
        for z in [78.0, 82.0, 86.0]:
            cylinder(part, z, 4.006, 0.44, band, 0.055)
    source = "pick.npz" if category == "standard" else category + ".npz"
    with np.load(ROOT / "outputs/v3/standard" / source) as z:
        table = z["table"] * 1000
        start = z["center"] * 1000
        goal = z["goal"] * 1000
        bench = "B" in z
        padded = "grid_x" in z
        B = z["B"] if bench else np.eye(3)
        if bench:
            table += B @ [195.0, 38.0, 0.0]
            start = z["qpos"][0, 72:75] * 1000
        if padded:
            from chop_mat_art import create

            create(nodes, paint, z["table"], B, z["grid_x"], z["grid_y"])
            half = float(z["grid_y"][-1] * 1000)
        if "facets_mm" in z:
            for stick in ("near", "far"):
                flat_section(nodes[stick], wood, z["facets_mm"])

    def slab(offset, size, mat, radius):
        ob = box(table + B @ offset, size, mat, radius)
        ob.rotation_euler[2] = np.arctan2(B[1, 0], B[0, 0])

    w, h = (390.0, 652.0) if bench else (408.0, 562.0)
    if padded:
        for lo, hi in ((-288.0, -half), (half, 364.0)):
            slab([0.0, (lo + hi) / 2 - 38.0, -18.0], (w, hi - lo, 36.0), slate, 1.35)
        slab([0.0, -38.0, -23.0], (w, 2 * half, 26.0), slate, 0.65)
    else:
        slab([0.0, 0.0, -18.0], (w, h, 36.0), slate, 1.4 if bench else 7.0)
    slab([0.0, 0.0, -30.0], (w + 0.3, h + 0.3, 1.8), rail, 0.64)
    slab([0.0, 0.0, -22.5], (w + 0.1, h + 0.1, 1.2), inset, 0.47)
    for dx in [-w / 2 + 48, w / 2 - 48]:
        for dy in [-h / 2 + 59, h / 2 - 59]:
            slab(
                [dx, dy, -(table[2] + 36) / 2],
                (32.0, 32.0, table[2] - 36.0),
                rail,
                4.0,
            )
    for center, mat in [(start, ink), (goal, cyan)]:
        if padded and mat == ink:
            continue
        pos = np.r_[center[:2], table[2] + 0.04]
        # Flat painted rings, with no artificial lips around the target.
        for size, width in [(32.0, 0.73), (34.4, 0.20)]:
            if padded:
                size *= 0.73
            b.ops.mesh.primitive_torus_add(
                major_radius=size * 0.01,
                minor_radius=width * 0.01,
                major_segments=128,
                minor_segments=10,
                location=pos * 0.01,
            )
            b.context.object.scale.z = 0.05
            b.context.object.data.materials.append(mat)
        for x, y in [] if padded else [(1, 0), (0, 1), (-1, 0), (0, -1)]:
            box(
                pos + [x * 26, y * 26, 0],
                (1 + abs(x) * 6, 1 + abs(y) * 6, 0.018),
                mat,
                0.005,
            )
        for x, y in [(8.0, 0.72), (0.72, 8.0)]:
            box(pos, (x, y, 0.018), mat, 0.005)
    if padded:
        return
    for i in range(-7, 8):
        if abs(i) > 3:
            continue
        marker = (
            (start + goal) * 0.5 + (goal - start) * (0.05 * i)
            if bench
            else table + [0.0, 7 * i, 0.0]
        )
        box([marker[0], marker[1], table[2] + 0.04], (1.65, 1.65, 0.03), ink, 0.006)
