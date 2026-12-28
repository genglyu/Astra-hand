"""Rigid body-attached Cycles meshes. These decorative meshes never drive the dynamics."""

import bpy as b
import numpy as np
from shape import branch, leaf, shell


def colored(name, parent, geometry, material):
    xyz, faces, colors = geometry
    mesh = b.data.meshes.new(name)
    mesh.from_pydata((10 * xyz).tolist(), [], faces)
    mesh.update()
    array = np.column_stack([colors, np.ones(len(colors))]).astype(np.float32)
    attr = mesh.color_attributes.new(name="Surface", type="FLOAT_COLOR", domain="POINT")
    attr.data.foreach_set("color", array.ravel())
    obj = b.data.objects.new(name, mesh)
    b.context.scene.collection.objects.link(obj)
    obj.parent = parent
    tree = material.node_tree
    node = tree.nodes.new("ShaderNodeVertexColor")
    node.layer_name = "Surface"
    bsdf = tree.nodes["Principled BSDF"]
    tree.links.new(node.outputs["Color"], bsdf.inputs["Base Color"])
    if name == "apple":
        bsdf.inputs["Coat Weight"].default_value = 0.19
        bsdf.inputs["Coat Roughness"].default_value = 0.30
        xyz = tree.nodes.new("ShaderNodeTexCoord")
        noise = tree.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 155
        noise.inputs["Detail"].default_value = 2
        bump = tree.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.16
        bump.inputs["Distance"].default_value = 0.00085
        tree.links.new(xyz.outputs["Generated"], noise.inputs["Vector"])
        tree.links.new(noise.outputs["Fac"], bump.inputs["Height"])
        tree.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    mesh.materials.append(material)
    mesh.polygons.foreach_set("use_smooth", np.ones(len(faces), dtype=bool))
    return obj


def decorate(kind, parent, paint):
    skin = paint(
        "Printed TPU" if kind == "ball" else "Waxed skin",
        (0.6, 0.15, 0.07),
        0,
        0.295 if kind == "ball" else 0.37,
    )
    colored(kind, parent, shell(kind, 145, 288), skin)
    if kind == "ball":
        return
    bark = paint("Stem", (0.142, 0.041, 0.005), 0, 0.53)
    curve = b.data.curves.new("Stem", "CURVE")
    curve.dimensions = "3D"
    curve.bevel_depth = 0.0135
    curve.bevel_resolution = 4
    curve.use_fill_caps = True
    path = curve.splines.new("POLY")
    positions = branch()
    path.points.add(len(positions) - 1)
    for i, point in enumerate(positions):
        path.points[i].co = (*list(point * 10), 1.0)
    obj = b.data.objects.new("Stem", curve)
    b.context.scene.collection.objects.link(obj)
    obj.data.materials.append(bark)
    obj.parent = parent
    colored("Leaf", parent, leaf(), paint("Leaf", (0.11, 0.29, 0.06), 0, 0.45))


def stickers(parent, paint):
    from mathutils import Vector
    from shape import MARKS, NORM

    for p, n, tint in zip(MARKS, NORM, [(0.003, 0.80, 1.0), (1.0, 0.73, 0.001)]):
        b.ops.mesh.primitive_uv_sphere_add(
            segments=40, ring_count=24, radius=0.031, location=p * 10
        )
        obj = b.context.object
        obj.scale.z = 0.18
        obj.rotation_mode = "QUATERNION"
        obj.rotation_quaternion = Vector(n).to_track_quat("Z", "Y")
        obj.data.materials.append(paint("Fiducial", tint, 0, 0.4))
        obj.parent = parent
        b.ops.object.shade_smooth()
