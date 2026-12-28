"""Draw a continuous textile over the vertical spring cells, using their recorded heights."""

import bpy
import numpy as np

_sheet = None


def sampling(edges):
    """Partition of unity, flat over a cell center and smooth across a seam."""
    edges = np.array(edges) * 10.0
    grid = np.linspace(edges[0], edges[-1], round((edges[-1] - edges[0]) / 0.009) + 1)
    # Extra samples across the high-curvature transition bands.
    seams = edges[1:-1]
    grid = np.unique(np.r_[grid, seams - 0.015, seams, seams + 0.015])
    t = np.clip(0.5 + (grid[:, None] - seams) / 0.055, 0.0, 1.0)
    t = t * t * (3.0 - 2.0 * t)
    return grid, np.diff(np.c_[np.ones(len(t)), t, np.zeros(len(t))], axis=1) * -1.0


def fabric(paint):
    mat = paint("Woven cotton", (0.024, 0.17, 0.19), 0.0, 0.94)
    nodes = mat.node_tree.nodes
    link = mat.node_tree.links.new
    f = nodes.get("Principled BSDF")
    if "Sheen Weight" in f.inputs:
        f.inputs["Sheen Weight"].default_value = 0.14
    uv = nodes.new("ShaderNodeTexCoord")
    grain = nodes.new("ShaderNodeTexChecker")
    grain.inputs["Scale"].default_value = 187.0
    grain.inputs["Color1"].default_value = (0.009, 0.080, 0.091, 1.0)
    grain.inputs["Color2"].default_value = (0.029, 0.133, 0.15, 1.0)
    link(uv.outputs["Object"], grain.inputs["Vector"])
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 115.0
    noise.inputs["Detail"].default_value = 2.0
    link(uv.outputs["Object"], noise.inputs["Vector"])
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.32
    bump.inputs["Distance"].default_value = 0.0013
    link(noise.outputs["Fac"], bump.inputs["Height"])
    link(bump.outputs["Normal"], f.inputs["Normal"])
    link(grain.outputs["Color"], f.inputs["Base Color"])
    return mat


def create(nodes, paint, edge, B, x, y):
    global _sheet
    u, U = sampling(x)
    vv, W = sampling(y)
    # Form a pair of narrow selvedges with stable seam widths.
    bands = vv[-1] - np.r_[0.030, 0.038, 0.048, 0.052]
    v = np.unique(np.r_[vv, -bands, bands])
    V = np.stack([np.interp(v, vv, q) for q in W.T], axis=1)
    a, b = np.meshgrid(u, v, indexing="ij")
    co = np.c_[a.ravel(), b.ravel(), a.ravel() * 0].astype("float32")
    n = len(v)
    ix = np.arange(len(co)).reshape(a.shape)[:-1, :-1].ravel()
    faces = np.c_[ix, ix + n, ix + n + 1, ix + 1]
    mesh = bpy.data.meshes.new("Runner surface")
    mesh.from_pydata(co.tolist(), [], faces.tolist())
    ob = bpy.data.objects.new("Padded runner", mesh)
    bpy.context.scene.collection.objects.link(ob)
    ob.location = tuple(edge * 10)
    ob.rotation_euler[2] = np.arctan2(B[1, 0], B[0, 0])
    ob.data.materials.append(fabric(paint))
    ob.data.materials.append(paint("Woven border", (0.28, 0.50, 0.475), 0.05, 0.65))
    mid = abs((b.ravel()[ix] + b.ravel()[ix + 1]) * 0.5)
    stripes = ((mid > bands[1]) & (mid < bands[0])) | (
        (mid > bands[3]) & (mid < bands[2])
    )
    mesh.polygons.foreach_set("material_index", stripes.astype(np.int32))
    mesh.polygons.foreach_set("use_smooth", np.ones(len(ix), bool))
    backing = ob.modifiers.new("Backing", "SOLIDIFY")
    backing.thickness = 0.1
    backing.offset = -1.0
    anchors = [
        [nodes[f"pad_{i}_{j}"] for j in range(len(y) - 1)] for i in range(len(x) - 1)
    ]
    _sheet = (mesh, co, anchors, U, V, edge[2] * 10.0)


def update():
    mesh, co, anchors, U, V, z = _sheet
    heights = np.array([[part.location.z for part in row] for row in anchors])
    co[:, 2] = (U @ (heights + 0.05 - z) @ V.T).ravel()
    mesh.vertices.foreach_set("co", co.ravel())
    mesh.update()
