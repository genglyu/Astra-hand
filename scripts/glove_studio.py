"""CPU Cycles studio for evaluated meshes. No reference images or inpainting."""

import argparse
from pathlib import Path

import bpy as b
import numpy as np
from mathutils import Matrix, Vector

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache/glove_render"
OUT = ROOT / "outputs/glove/views"
SWATCH = {
    "ceramic": ("c4ced4", 0.36, 0.33),
    "fixture_navy": ("213847", 0.44, 0.32),
    "fixture_rubber": ("16212b", 0.04, 0.66),
    "fixture_poly": ("355360", 0.19, 0.44),
    "fixture_steel": ("506e7b", 0.55, 0.30),
    "fixture_blue": ("277f94", 0.25, 0.29),
    "fixture_ivory": ("cceae6", 0.22, 0.44),
    "fixture_blank": ("ff8314", 0.12, 0.36),
    "metal": ("4c5965", 0.74, 0.28),
    "grip": ("243340", 0.08, 0.56),
    "steel": ("758797", 0.83, 0.31),
    "blue": ("3082ff", 0.24, 0.3),
    "white": ("eef2f5", 0.30, 0.37),
    "ice": ("ecf4f5", 0.12, 0.44),
    "coal": ("304b57", 0.16, 0.5),
    "orange": ("ffa72a", 0.25, 0.32),
    "teal": ("1c7884", 0.43, 0.28),
    "rail": ("32556a", 0.38, 0.34),
    "carrier": ("284053", 0.32, 0.33),
    "frame": ("cedde3", 0.58, 0.29),
    "band": ("405565", 0.12, 0.63),
    "pad": ("697e8c", 0.09, 0.52),
    "root": ("f78c20", 0.53, 0.27),
    "middle": ("ffa034", 0.5, 0.27),
    "axle": ("92a7b7", 0.84, 0.28),
    "arm": ("14787e", 0.60, 0.3),
    "rotor": ("0dd6aa", 0.48, 0.26),
    "cover": ("7ac6c3", 0.1, 0.18),
}


def paint(name):
    code, metal, rough = SWATCH[name]
    color = np.array(list(bytes.fromhex(code))) / 255.0
    rgb = np.where(color < 0.04045, color / 12.92, ((color + 0.055) / 1.055) ** 2.4)
    mat = b.data.materials.new(name)
    mat.use_nodes = True
    node = mat.node_tree.nodes["Principled BSDF"]
    node.inputs["Base Color"].default_value = (*rgb, 1.0)
    node.inputs["Metallic"].default_value = metal
    node.inputs["Roughness"].default_value = rough
    if name == "cover":
        node.inputs["Alpha"].default_value = 0.28
        node.inputs["Transmission Weight"].default_value = 0.45
    return mat


def norm(a):
    return a / np.linalg.norm(a)


def place(name, p, centre, power, size, hue):
    lamp = b.data.lights.new(name, "AREA")
    lamp.energy = power
    lamp.color = hue
    lamp.shape = "DISK"
    lamp.size = size
    obj = b.data.objects.new(name, lamp)
    scene = b.context.scene
    scene.collection.objects.link(obj)
    obj.location = p
    obj.rotation_euler = Vector(centre - p).to_track_quat("-Z", "Y").to_euler()


def view(key, mode):
    if mode == "palm":
        return [1.0, -0.1, 0.43], [0, 1, 0]
    if mode == "radial":
        return [-0.3, 1.0, 0.57], [0.0, 0.6, -0.55]
    if mode == "plan":
        return [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]
    if mode == "wide":
        return [-1.0, -0.22, 0.15], [0.0, 1.0, 0.0]
    if key == "profile191":
        return [-1.0, 0.21, 0.24], [0.0, 1.0, 0.0]
    if key == "profile191_grip":
        return [1.0, -0.14, 0.57], [0.0, 1.0, 0.0]
    if key == "cartridge":
        return [0.0, -0.42, 1.0], [0.0, 1.0, 0.0]
    if key in ("exploded", "portal", "cut"):
        return [0.55, -1.0, 0.67], [0.0, 0.0, 1.0]
    if key == "kit":
        return [0.08, -1.0, 0.39], [0.0, 0.0, 1.0]
    if key.startswith(("far", "near", "short")):
        return [-1.0, -0.18, 0.41], [0.0, 1.0, 0.0]
    return [-1.0, -0.56, 0.58], [0.0, 1.0, 0.15]


def render(key, o):
    b.ops.wm.read_factory_settings(use_empty=True)
    sc = b.context.scene
    sc.render.engine = "CYCLES"
    sc.render.resolution_x = o.width
    sc.render.resolution_y = o.height
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGBA"
    sc.render.image_settings.compression = 14
    sc.render.film_transparent = True
    sc.render.threads_mode = "FIXED"
    sc.render.threads = o.threads
    sc.cycles.device = "CPU"
    sc.cycles.samples = o.samples
    sc.cycles.max_bounces = 5
    sc.cycles.use_denoising = True
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.denoiser = "OPENIMAGEDENOISE"
    sc.cycles.denoising_use_gpu = False
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.look = "AgX - Medium High Contrast"
    sc.view_settings.exposure = 0.1
    world = b.data.worlds.new("Workshop")
    sc.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.66, 0.79, 1.0, 1)
    bg.inputs["Strength"].default_value = 0.4
    data = np.load(CACHE / (key + ".npz"))
    mats = {k: paint(k) for k in SWATCH}
    z, up = view(key, o.view)
    z = norm(np.asarray(z))
    x = norm(np.cross(up, z))
    y = np.cross(z, x)
    basis = np.stack([x, y, z], axis=1)
    verts = [data["v" + str(j)] for j in range(len(data["names"]))]
    allp = np.vstack(verts).astype("d") @ basis
    a = allp.min(0)
    c = allp.max(0)
    focus = basis @ ((a + c) * 0.5)
    scale = 2.9 / max((c - a) * np.array([1.0, o.width / o.height, 0.3]))
    if key == "profile191_grip":
        focus = np.array([46.0, 10.0, 100.0])
        scale = 3.0 / 355.0
    for j, (name, kind) in enumerate(zip(data["names"], data["labels"], strict=True)):
        mesh = b.data.meshes.new(str(name))
        mesh.from_pydata(
            ((verts[j] - focus) * scale).tolist(), [], data["f" + str(j)].tolist()
        )
        mesh.update()
        node = b.data.objects.new(str(name), mesh)
        sc.collection.objects.link(node)
        node.data.materials.append(mats[kind])
        if not name.startswith("wave_") and kind not in {
            "root",
            "middle",
            "band",
            "pad",
        }:
            bev = node.modifiers.new("Machined edge", "BEVEL")
            bev.width = scale * (
                0.02
                if kind == "rotor"
                else (0.85 if name.startswith("gauge_") else 0.065)
            )
            bev.limit_method = "ANGLE"
            bev.segments = 2
            bev.harden_normals = True
    cam = b.data.cameras.new("Orthographic")
    cam.type = "ORTHO"
    cam.ortho_scale = 3.16
    node = b.data.objects.new("View", cam)
    sc.collection.objects.link(node)
    sc.camera = node
    node.location = 8.0 * z
    node.rotation_euler = Matrix(basis).to_euler()
    centre = np.zeros(3)
    place("Key", basis @ [-2.4, 3.3, 4.1], centre, 448, 3.35, (1.0, 0.91, 0.76))
    place("Strip", basis @ [2.5, 1.1, -1.5], centre, 394, 2.8, (0.75, 0.89, 1.0))
    place("Fill", basis @ [2.3, -2.45, 2.4], centre, 164, 3.6, (0.68, 0.84, 1.0))
    place("Window", basis @ [-1.0, 3.0, -1.8], centre, 215, 2.5, (0.94, 1.0, 1.0))
    dest = Path(o.out)
    dest.mkdir(exist_ok=True, parents=True)
    suffix = "_" + o.view if o.view != "studio" else ""
    sc.render.filepath = str(dest / (key + suffix + ".png"))
    b.ops.render.render(write_still=True)
    np.savez(
        CACHE / (key + suffix + "_map.npz"),
        basis=basis,
        focus=focus,
        scale=scale,
        width=o.width,
        height=o.height,
        span=cam.ortho_scale,
    )
    print("Ready", key, suffix, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="+")
    p.add_argument("--view", default="studio")
    p.add_argument("--samples", type=int, default=16)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--width", type=int, default=1800)
    p.add_argument("--height", type=int, default=1240)
    p.add_argument("--out", type=Path, default=OUT)
    opts = p.parse_args()
    for name in opts.names:
        render(name, opts)
