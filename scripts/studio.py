"""Optional offline renderer for measured rigid transforms. Run with Blender bpy."""

import os
import sys
from math import pi, radians
from pathlib import Path
from xml.etree import ElementTree as ET

import bpy as b
import numpy as np
from mathutils import Quaternion, Vector

ROOT = Path(__file__).resolve().parents[1]
DIR = (
    ROOT
    / "assets/sharpa/wave_01/sharpa_wave_high_fidelity/right_sharpa_wave_high_fidelity"
)
key = sys.argv[1]
t800 = key.startswith("t800_")
stage = key in (
    "walk",
    "toss",
    "prop",
    "cards",
    "cards_back",
    "orbit",
    "orbit_side",
    "orbit_feedback",
    "snap",
    "snap_rear",
    "poker",
    "poker_rear",
    "poker_side",
)
apple_pair = key in ("apple_timed", "apple_camera")
optical_pair = key in ("sight_blind", "sight_rig")
pair = key in ("edge_fixed", "edge_joint") or apple_pair or optical_pair
prop = (
    key.removesuffix("_simple").removesuffix("_five").removesuffix("_economy")
    in ("ball", "apple")
    or apple_pair
)
weighted = key == "weighted" or optical_pair
task = (
    "flip" if prop or key == "flip_simple" else ("charge" if pair or weighted else key)
)
data = np.load(ROOT / ".cache" / f"{key}_poses.npz")
poses = data["poses"]
folder = ROOT / ".cache" / key
folder.mkdir(exist_ok=True)
b.ops.wm.read_factory_settings(use_empty=True)
scene = b.context.scene
scene.render.engine = "CYCLES"
scene.render.resolution_x = 800 if pair else 1600
scene.render.resolution_y = 692 if pair else 900
scene.render.resolution_percentage = int(os.environ.get("SCALE", "100"))
scene.render.fps = 50
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGB"
scene.render.image_settings.compression = 12
scene.render.use_persistent_data = True
scene.render.threads_mode = "FIXED"
scene.render.threads = 8
scene.cycles.samples = int(os.environ.get("SPP", "12"))
scene.cycles.max_bounces = 4
scene.cycles.use_denoising = True
scene.cycles.use_adaptive_sampling = True
scene.cycles.denoiser = (
    "OPTIX" if os.environ.get("DEVICE", "OPTIX") == "OPTIX" else "OPENIMAGEDENOISE"
)
scene.cycles.denoising_use_gpu = scene.cycles.denoiser == "OPTIX"
scene.view_settings.view_transform = "AgX"
scene.view_settings.look = "AgX - Medium High Contrast"
scene.view_settings.exposure = 0.25
if os.environ.get("DEVICE", "OPTIX") != "CPU":
    pref = b.context.preferences.addons["cycles"].preferences
    pref.compute_device_type = os.environ.get("DEVICE", "OPTIX")
    pref.get_devices()
    for dev in pref.devices:
        dev.use = dev.type == pref.compute_device_type
    scene.cycles.device = "GPU"
world = b.data.worlds.new("Studio")
scene.world = world
world.use_nodes = True
bg = world.node_tree.nodes["Background"]
bg.inputs["Color"].default_value = (0.30, 0.39, 0.55, 1)
bg.inputs["Strength"].default_value = 0.32


def paint(name, rgb, metal=0, rough=0.37):
    mat = b.data.materials.new(name)
    mat.use_nodes = True
    node = mat.node_tree.nodes["Principled BSDF"]
    node.inputs["Base Color"].default_value = (*rgb, 1)
    node.inputs["Metallic"].default_value = metal
    node.inputs["Roughness"].default_value = rough
    return mat


silver = paint("Ceramic silver", (0.66, 0.72, 0.8), 0.64, 0.29)
pads = paint("Elastomer", (0.032, 0.043, 0.064), 0, 0.54)
gunmetal = paint("Joint", (0.12, 0.145, 0.19), 0.84, 0.26)
blue = paint("Blue", (0.005, 0.20, 0.92), 0.22, 0.27)
white = paint("Ivory", (0.91, 0.93, 0.95), 0.05, 0.29)
steel = paint("Bearings", (0.37, 0.42, 0.47), 0.92, 0.21)
amber = paint("Tangerine", (1, 0.146, 0.008), 0.16, 0.26)
rubber = paint("Grip", (0.015, 0.02, 0.032), 0.1, 0.44)
ctrl = paint("Floor", (0.042, 0.056, 0.088), 0.1, 0.55)
materials = {0: silver, 1: pads, 2: gunmetal, 3: blue, 4: white, 7: steel}
nodes = {}
for body_key in data["names"][1:]:
    n = b.data.objects.new(str(body_key), None)
    scene.collection.objects.link(n)
    n.rotation_mode = "QUATERNION"
    nodes[body_key] = n


def add_hand(side):
    directory = DIR.with_name(f"{side}_sharpa_wave_high_fidelity")
    for body in ET.parse(directory / f"{side}_sharpa_wave.xml").findall(".//body"):
        parent = nodes[body.get("name")]
        for geom in body.findall("geom"):
            if geom.get("group") != "1":
                continue
            path = directory / "Mujoco/meshes" / (geom.get("mesh") + ".obj")
            b.ops.wm.obj_import(
                filepath=str(path), forward_axis="Y", up_axis="Z", global_scale=10
            )
            obj = b.context.object
            obj.parent = parent
            obj.data.materials.clear()
            mid = int(geom.get("material", "_-1").split("_")[-1])
            obj.data.materials.append(materials.get(mid, pads))
            b.ops.object.shade_smooth_by_angle(angle=radians(36))


add_hand("right")
if "left_hand_C_MC" in nodes:
    add_hand("left")


def cylinder(parent, z, r, h, material, bevel=0):
    # length dimensions specified in mm
    b.ops.mesh.primitive_cylinder_add(
        vertices=80, radius=r * 0.01, depth=h * 0.01, location=(0, 0, z * 0.01)
    )
    obj = b.context.object
    obj.data.materials.append(material)
    obj.parent = parent
    if bevel:
        mod = obj.modifiers.new("Edge", "BEVEL")
        mod.width = bevel * 0.01
        mod.segments = 5
        mod.harden_normals = True
        obj.modifiers.new("Normals", "WEIGHTED_NORMAL")
    b.ops.object.shade_smooth_by_angle(angle=radians(36))
    return obj


if t800:
    from t800_art import assembly

    assembly(key.split("_")[1], nodes, paint, cylinder)
elif stage:
    from stage_art import decorate as stage_decorate

    stage_decorate(key, nodes, paint, cylinder)
elif prop:
    from surface import decorate

    decorate(
        "apple"
        if apple_pair
        else key.removesuffix("_simple").removesuffix("_five").removesuffix("_economy"),
        nodes["item"],
        paint,
    )
    if apple_pair:
        from surface import stickers

        stickers(nodes["item"], paint)
elif optical_pair:
    pen = nodes["pen"]
    coating = paint("Graphite", (0.041, 0.061, 0.083), 0.28, 0.31)
    cylinder(pen, 0, 6, 142, coating, 5.75)
    for sign, tone in ((-1, (0.01, 0.06, 0.98)), (1, (1.0, 0.79, 0.008))):
        cylinder(pen, sign * 60, 6.045, 6, paint("End band", tone, 0.12, 0.28), 0.07)
    for j, col in enumerate(
        ((1, 0.012, 0.01), (0.01, 0.91, 0.03), (0.95, 0.01, 0.9), (0.014, 0.92, 1.0))
    ):
        theta = j * pi / 2
        ink = paint("Stripe", col, 0.07, 0.3)
        for sign in (-1, 1):
            b.ops.mesh.primitive_cube_add(size=1)
            stripe = b.context.object
            stripe.parent = pen
            stripe.location = (
                0.060 * np.cos(theta),
                0.060 * np.sin(theta),
                sign * 0.44,
            )
            stripe.rotation_euler[2] = theta
            stripe.scale = (0.0011, 0.0184, 0.18)
            stripe.data.materials.append(ink)
else:
    gold = paint("Brass weight", (0.88, 0.44, 0.045), 0.63, 0.2)
    pen = nodes["pen"]
    cylinder(pen, 0, 5.95, 133, amber, 0.6)
    cylinder(pen, 0, 6.01, 0.9 if weighted else 2.4, white, 0.13)
    if weighted:
        cylinder(pen, 14, 6.04, 4.4, rubber, 0.12)
        cylinder(pen, 14, 6.08, 2.8, white, 0.11)
    for k, end in [(-1, blue), (1, gold if weighted else amber)]:
        cylinder(pen, k * 66.4, 6, 9.2, end, 3.6)
        cylinder(pen, k * 51.2, 6.02, 21.6, rubber, 0.45)
        if weighted and k == 1:
            cylinder(pen, 49, 6.05, 16, gold, 0.3)
        cylinder(pen, k * 39.6, 6.02, 1.8, steel, 0.2)
        cylinder(pen, k * 62.4, 6.04, 1.1, white, 0.15)
        for z in () if weighted and k == 1 else (44, 46.5, 49):
            cylinder(pen, k * z, 6.1, 0.7, silver, 0.13)
        for z in (57.2, 58.5) if weighted and k == 1 else (54, 55.5, 57, 58.5):
            cylinder(pen, k * z, 6.09, 0.72, pads, 0.18)
        cylinder(pen, k * 35, 6.0, 1.4, white, 0.12)
        cylinder(pen, k * 32, 6.0, 0.65, rubber, 0.1)
if not t800:
    mount = nodes["right_hand_C_MC"]
    cylinder(mount, -7, 25, 14, steel, 1)
    cylinder(mount, -17, 26.5, 9, gunmetal, 0.8)
    cylinder(mount, -23, 25, 3, blue, 0.4)
    cylinder(mount, -70, 24.5, 92, rubber, 1.2)
    if task == "charge" or key.startswith("orbit"):
        cylinder(mount, -40, 39, 21, gunmetal, 2)
        cylinder(mount, -52, 56, 9, rubber, 2)
        cylinder(mount, -48, 53, 2, steel, 0.3)
        bottom = -0.565
    elif stage:
        bottom = -1.14
        if key in ("prop", "toss"):
            for z, r, h, mat in [
                (-62, 14, 95, gunmetal),
                (-107, 27, 6, steel),
                (-112, 33, 4, rubber),
            ]:
                stand = cylinder(None, z, r, h, mat, 1)
                stand.location.x = 0.98
            cylinder(mount, -108, 26.0, 14, steel, 2)
            cylinder(mount, -118, 24.0, 8, gunmetal, 1.5)
    else:
        bottom = -0.82
        for z, r, h, mat in [
            (-48, 17, 68, gunmetal),
            (-78, 36, 8, rubber),
            (-26, 17.3, 2, steel),
        ]:
            stand = cylinder(None, z, r, h, mat, 1)
            stand.location.x = 0.84
    b.ops.mesh.primitive_plane_add(size=200, location=(0, 0, bottom))
    b.context.object.data.materials.append(ctrl)


def point_at(obj, at):
    obj.rotation_euler = (Vector(at) - obj.location).to_track_quat("-Z", "Y").to_euler()


def light(where, power, size, color, at=(0, 0, 1)):
    b.ops.object.light_add(type="AREA", location=where)
    lamp = b.context.object
    lamp.data.energy = power
    lamp.data.shape = "DISK"
    lamp.data.size = size
    lamp.data.color = color
    point_at(lamp, at)


light((2, 3, 4), 270, 2.8, (1.0, 0.9, 0.78))
light((-2, -1.8, 2.8), 200, 1.7, (0.62, 0.78, 1.0))
light((1, -2.3, 4.4), 120, 2.4, (0.75, 0.84, 1.0))
light((-2, 1.5, 1.9), 70, 1.7, (0.55, 0.68, 1.0))
b.ops.object.camera_add()
camera = b.context.object
scene.camera = camera
camera.data.lens = 84 if apple_pair else (96 if pair else 62)
camera.data.clip_start = 0.03
if prop:
    aim = (-0.649, 0.032, 0.413)
    if apple_pair:
        aim = (-0.077 * 10, -0.002 * 10, 0.046 * 10)
        camera.location = Vector(aim) + Vector((-0.52, -0.64, 1.64)).normalized() * 6.06
    else:
        camera.location = Vector(aim) + Vector((-0.57, -0.82, 1.22)).normalized() * 6.06
elif weighted:
    aim = (0.13, 0.05, 1.25)
    camera.location = Vector(aim) + Vector((0.47, 0.86, 0.35)).normalized() * 7.44
elif task == "charge":
    aim = (0.15, 0.02, 0.79)
    camera.location = Vector(aim) + Vector((0.68, 0.68, 0.32)).normalized() * 9.68
else:
    aim = (-1.24, 0.05, 0.79)
    camera.location = Vector(aim) + Vector((-1, -0.51, 0.31)).normalized() * 9.0
point_at(camera, aim)
camera.data.shift_x = (
    0.0 if pair else (-0.18 if prop else (-0.157 if weighted else -0.138))
)
rot = Quaternion((0, 1, 0), -pi / 2 if task == "flip" else 0)
if stage:
    from stage_art import camera_view

    rot = camera_view(key, camera, int(os.getenv("VIEW", "0")))
if t800:
    from t800_art import optics

    rot = optics(key.split("_")[1], camera, scene, key.split("_")[2], light)
for frame in map(int, sys.argv[2:]):
    for name, row in zip(data["names"][1:], poses[frame, 1:]):
        obj = nodes[name]
        obj.location = rot @ Vector(row[:3] * 10)
        obj.rotation_quaternion = rot @ Quaternion(row[3:])
    if t800 and "pad_0_0" in nodes:
        from chop_mat_art import update

        update()
    scene.render.filepath = str(folder / f"{frame:04d}.png")
    b.ops.render.render(write_still=True)
