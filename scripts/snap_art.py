"""One static audience camera and one exposed reverse angle, both in hand coordinates."""

from math import pi
from pathlib import Path

import bpy as b
import numpy as np
from card_art import cards
from mathutils import Quaternion, Vector


def data(key):
    return np.load(
        Path(__file__).resolve().parents[1]
        / ".cache"
        / key.split("_")[0]
        / "camera.npz"
    )


def paint_cards(key, nodes, paint):
    with data(key) as f:
        size = f["size"]
    parents = {}
    for name in ("red", "black"):
        obj = b.data.objects.new(name + " print", None)
        b.context.scene.collection.objects.link(obj)
        obj.parent = nodes[name]
        if size[0] > size[1]:
            obj.rotation_euler[2] = -pi * 0.5
            obj.scale = tuple(size[[1, 0, 2]] / np.array([63.0, 88.0, 1.2]))
        else:
            obj.scale = tuple(size / np.array([63.0, 88.0, 1.2]))
        parents[name] = obj
    cards(parents, paint)


def setup(key, camera):
    with data(key) as f:
        eye = f["eye"]
        R = f["R"]
        c = f["c"]
    rot = Quaternion((1, 0, 0), pi / 2)
    center = c + R @ np.array([-11.0, 6.0, -4.0])
    width = 242.0 if key == "snap" else 222.0
    if key.startswith("poker"):
        center = c + R @ np.array([7.0, 12.0, -1.0])
        width = 277.0
        if key == "poker_rear":
            center = c + R @ np.array([20.0, 19.0, -32.0])
            v = R @ np.array([0.56, 0.74, -1.0])
            eye = (center + v / np.linalg.norm(v) * 680.0) * 0.001
            width = 253.0
        if key == "poker_side":
            center = c + R @ np.array([15.0, 13.0, -26.0])
            v = R @ np.array([1.0, 0.18, 0.075])
            eye = (center + v / np.linalg.norm(v) * 650.0) * 0.001
            width = 260.0
    if key == "snap_rear":
        center = c + R @ np.array([-7.0, 9.0, -7.0])
        v = R @ np.array([-0.15, 0.98, -0.49])
        eye = (center + v / np.linalg.norm(v) * 512.0) * 0.001
    camera.location = rot @ Vector(10.0 * eye)
    camera.rotation_euler = (
        (rot @ Vector(0.01 * center) - camera.location)
        .to_track_quat("-Z", "Y")
        .to_euler()
    )
    camera.data.lens = 36.0 * np.linalg.norm(eye * 1000 - center) / width
    camera.data.shift_x = 0.0
    return rot
