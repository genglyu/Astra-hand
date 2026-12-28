"""Build metre-scale GLB and per-part studio meshes, all from the evaluated CAD."""

import argparse
from pathlib import Path

import numpy as np
import trimesh as tm
from glove_elastic import OUT, DIGITS
from glove_parts import MATERIAL, Datum, flexion, fixed
from glove_rig import gauge
from scipy.spatial.transform import Rotation

CACHE = OUT.parents[1] / ".cache/glove_render"
HAND = {0: "ceramic", 1: "grip", 2: "metal", 3: "blue", 4: "white", 7: "steel"}
COLORS = dict(
    {k: v[0] for k, v in MATERIAL.items()},
    ceramic="#dee5e7",
    white="#f5fbff",
    grip="#31404b",
    metal="#6a7985",
    blue="#2052bd",
    steel="#778a92",
    ice="#eeeeec",
    teal="#156971",
    coal="#394950",
    orange="#ffa626",
)
COLORS.update(
    root="#f49732",
    middle="#f5af5d",
    rotor="#15ccaf",
    arm="#18777b",
    cover="#6dd7d1",
    band="#374f66",
)
GAUGES = ("short", "near", "far", "static")
PARTS = (
    "wear",
    "wear_center",
    "kit",
    "cut",
    "cartridge",
    "portal",
    "exploded",
    "assembly",
    "free",
)
MODES = PARTS + GAUGES


def fixture(name, phase, t, idx, system="slide"):
    path = OUT / "bench" / phase / f"{name}_{idx}.npz"
    if system != "slide":
        path = OUT / "clamped" / "bench" / system / phase / path.name
    q = np.load(path)["qpos"][t]
    return q[:22], fixed(
        q[22:25] * 1000.0, Rotation.from_quat(q[[26, 27, 28, 25]]).as_matrix()
    )


def solids(mode, idx="center", time=4800, phase="sensitivity", system="slide"):
    module = mode in ("kit", "cut", "cartridge", "portal", "exploded")
    if mode in ("free", "wear"):
        idx = "free"
    if mode == "wear_center":
        idx = "center"
    from glove_fixed import Frame

    d = Datum(index=idx) if system == "slide" else Frame(index=idx, system=system)
    if mode in GAUGES:
        q, pose = fixture(mode, phase, time, idx, system)
        for name, verts, pos, _, kind in gauge(mode):
            body = tm.convex.convex_hull(verts * 1000.0 + np.asarray(pos))
            yield "gauge_" + name, kind, body.apply_transform(pose)
    elif mode == "assembly":
        q = flexion()
    else:
        q = flexion(
            [9, 19, 22, 29], [-5, -1, 2, 7], [15, 34, 39, 47], [7, 18, 24, 30], palm=4
        )
        q[:5] = [0.47, -0.24, 0.18, -0.02, 0.4]
        if module:
            q = flexion(0.0, 0.0, 0.0, 0.0)
    d.pose(q)
    if mode not in ("assembly", "free") and not module:
        for k, (b, m) in d.meshes.items():
            yield (
                f"wave_{d.groups[b]}_{k}",
                HAND.get(d.m.geom_matid[k], "grip"),
                m.copy().apply_transform(d.move[b]),
            )
    for i in getattr(d, "digits", range(4)):
        if module and i != 1:
            continue
        F = d.frames(i)
        for p in d.module(i):
            move = F[p.holder].copy()
            tag = p.name
            if module:
                move = np.linalg.inv(d.initial[i]) @ move
                if mode in ("portal", "cartridge", "exploded", "cut"):
                    if tag.startswith(
                        ("mc_", "ip_", "palm", "middle", "proximal", "distal", "datum")
                    ):
                        continue
                if mode == "cut" and tag in {"shield", "head", "cap_bearing"}:
                    continue
                if mode == "cartridge" and tag != "spiral":
                    continue
                if mode == "exploded":
                    if tag in ("knuckle_shoe", "knuckle_sling"):
                        continue
                    if tag in ("anchor", "post_1", "post_-1"):
                        move[:3, 3] += [0.0, 0.0, -7.0]
                    elif tag in ("floor", "stator"):
                        move[:3, 3] += [0.0, 0.0, 3.0]
                    elif tag == "spiral":
                        move[:3, 3] += [0.0, 0.0, 10.0]
                    elif tag == "shield":
                        move[:3, 3] += [0.0, 0.0, 15.0]
                    elif tag == "head":
                        move[:3, 3] += [0.0, 0.0, 18.0]
                    elif tag == "cap_bearing":
                        move[:3, 3] += [0.0, 0.0, 0.0]
            yield (
                (*DIGITS, "thumb")[i] + "_" + tag,
                p.kind,
                p.mesh().copy().apply_transform(move),
            )


def save(key, meshes, glb, folder=None):
    CACHE.mkdir(exist_ok=True, parents=True)
    scene = tm.Scene()
    data = {}
    names = []
    labels = []
    for j, (name, kind, m) in enumerate(meshes):
        assert len(m.vertices) > 0
        names.append(name)
        labels.append(kind)
        data["v" + str(j)] = m.vertices.astype("f")
        data["f" + str(j)] = m.faces.astype("i")
        if glb:
            col = np.array(
                list(bytes.fromhex(COLORS[kind][1:]))
                + [94 if kind == "cover" else 255],
                dtype="u1",
            )
            material = tm.visual.material.PBRMaterial(
                name=kind,
                baseColorFactor=col,
                metallicFactor=0.6
                if kind in ("root", "middle", "rotor", "steel", "metal", "axle")
                else 0.16,
                roughnessFactor=0.4,
                alphaMode="BLEND" if kind == "cover" else "OPAQUE",
                doubleSided=True,
            )
            m.visual = tm.visual.TextureVisuals(material=material)
            m.apply_scale(0.001)
            m.apply_transform(tm.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
            scene.add_geometry(m, node_name=name, geom_name=name)
    np.savez(CACHE / (key + ".npz"), names=names, labels=labels, **data)
    if glb:
        folder = folder or OUT / "views"
        folder.mkdir(exist_ok=True)
        scene.export(folder / (key + ".glb"))
        reopened = tm.load_scene(folder / (key + ".glb"))
        assert len(reopened.geometry) == len(names)
    print(key, len(names), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("modes", choices=MODES, nargs="+")
    p.add_argument("--index", choices=["full", "center", "free"], default="center")
    p.add_argument("--t", type=int, default=4800)
    p.add_argument("--phase", default="sensitivity")
    p.add_argument("--system", default="slide")
    p.add_argument("--glb", action="store_true")
    o = p.parse_args()
    for mode in o.modes:
        name = mode + "_" + o.index if mode in GAUGES else mode
        folder = None
        if o.system != "slide":
            name = o.system + "_" + name
            folder = OUT / "clamped" / "views"
        save(name, solids(mode, o.index, o.t, o.phase, o.system), o.glb, folder)
