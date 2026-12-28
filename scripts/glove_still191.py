"""Capture the kinematics of one archived hold for MuJoCo and CPU Cycles."""

import argparse
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from glove_cross import digest
from glove_hold191 import OUT, signature
from glove_prop191 import PAINT, PROFILE
from glove_reopen import Reopen
from glove_rig import assembly
from hand import ROOT

CACHE = ROOT / ".cache/glove_render"
REPORT = ROOT / "reports/elastic"
HAND = {0: "ceramic", 1: "grip", 2: "metal", 3: "blue", 4: "white", 7: "steel"}
BOX = np.array(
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
TRI = np.array(
    [
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [1, 2, 6],
        [1, 6, 5],
        [2, 3, 7],
        [2, 7, 6],
        [3, 0, 4],
        [3, 4, 7],
    ]
)


def read(folder, grams, mode, unit=0):
    key = f"{PROFILE}_{grams:04}_{unit:02}_{mode}"
    path = folder / "trials" / (key + ".json")
    row = json.loads(path.read_text())
    file = path.with_suffix(".npz")
    if signature(file) != row["archive_sha256"]:
        raise ValueError("Mismatched hold record")
    return row, file


def visual(row):
    c = Reopen(**row["test"])
    xml = assembly(c.scene, visual=True)
    m = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    m.geom("platen").rgba[:] = [0.24, 0.39, 0.49, 1.0]
    m.geom("cradle").rgba[:] = [0.24, 0.39, 0.49, 1.0]
    return m


def meshes(m, q):
    d = mj.MjData(m)
    d.qpos[:] = q
    mj.mj_fwdPosition(m, d)
    gauge = m.body("gauge").id
    lookup = {
        tuple(np.fromstring(value, sep=" ", dtype=np.float32)): key
        for key, value in PAINT.items()
    }
    for j in range(m.ngeom):
        if m.geom_bodyid[j] == gauge:
            name = "gauge_" + (m.geom(j).name or str(j))
            kind = "fixture_" + lookup[tuple(m.geom_rgba[j])]
        elif m.geom_group[j] == 1 and m.body(m.geom_bodyid[j]).name.startswith(
            "right_"
        ):
            name = "wave_" + str(j)
            kind = HAND.get(m.geom_matid[j], "grip")
        else:
            continue
        if m.geom_type[j] == mj.mjtGeom.mjGEOM_MESH:
            k = m.geom_dataid[j]
            a, b = m.mesh_vertadr[k], m.mesh_faceadr[k]
            v = m.mesh_vert[a : a + m.mesh_vertnum[k]]
            f = m.mesh_face[b : b + m.mesh_facenum[k]]
        elif m.geom_type[j] == mj.mjtGeom.mjGEOM_BOX:
            v = BOX * m.geom_size[j]
            f = TRI
        else:
            raise ValueError(name)
        yield (
            name,
            kind,
            1000 * (v @ d.geom_xmat[j].reshape(3, 3).T + d.geom_xpos[j]),
            f,
        )


def save(folder):
    row, file = read(folder, 180, "transfer")
    with np.load(file) as src:
        t = int(src["stop"])
        q = src["q"][: t + 1]
    assert row["success"] and row["hold_state_sha256"] == digest(q)
    arrays = {}
    names, colors = [], []
    for i, (name, kind, v, f) in enumerate(meshes(visual(row), q[-1])):
        arrays["v" + str(i)] = v.astype("f")
        arrays["f" + str(i)] = f.astype("i")
        names.append(name)
        colors.append(kind)
    CACHE.mkdir(exist_ok=True, parents=True)
    for name in ("profile191", "profile191_grip"):
        np.savez(
            CACHE / (name + ".npz"),
            **arrays,
            names=names,
            labels=colors,
            row=row["key"],
            ms=t,
            state_sha256=row["hold_state_sha256"],
        )
    print(row["key"], t, len(names))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=OUT / "hold")
    save(p.parse_args().folder)
