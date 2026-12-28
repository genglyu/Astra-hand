"""An overhead RGB camera, including the hand and the paper's printed face."""

from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import magic_print
import mujoco as mj
import numpy as np
from elastic_card import WIDTH
from PIL import Image
from t800_model import text


@lru_cache
def print_image():
    # Reuse the project's print design without writing to its cached textures.
    from skill_world import OUT

    OUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUT) as dest:
        old = magic_print.WHERE
        try:
            magic_print.WHERE = Path(dest)
            magic_print.face()
            with Image.open(Path(dest) / "ace.png") as face:
                return np.asarray(face.resize((640, 896))).copy()
        finally:
            magic_print.WHERE = old


def graphics(root, stock):
    """The visible shell coincides exactly with each physical cuboid."""
    asset = root.find("asset")
    ET.SubElement(
        asset,
        "texture",
        type="2d",
        builtin="flat",
        name="rank",
        width="640",
        height="896",
    )
    ET.SubElement(
        asset,
        "material",
        name="printed",
        texture="rank",
        specular=".02",
        rgba="1 .965 .84 1",
    )
    xyz = np.array(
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
    ) * [WIDTH / 2, stock.pitch / 2, stock.thickness / 2]
    for j, key in enumerate(stock.body_names()):
        geom = root.find(f".//body[@name='{key}']")
        geom.find("geom").set("group", "3")
        uv = np.array([[0, j], [1, j], [1, j + 1], [0, j + 1]] * 2) / [1, stock.panels]
        label = "face_" + key
        ET.SubElement(
            asset,
            "mesh",
            name=label,
            vertex=text(xyz.ravel()),
            texcoord=text(uv.ravel()),
            face="0 2 1 0 3 2 4 5 6 4 6 7 0 1 5 0 5 4 1 2 6 1 6 5 2 3 7 2 7 6 3 0 4 3 4 7",
        )
        ET.SubElement(
            geom,
            "geom",
            name=label,
            type="mesh",
            mesh=label,
            material="printed",
            mass="0",
            contype="0",
            conaffinity="0",
            group="1",
        )


def texture(m):
    idx = m.texture("rank").id
    data = print_image()
    k = m.tex_adr[idx]
    m.tex_data[k : k + data.size] = data[::-1].ravel()


class Camera:
    def __init__(self, m):
        from skill_world import SIZE

        self.m = m
        self.d = mj.MjData(m)
        m.vis.global_.offwidth, m.vis.global_.offheight = SIZE
        m.vis.quality.offsamples = 2
        m.vis.headlight.ambient[:] = 0.51
        m.vis.headlight.diffuse[:] = 0.46
        m.vis.headlight.specular[:] = 0.14
        self.opt = mj.MjvOption()
        self.opt.geomgroup[3:] = 0
        self.opt.sitegroup[:] = 0
        self.renderer = mj.Renderer(m, width=SIZE[0], height=SIZE[1])

    def read(self, q):
        from skill_world import SCENE

        self.d.qpos[:] = q
        mj.mj_fwdPosition(self.m, self.d)
        r = self.renderer
        r.update_scene(self.d, camera=SCENE, scene_option=self.opt)
        return r.render()

    def close(self):
        self.renderer.close()
