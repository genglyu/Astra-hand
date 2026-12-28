"""T800 with its right Wave, a desk, and a passive object. SI units in MuJoCo."""

from dataclasses import dataclass
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from chop_pickup_plan import quat
from elastic_card import Stock
from hand import ROOT
from magic_coin import token
from magic_model import compile_xml, euler
from rim_coin_model import EDGE, W
from t800_model import assemble, text

OUT = ROOT / "outputs/skills"
SCENE = "desk_rgb"
SIZE = (800, 640)
FOCAL = 1100.0
EYE = np.r_[80.0, 0.0, 700.0]
# Skew each edge across multiple pixel rows or columns.
ROLL = euler("z", 7.2)


def world(xyz):
    return EDGE + np.asarray(xyz) @ W.T * 0.001


def desk(xyz):
    return (np.asarray(xyz) - EDGE) @ W * 1000.0


@dataclass(frozen=True)
class Sample:
    kind: str = "card"
    x: float = 115.0
    y: float = 30.0
    yaw: float = 18.0
    surface: float = 0.30
    pad: float = 0.83
    modulus: float = 3.0
    mass_ratio: float = 1.0
    panels: int = 9
    step_us: float | None = None
    height: float = 0.0
    offset_x: float = 0.0
    offset_y: float = 0.0
    rgb_sigma: float = 0.0
    seed: int = 1

    def __post_init__(self):
        if self.step_us is None:
            object.__setattr__(self, "step_us", 62.5 if self.kind == "card" else 125.0)

    @property
    def eye(self):
        return EYE + [self.offset_x, self.offset_y, 0.0]

    @property
    def thickness(self):
        return {"card": 0.2, "coin": 2.1}[self.kind]


def build(sample, *, visual=False, backdrop=False, dual=False):
    root = assemble("empty", visual, dual=dual, wrists=dual)
    root.find("option").attrib.update(
        timestep=str(1e-6 * sample.step_us),
        integrator="implicit",
        iterations="50",
        impratio="14",
    )
    scene = root.find("worldbody")
    ET.SubElement(
        scene,
        "geom",
        name="surface",
        type="box",
        size=".185 .176 .014",
        pos=text(world([185, 0, -14 + sample.height])),
        quat=text(quat(W)),
        rgba=".11 .26 .31 1",
        priority="3",
        condim="4",
        friction=text([sample.surface, 0.0005, 0.0001]),
        solref=".00055 1",
        solimp=".93 .999 .00012",
    )
    ET.SubElement(
        scene,
        "camera",
        name=SCENE,
        pos=text(world(sample.eye)),
        quat=text(quat(W @ ROLL)),
        fovy=str(np.degrees(2 * np.arctan(SIZE[1] * 0.5 / FOCAL))),
    )
    if sample.kind == "card":
        stock = Stock(panels=sample.panels, modulus_gpa=sample.modulus)
        stock.add(scene)
        for g in scene.findall(".//geom"):
            if g.get("name", "").endswith("_paper"):
                g.set("friction", text([sample.pad, 0.0014, 0.0001]))
                g.set("mass", str(float(g.get("mass")) * sample.mass_ratio))
                g.attrib.update(solref=".00055 1", solimp=".935 .998 .00014")
    elif sample.kind == "coin":
        token(root, mass=0.0075 * sample.mass_ratio, mu=sample.pad, priority=2)
        for key in ("token", "surface"):
            g = scene.find(f".//geom[@name='{key}']")
            g.attrib.update(solref=".0012 1", solimp=".60 .92 .00024")
    else:
        raise ValueError("One card or coin is required")
    if visual and sample.kind == "card":
        from skill_camera import graphics, texture

        graphics(root, stock)
    if (
        backdrop and visual
    ):  # Independent replay studio only, never the controller's camera.
        ET.SubElement(
            root.find("asset"),
            "texture",
            type="skybox",
            builtin="gradient",
            rgb1=".045 .093 .16",
            rgb2=".22 .31 .40",
            width="256",
            height="256",
        )
    m = compile_xml(root)
    if visual and sample.kind == "card":
        texture(m)
    assert m.nu == (73 if dual else 58) and m.nq == m.nu + 7 + (
        sample.panels - 1 if sample.kind == "card" else 0
    )
    assert not (m.neq or m.nsensor)
    np.testing.assert_array_equal(m.opt.gravity, [0.0, 0.0, -9.81])
    return m


def initial(m, sample, robot):
    d = mj.MjData(m)
    i = m.nu
    d.qpos[:i] = robot
    d.qpos[i : i + 3] = world(
        [sample.x, sample.y, sample.height + sample.thickness * 0.5 + 0.005]
    )
    d.qpos[i + 3 : i + 7] = quat(W @ euler("z", sample.yaw))
    mj.mj_forward(m, d)
    if d.ncon:
        raise ValueError("Initial contact")
    return d
