"""One free, unmodified 28 × 2.1 mm coin, plus optional factory hand hulls."""

from xml.etree import ElementTree as ET

import numpy as np
from magic_model import compile_xml
from t800_model import assemble, pose, source, text, visual_file
from wrist_profile import CHAMFER, DIAMETER, THICKNESS

MASS = 0.0075
FACETS = 48


def rim(bevel=CHAMFER):
    """Polygonal approximation to both bevels. Coordinates in millimetres."""
    if not 0 < bevel < THICKNESS / 2:
        raise ValueError("Bevel must be less than half the thickness")
    half, radius = THICKNESS / 2, DIAMETER / 2
    pts = []
    for z, r in [(half, radius - bevel), (half - bevel, radius)]:
        for height in (-z, z):
            for a in np.arange(FACETS) * np.pi / (FACETS / 2):
                pts.append([r * np.cos(a), r * np.sin(a), height])
    return np.array(pts)


def token(
    root,
    *,
    bevel=CHAMFER,
    mass=MASS,
    mu=0.7,
    torsion=0.0006,
    ref=0.001,
    damping=1.0,
    priority=0,
):
    """Use the hull to compute mass properties. No constraints or hidden drive."""
    ET.SubElement(
        root.find("asset"),
        "mesh",
        name="token",
        vertex=text((rim(bevel) * 0.001).ravel()),
    )
    body = ET.SubElement(root.find("worldbody"), "body", name="token")
    ET.SubElement(body, "freejoint")
    ET.SubElement(
        body,
        "geom",
        type="mesh",
        mesh="token",
        mass=str(mass),
        name="token",
        solref=text([ref, damping]),
        solimp=".97 .998 .0002",
        priority=str(priority),
        friction=text([mu, torsion, 0.0001]),
        condim="4",
        rgba=".96 .55 .08 1",
    )


def factory_hand(root):
    """Replace the stock left palm sphere and add seven convex finger hulls.

    EngineAI visual meshes and inertia from the same URDF are retained.
    The collision hulls have zero mass. All self and cross-hand contacts
    use MuJoCo's normal collision filtering for articulated models.
    """
    world = root.find("worldbody")
    asset = root.find("asset")
    names = []
    for link in source().findall("link"):
        name = link.get("name")
        if not name.endswith("_L") or not (
            any(k in name for k in ("THUMB", "INDEX", "MIDDLE"))
            or name == "LINK_WRIST_ROLL_L"
        ):
            continue
        body = world.find(f".//body[@name='{name}']")
        if name == "LINK_WRIST_ROLL_L":
            body.remove(body.find("geom[@name='c_LINK_WRIST_ROLL_L_0']"))
        mesh = "t800_" + name
        if asset.find(f"mesh[@name='{mesh}']") is None:
            ET.SubElement(
                asset, "mesh", name=mesh, file=str(visual_file(link)), inertia="shell"
            )
        names.append("hull_" + name)
        ET.SubElement(
            body,
            "geom",
            name=names[-1],
            type="mesh",
            mesh=mesh,
            group="3",
            mass="0",
            rgba=".1 .8 .6 .2",
            **pose(link.find("visual")),
        )
    assert len(names) == 8


def model(
    visual=False,
    *,
    dt=0.000125,
    mu=0.75,
    mass=MASS,
    torsion=0.0007,
    ref=0.00068,
    damping=1.90,
    bevel=CHAMFER,
    wrist=False,
    low=False,
    curtain=False,
):
    root = assemble("empty", visual, dual=False)
    factory_hand(root)
    if low and not wrist:
        raise ValueError("Low mount requires the wrist camera")
    if wrist:
        from wrist_sensor import attach

        attach(root, low=low)
    if curtain:
        from palm_optics import install

        install(root, wide=curtain == "wide")
    # Validate airborne translation against the discrete gravity parabola.
    root.find("option").attrib.update(
        timestep=str(dt), impratio="14", iterations="50", integrator="implicit"
    )
    token(
        root,
        mass=mass,
        mu=mu,
        torsion=torsion,
        ref=ref,
        damping=damping,
        priority=1,
        bevel=bevel,
    )
    m = compile_xml(root)
    assert m.nu == 58 and m.nq == 65
    return m
