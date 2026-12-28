"""A 56-card deck, an open-topped box with a rear thumb window, and a free card.

The 55 stationary sheets move together with the packaging as one passive
body. The moving 56th card has independent box, paper and finger contacts.
"""

from xml.etree import ElementTree as ET

import numpy as np
from elastic_card import COUNT, Stock
from magic_model import base_xml, compile_xml
from t800_model import assemble, text

BLUE = ".115 .242 .435 1"
DEFAULT = Stock()
DEPTH = 0.46
WINDOW = 21.0
THUMB_GAP = 0.46
BOX_MASS = 0.004


def dimensions(stock=DEFAULT):
    slot = stock.thickness_mm + THUMB_GAP
    front = slot + (COUNT - 1) * stock.thickness_mm + DEPTH
    return slot, front


def parts(stock=DEFAULT, window=WINDOW):
    slot, front = dimensions(stock)
    edge = 32.8
    v = {}

    def slab(name, a, b, c, d, e, f):
        xyz = np.array([[a, c, e], [b, d, f]], float)
        v[name] = (xyz.mean(0), np.ptp(xyz, 0) / 2)

    slab("faces", -edge, edge, -45.7, 45.7, slot, front)
    slab("bottom", -edge, edge, -45.7, -44.9, -0.64, slot)
    for side, l in [(-1, "lo"), (1, "hi")]:
        slab(
            "rail_" + l, *sorted([window * side, edge * side]), -44.9, 45.7, -0.64, 0.0
        )
        slab(
            "wall_" + l,
            *sorted([(edge - 0.8) * side, edge * side]),
            -44.9,
            45.7,
            0.0,
            slot,
        )
    slab("cross", -window, window, -44.9, -33.0, -0.64, 0.0)
    slab("top", -window, window, 40.0, 45.7, -0.64, 0.0)
    return v


def box(parent, n, p, h, c, mass, mu, pri=1):
    return ET.SubElement(
        parent,
        "geom",
        type="box",
        name=n,
        pos=text(0.001 * np.array(p)),
        size=text(0.001 * np.array(h)),
        rgba=c,
        mass=str(mass),
        priority=str(pri),
        friction=text([mu, 0.0014, 0.0001]),
        condim="4",
        solimp=".966 .997 .00065",
        solref=".0014 1",
    )


def assembly(
    xml=None,
    *,
    stock=DEFAULT,
    fric=0.2,
    mu=0.85,
    simple=False,
    dt=0.000125,
    case_slide=None,
    pad_card=None,
):
    root = base_xml() if xml is None else xml
    root.find("option").attrib.update(
        timestep=str(dt),
        impratio="12",
        gravity="0 -9.81 0" if xml is None else "0 0 -9.81",
        iterations="60",
    )
    w = root.find("worldbody")
    pack = ET.SubElement(w, "body", name="packet")
    ET.SubElement(pack, "freejoint", name="packet_free")
    bulk = (COUNT - 1) * stock.mass
    if simple:
        z = dimensions(stock)[1] * 0.5
        box(pack, "faces", [0.0, 0.0, z], [32.8, 45.7, z], BLUE, bulk + BOX_MASS, mu)
        return root
    specs = parts(stock)
    for n, (p, d) in specs.items():
        box(
            pack,
            n,
            p,
            d,
            BLUE,
            bulk if n == "faces" else BOX_MASS / (len(specs) - 1),
            mu,
        )
    pieces = stock.add(w)
    if pad_card is not None:
        for k in pieces:
            w.find(f".//geom[@name='{k}']").set(
                "friction", text([pad_card, 0.0014, 0.0001])
            )
    contacts = root.find("contact")
    if contacts is None:
        contacts = ET.SubElement(root, "contact")
    for k in pieces:
        for name in specs:
            slide = fric if case_slide is None or name == "faces" else case_slide
            ET.SubElement(
                contacts,
                "pair",
                geom1=k,
                geom2=name,
                friction=text([slide, slide, 0.0001, 0.00001, 0.00001]),
                condim="3",
                solref=".00065 1",
                solimp=".985 .999 .00011",
            )
    return root


def build(visual=False, *, wrist=False, low=False, **options):
    root = assemble("empty", visual, dual=False)
    if wrist:
        from wrist_sensor import attach

        attach(root, low=low)
    return compile_xml(assembly(root, **options))
