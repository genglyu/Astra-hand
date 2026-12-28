"""Two printed surfaces per miniboard. No visibility, color or identity keyframes."""

from math import cos, pi, sin

import bpy as b
from mathutils import Quaternion
from stage_art import shape


def edge(w, h, r):
    return [
        (sx * (w / 2 - r) + r * cos(a), sy * (h / 2 - r) + r * sin(a))
        for i, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1)))
        for j in range(10)
        for a in [(i + j / 9) * pi / 2]
    ]


def suit(obj, ink, red, x, y, size, sign=1):
    # Closed parametric heart, inverted and stemmed for spades.
    pts = []
    f = sign * (1 if red else -1)
    for i in range(120):
        a = -i * pi / 60.0
        X = sin(a) ** 3
        Y = (13 * cos(a) - 5 * cos(2 * a) - 2 * cos(3 * a) - cos(4 * a) + 2.0) / 16.0
        pts.append((x + size * X * f, y + size * Y * f))
    shape(obj, pts, 0.604, 0.003, ink)
    if not red:
        stem = [
            (-0.4, -1.04),
            (0.4, -1.04),
            (0.16, -0.77),
            (0.08, -0.32),
            (-0.08, -0.32),
            (-0.16, -0.77),
        ]
        shape(
            obj,
            [(x + size * u * sign, y + size * v * sign) for u, v in stem],
            0.607,
            0.002,
            ink,
        )


def rank(obj, ink, sign, number):
    b.ops.object.text_add()
    o = b.context.object
    o.parent = obj
    o.location = (-0.254 * sign, 0.364 * sign, 0.00605)
    o.rotation_euler[2] = (1 - sign) * pi / 2
    o.data.body = number
    o.data.align_x = "CENTER"
    o.data.align_y = "CENTER"
    o.data.size = 0.113
    o.data.font = b.data.fonts.load(
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", check_existing=True
    )
    o.data.materials.append(ink)


def cards(nodes, paint):
    paper = paint("Cotton", (0.96, 0.935, 0.84), 0.0, 0.55)
    red = paint("Coral", (0.68, 0.009, 0.018), 0.04, 0.40)
    black = paint("Midnight", (0.008, 0.017, 0.033), 0.07, 0.35)
    navy = paint("Back", (0.013, 0.06, 0.128), 0.08, 0.52)
    gold = paint("Edge gold", (0.94, 0.55, 0.114), 0.42, 0.36)
    for k, ink, heart in (("red", red, True), ("black", black, False)):
        obj = nodes[k]
        shape(obj, edge(63, 88, 3.4), 0, 1.2, paper, 0.16)
        for j, m in enumerate([navy, gold, navy]):
            shape(
                obj,
                edge(58 - j * 1.35, 83 - j * 1.35, 2.0),
                -0.604 - 0.004 * j,
                0.002,
                m,
            )
        for sign in (-1, 1):
            rank(obj, ink, sign, "A" if heart else "7")
            suit(obj, ink, heart, -25.4 * sign, 27.9 * sign, 3.68, sign)
        if heart:
            suit(obj, ink, True, 0.0, 0.0, 18.4)
        else:
            for x in (-13.0, 13.0):
                for y in (-26.0, 0.0, 26.0):
                    suit(obj, ink, False, x, y, 6.45, 1 if y >= 0 else -1)
            suit(obj, ink, False, 0.0, 13.0, 6.45)


def framing(view):
    aim = (-1.055, 0.0, 0.33)
    side = (0.10, -0.42, 1.84) if view == 0 else (-0.035, -1.0, 0.42)
    return aim, side, 3.23 if view == 0 else 3.18, Quaternion((0, 1, 0), -pi / 2)
