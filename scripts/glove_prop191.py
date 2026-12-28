"""A one-piece, inert QBZ-191 silhouette for contact tests on a bench.

Original approximate exterior in the frame of glove_rig. Each region below
is a solid convex proxy on the same free body. No internal geometry, moving
parts, actuation or attachment to the hand. The sealed front, filled guard
and high-visibility bands distinguish this load from functional hardware.
"""

from xml.etree import ElementTree as ET

import numpy as np
from glove_model import vec

PROFILE = "qbz191"
PAINT = {
    "navy": "0.130 0.204 0.254 1",
    "rubber": "0.074 0.105 0.150 1",
    "poly": "0.198 0.328 0.385 1",
    "blue": "0.137 0.471 0.571 1",
    "steel": "0.302 0.404 0.458 1",
    "blank": "0.988 0.480 0.085 1",
    "ivory": "0.797 0.917 0.902 1",
}


def side(span, points, bevel=2.0):
    """Extrude a YZ silhouette with a small edge break at each cheek."""
    p = np.array(points, float)
    c = p.mean(0)
    parts = []
    for face in (-1, 1):
        for a, k in ((span - bevel, 0.0), (span, bevel)):
            inset = (p - c) * (k / np.maximum(1.0, abs(p - c).max(0)))
            parts.append(np.c_[np.full(len(p), a * face), (p - inset)[:, ::-1]])
    return np.concatenate(parts)


def panel(span, back, front, lower, upper, bevel=2.0):
    return side(
        span, [(back, lower), (front, lower), (front, upper), (back, upper)], bevel
    )


def handle():
    # Rounded rectangle with a swept-back heel. A change of hand contact
    # can now induce rotation and/or axial slip on a non-circular surface.
    a = np.arange(40) * (np.pi / 20)
    x = np.sign(np.cos(a)) * abs(np.cos(a)) ** 0.78
    z = np.sign(np.sin(a)) * abs(np.sin(a)) ** 0.78
    return np.vstack(
        [
            np.column_stack([w * x, np.full(len(a), y), d * z + c])
            for y, w, d, c in (
                (-66, 17.8, 21.0, -12.0),
                (-61, 19.7, 23.1, -11.0),
                (-23, 19.6, 23.6, -3.0),
                (36, 18.3, 21.4, 10.5),
                (60, 16.4, 20.3, 16.0),
            )
        ]
    )


def solid(front, back, y, r):
    a = np.arange(24) * np.pi / 12
    return np.concatenate(
        [
            np.c_[r * np.sin(a), y + r * np.cos(a), np.full(len(a), z)]
            for z in (back, front)
        ]
    )


def solids():
    # Nominal region weights in arbitrary units, normalized as a single
    # object. These values are fixture assumptions, not measured data.
    return [
        ("grip", handle(), 82, "rubber"),
        ("seat", side(17, [(-26, 56), (40, 56), (47, 70), (-44, 70)]), 22, "navy"),
        (
            "pad",
            side(19, [(-290, -13), (-271, -16), (-265, 102), (-287, 102)]),
            28,
            "rubber",
        ),
        (
            "cheek",
            side(21, [(-273, 59), (-110, 61), (-98, 91), (-128, 105), (-274, 105)]),
            55,
            "poly",
        ),
        (
            "brace",
            side(14, [(-275, -9), (-245, -6), (-115, 62), (-143, 72), (-274, 14)]),
            26,
            "navy",
        ),
        ("heel", side(15, [(-273, -9), (-240, 7), (-239, 71), (-273, 86)]), 12, "poly"),
        ("neck", panel(15, -128, -37, 66, 99), 33, "rubber"),
        (
            "back",
            side(18, [(-62, 59), (4, 59), (3, 115), (-47, 115), (-62, 105)]),
            35,
            "navy",
        ),
        (
            "spine",
            side(
                20,
                [(-28, 65), (196, 65), (200, 111), (182, 119), (-34, 119), (-42, 102)],
            ),
            169,
            "navy",
        ),
        ("belly", side(16, [(-7, 56), (178, 53), (195, 75), (-9, 77)]), 54, "poly"),
        (
            "blank",
            side(9, [(21, 25), (104, 25), (119, 59), (18, 59), (15, 39)]),
            18,
            "blank",
        ),
        ("guard", side(11, [(32, 22), (104, 22), (109, 29), (27, 29)], 1), 5, "navy"),
        (
            "well",
            side(16, [(94, 15), (166, 21), (179, 71), (93, 69), (86, 49)]),
            45,
            "navy",
        ),
        (
            "upper_curve",
            side(13.8, [(107, -36), (169, -25), (164, 36), (99, 34)]),
            32,
            "poly",
        ),
        (
            "mid_curve",
            side(13.8, [(123, -77), (182, -56), (169, -22), (106, -32)]),
            25,
            "poly",
        ),
        (
            "lower_curve",
            side(13.8, [(150, -119), (203, -87), (181, -53), (122, -74)]),
            25,
            "poly",
        ),
        (
            "toe",
            side(15.3, [(152, -124), (209, -90), (203, -81), (146, -114)], 1),
            6,
            "rubber",
        ),
        (
            "front",
            side(
                22,
                [
                    (182, 64),
                    (201, 58),
                    (390, 58),
                    (400, 68),
                    (400, 109),
                    (387, 118),
                    (185, 118),
                ],
            ),
            140,
            "poly",
        ),
        ("top", panel(11, -43, 397, 117, 124, 1), 22, "rubber"),
        (
            "rear_ridge",
            side(11, [(-35, 123), (3, 123), (-5, 147), (-31, 147)]),
            12,
            "navy",
        ),
        (
            "forward_ridge",
            side(10, [(370, 121), (398, 121), (397, 151), (391, 151), (382, 132)]),
            8,
            "navy",
        ),
        ("shoulder", solid(430, 393, 84, 16), 31, "navy"),
        ("rod", solid(533, 421, 84, 10), 47, "steel"),
        ("plug", solid(575, 526, 84, 14), 20, "blank"),
    ]


def gauge():
    parts = solids()
    total = sum(item[2] for item in parts)
    for name, points, weight, paint in parts:
        centre = 0.5 * (points.min(0) + points.max(0))
        yield name, (points - centre) * 0.001, centre, weight / total, paint


def style(body):
    """Cosmetic markings. These add no collision, inertia or friction."""

    def mark(pos, half, paint, angle=0):
        a = np.deg2rad(angle * 0.5)
        ET.SubElement(
            body,
            "geom",
            type="box",
            pos=vec(np.array(pos) * 0.001),
            size=vec(np.array(half) * 0.001),
            quat=vec([np.cos(a), np.sin(a), 0, 0]),
            mass="0",
            contype="0",
            conaffinity="0",
            rgba=PAINT[paint],
        )

    for d in (-1, 1):
        mark((21 * d, 85, -246), (0.5, 14, 5), "blank")
        mark((21 * d, 85, -233), (0.5, 14, 2), "ivory")
        mark((20 * d, 99, 102), (1.3, 9, 47), "rubber")
        mark((21 * d, 99, 112), (1, 5.0, 34), "steel")
        mark((20 * d, 84, 56), (0.8, 1.6, 81), "steel")
        mark((20 * d, 92, 3), (0.8, 11, 21), "blue")
        mark((22 * d, 83, 293), (0.8, 6.5, 88), "navy")
        for i in range(8):
            mark((22 * d, 104, 215 + i * 22), (0.8, 4.0, 7.0), "rubber", 8)
            mark((22 * d, 68, 215 + i * 22), (0.8, 2.7, 6.8), "rubber")
        for z in (290, 302):
            mark((23 * d, 89, z), (0.75, 24.5, 3.2), "blank")
        for z in (112, 128, 144):
            mark((13.8 * d, -6, z + 1), (0.45, 22, 1.9), "navy", -7)
            mark((13.8 * d, -46, z + 11), (0.45, 17, 1.9), "navy", -20)
            mark((13.8 * d, -80, z + 29), (0.45, 18, 1.9), "navy", -32)
    for z in np.arange(6, 370, 11):
        mark((0, 125.1, z), (11, 1.25, 3.1), "navy")
