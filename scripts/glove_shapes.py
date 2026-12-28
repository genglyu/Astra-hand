"""One-piece mass standards for the fixed bench. No functional parts.

All figures use the same artificial test handle, filled bridge, bright cap,
and two retractable supports. Only the exterior envelope length and the
overall mass are based on published values. Regional weights are labels on
a synthetic ballast distribution, not physical parts or material densities.
"""

from dataclasses import dataclass

import numpy as np
from glove_prop191 import PROFILE, handle, panel, side, solid, solids


@dataclass(frozen=True)
class Outline:
    length: int
    rest: int
    halfspan: int
    halfwidth: int = 44
    offset: int = 0


OUTLINES = {
    "short92": Outline(195, 122, 7, 6),
    "short193": Outline(165, 108, 4, 4),
    "rear05": Outline(500, 194, 17),
    "compact171": Outline(490, 248, 18),
    "long191": Outline(900, 306, 33),
    PROFILE: Outline(865, 306, 33),
}


def silhouette(shape):
    return shape in OUTLINES


def foundation(short=False):
    reach = 71 if short else 104
    return [
        ("grip", handle(), 82, "rubber"),
        ("seat", side(17, [(-26, 56), (40, 56), (47, 70), (-44, 70)]), 22, "navy"),
        (
            "blank",
            side(9, [(21, 25), (reach, 25), (reach + 11, 59), (18, 59), (15, 39)]),
            18,
            "blank",
        ),
        (
            "guard",
            side(11, [(32, 22), (reach, 22), (reach + 5, 29), (27, 29)], 1),
            5,
            "navy",
        ),
    ]


def short(length):
    back = -49
    nose = length + back
    return [
        *foundation(True),
        (
            "lower",
            side(16, [(-38, 58), (nose - 1, 58), (nose - 1, 76), (-42, 77)]),
            46,
            "poly",
        ),
        (
            "back",
            side(
                14,
                [
                    (back, 78),
                    (-32, 70),
                    (nose - 7, 70),
                    (nose - 7, 94),
                    (back + 5, 94),
                    (back, 90),
                ],
            ),
            116,
            "navy",
        ),
        ("ridge", panel(8, -36, -18, 93, 99, 1), 4, "steel"),
        ("lip", panel(6, nose - 22, nose - 13, 93, 98, 1), 2, "steel"),
        ("plug", panel(14, nose - 9, nose, 70, 94), 10, "blank"),
        ("stripe", panel(14.5, -8, 0, 73, 92, 1), 1, "blue"),
    ]


def rear():
    return [
        *foundation(),
        (
            "back",
            side(
                21,
                [
                    (-238, 12),
                    (-193, 15),
                    (-119, 59),
                    (-42, 61),
                    (-35, 116),
                    (-238, 112),
                ],
            ),
            132,
            "navy",
        ),
        ("pad", panel(21, -242, -226, 4, 113), 24, "rubber"),
        (
            "lower_curve",
            side(14, [(-195, -81), (-151, -87), (-133, 46), (-177, 51)]),
            49,
            "poly",
        ),
        ("toe", panel(15, -196, -150, -88, -79, 1), 4, "blue"),
        ("spine", panel(19, -56, 112, 58, 116), 124, "navy"),
        (
            "front",
            side(
                21, [(88, 59), (115, 58), (222, 58), (230, 72), (217, 112), (94, 115)]
            ),
            107,
            "poly",
        ),
        (
            "top",
            side(12, [(-149, 111), (87, 111), (56, 151), (-128, 151)]),
            27,
            "steel",
        ),
        ("stripe", panel(12.5, -104, 12, 126, 140), 2, "blue"),
        ("rod", solid(246, 216, 82, 12), 12, "rubber"),
        ("plug", solid(258, 242, 82, 14), 9, "blank"),
    ]


def compact():
    return [
        *foundation(),
        ("pad", panel(17, -160, -140, -5, 113), 24, "rubber"),
        ("cheek", panel(14, -145, -45, 68, 105), 27, "steel"),
        (
            "spine",
            side(
                19,
                [(-59, 66), (-31, 58), (180, 58), (180, 114), (-48, 114), (-59, 105)],
            ),
            174,
            "navy",
        ),
        (
            "well",
            side(16, [(94, 15), (156, 21), (169, 71), (93, 69), (86, 49)]),
            39,
            "poly",
        ),
        (
            "upper_curve",
            side(14, [(112, -43), (152, -38), (151, 31), (101, 31)]),
            32,
            "rubber",
        ),
        (
            "lower_curve",
            side(14, [(132, -119), (171, -114), (151, -37), (111, -43)]),
            28,
            "rubber",
        ),
        (
            "toe",
            side(15, [(132, -124), (174, -119), (171, -110), (128, -115)], 1),
            4,
            "blue",
        ),
        ("front", panel(21, 164, 286, 58, 112), 85, "poly"),
        ("top", panel(10, -31, 269, 111, 120, 1), 12, "steel"),
        ("rear_ridge", panel(9, -37, -13, 119, 140), 5, "navy"),
        ("front_ridge", panel(9, 252, 267, 119, 140), 5, "navy"),
        ("stripe", panel(22, 206, 213, 62, 108, 1), 2, "blank"),
        ("rod", solid(318, 284, 84, 11), 12, "steel"),
        ("plug", solid(330, 314, 84, 14), 9, "blank"),
    ]


def contours(shape):
    if shape.startswith("short"):
        return short(OUTLINES[shape].length)
    if shape == "rear05":
        return rear()
    if shape == "compact171":
        return compact()
    if shape == "long191":
        # Change the far rear silhouette only. Keep the existing load near
        # the hand, its position, and both supporting surfaces unchanged.
        result = solids()
        for _, v, _, _ in result:
            v[:, 2] += np.minimum(0.0, v[:, 2] + 128.0) * (35.0 / 162)
        return result
    raise KeyError(shape)


def gauge(shape):
    parts = contours(shape)
    width = OUTLINES[shape].length
    assert np.isclose(np.ptp(np.concatenate([s[1] for s in parts])[:, 2]), width)
    total = sum(item[2] for item in parts)
    for name, points, weight, paint in parts:
        centre = 0.5 * (points.min(0) + points.max(0))
        yield name, (points - centre) * 0.001, centre, weight / total, paint
