"""Conservative two-piece collision envelope over each long-finger PIP pack.

The envelope is fixed to the two links. It cannot drive or lock a joint.
The real arches are taller when extended, so a separate mesh audit must
cover the whole motion, especially opening and unscheduled power cuts.
"""

from functools import lru_cache
from xml.etree import ElementTree as ET

import numpy as np
from glove_bow import MIDDLE, ROOT, bank
from glove_model import vec
from scipy.spatial import ConvexHull

DIGITS = ("thumb", "index", "middle", "ring", "pinky")
BITS = {k: 2 << i for i, k in enumerate(DIGITS)}
OTHER = 64
ALL_BITS = OTHER + sum(BITS.values())


@lru_cache(maxsize=12)
def profiles(angle):
    # Each half of the stack stays in the frame of its clamp. The distal
    # coordinates are the inverse rotation from the sampled arch bank.
    source = bank(MIDDLE)
    paths = source["positions"]
    angles = source["angles"]
    select = angles >= np.deg2rad(angle) - 1.0e-9
    half = paths.shape[2] // 2
    result = []
    radial = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
    pad = np.array([np.cos(radial), np.sin(radial)]).T
    for idx in (0, 1):
        if idx:
            theta = angles[select]
            rot = np.stack(
                [np.cos(theta), -np.sin(theta), np.sin(theta), np.cos(theta)], -1
            ).reshape((-1, 2, 2))
            samples = paths[select, :, half:, :]
            raw = np.einsum("nij,nabj->nabi", rot, samples).reshape(-1, 2)
        else:
            raw = paths[select, :, : half + 1, :].reshape(-1, 2)
        # Span the comb and its bedding as well as the free part of the leaf.
        clamp = np.array(
            [[12.0, 10.0], [20.0, 10.0], [20.0, 17.8], [14.0, 18.2], [0.0, 10.0]]
        )
        clamp[:, 0] *= 1.0 if idx else -1.0
        samples = np.r_[raw, clamp]
        slim = samples[ConvexHull(samples).vertices]
        # Reduce near-collinear mesh vertices by support directions. Include
        # the outward allowance in the measurement below.
        direction = np.arange(64) * np.pi / 32.0
        v = np.stack([np.cos(direction), np.sin(direction)], 0)
        outline = slim[np.unique((slim @ v).argmax(0))]
        result.append((outline, samples, pad))
    return result


@lru_cache(maxsize=12)
def shape(angle, allowance):
    sides = []
    for idx, (outline, samples, pad) in enumerate(profiles(angle)):
        cloud = (outline[:, None, :] + allowance * pad).reshape(-1, 2)
        hull = ConvexHull(cloud)
        # Check that all sampled lines, including the metal thickness,
        # are inside the fixed envelope over the stated flexion interval.
        support = hull.equations
        gap = -np.max(samples @ support[:, :2].T + support[:, 2])
        if gap < 0.04:
            raise ValueError((angle, allowance, gap))
        x, h = cloud[hull.vertices].T
        w = np.full_like(x, 3.85 + allowance)
        if idx:
            pts = np.r_[np.c_[x, -h, w], np.c_[x, -h, -w]]
        else:
            pts = np.r_[np.c_[47.0 + x, w, -h], np.c_[47.0 + x, -w, -h]]
        sides.append((pts, float(gap)))
    return sides


@lru_cache(maxsize=12)
def knuckle(angle, allowance):
    """Distal half of a dorsal MCP arch, carrier, rib and clamp."""
    data = bank(ROOT)
    select = data["angles"] >= np.deg2rad(min(angle, 75)) - 1.0e-9
    theta = data["angles"][select]
    rot = np.stack(
        [np.cos(theta), -np.sin(theta), np.sin(theta), np.cos(theta)], -1
    ).reshape((-1, 2, 2))
    p = data["positions"][select]
    distal = np.einsum("nij,nabj->nabi", rot, p[:, :, p.shape[2] // 2 :]).reshape(-1, 2)
    comb = np.array(
        [[2.46, 24.15], [23.2, 24.15], [29.0, 27.83], [29.0, 31.5], [20.0, 33.0]]
    )
    samples = np.r_[distal, comb]
    direction = np.arange(64) * np.pi / 32.0
    v = np.stack([np.cos(direction), np.sin(direction)], 0)
    outline = samples[np.unique((samples @ v).argmax(0))]
    radial = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
    pad = np.array([np.cos(radial), np.sin(radial)]).T
    cloud = (outline[:, None, :] + allowance * pad).reshape(-1, 2)
    hull = ConvexHull(cloud)
    x, h = cloud[hull.vertices].T
    w = np.full_like(x, 4.24 + allowance)
    return np.r_[np.c_[x, -h, w], np.c_[x, -h, -w]]


def mount(root, angle, *, clearance=1.0, visual=False):
    """Preserve original contacts. A pack meets only other digits and loads."""
    if angle <= 0:
        return
    for body in root.findall(".//body"):
        name = body.get("name", "").split("_")
        bit = (
            BITS.get(name[1], OTHER) if name[0] == "right" and len(name) > 1 else OTHER
        )
        if name[0] == "glove":
            continue
        for geom in body.findall("geom"):
            if geom.get("group") == "1" or geom.get("contype") == "0":
                continue
            geom.set("contype", str(int(geom.get("contype", "1")) | bit))
    parts = shape(angle, clearance) + [(knuckle(angle, clearance), None)]
    for holder, (points, _) in zip(("PP", "MP", "MCP_VL"), parts, strict=True):
        mesh = ("mc_cover_" if holder == "MCP_VL" else "pip_cover_") + holder
        ET.SubElement(
            root.find("asset"), "mesh", name=mesh, vertex=vec(points.ravel() * 0.001)
        )
        for digit in DIGITS[2:]:
            b = root.find(".//body[@name='right_" + digit + "_" + holder + "']")
            ET.SubElement(
                b,
                "geom",
                name=mesh + "_" + digit,
                type="mesh",
                mesh=mesh,
                density="0",
                priority="1",
                solref=".003 1",
                friction=".29 .001 .0002",
                condim="3",
                contype=str(BITS[digit]),
                conaffinity=str(ALL_BITS - BITS[digit]),
                group="1" if visual else "3",
                rgba=".055 .49 .54 1",
            )
