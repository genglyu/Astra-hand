"""Interchangeable rigid fingernails for the original Wave distal links.

The Wave terminal frame has +X towards the fingertip and +Y into the
volar pad. Extension is measured from the forward-most collision hull
(hardware OR elastomer). All profile dimensions are in millimetres.
"""

from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from t800_model import text

DIGITS = ("thumb", "index", "middle", "ring", "pinky")
TIP = dict(zip(DIGITS, (32.39, 27.59, 27.59, 27.65, 27.65), strict=True))


def profile(digit, extension=1.6):
    """Shallow transverse arch, tapered free edge and rounded planform."""
    if not (0 <= extension <= 4.0):
        raise ValueError("Extension is specified in mm from 0 to 4.")
    thumb = digit == "thumb"
    tip = TIP[digit] + extension
    base = 16.0 if thumb else 12.0
    width = 5.65 if thumb else 4.65
    pts = []
    # The underside follows the hard dorsal cover and lifts free of it
    # near the distal radius. A single convex solid avoids internal seams.
    for s in np.linspace(-1.0, 1.0, 17):
        cap = 1.0 - np.sqrt(max(0.0, 1.0 - s**2))
        x0 = base + 3.1 * cap
        x1 = tip - 2.45 * cap
        for x in (x0, x0 + 2.0, tip - 3.4, x1 - 0.15, x1):
            r = (x - base) / (tip - base)
            y = (-10.42 if thumb else -8.50) + (0.025 if thumb else 0.043) * (x - base)
            y += 0.48 * s * s + 0.86 * max(0.0, r - 0.45) ** 2
            # Ends round off into a blunt ~0.30 mm edge.
            thick = 0.76 - 0.28 * r - 0.18 * max(0.0, 1.0 - max(0.0, x1 - x) / 0.15)
            for sign in [-1.0, 1.0]:
                pts.append([x, y - 0.19 + sign * thick / 2.0, s * width])
    return np.array(pts) * 0.001


def solid(points, density=1200.0):
    """Mass, COM and inertia by integrating tetrahedra of the actual convex hull."""
    hull = ConvexHull(points)
    faces = hull.simplices
    p = points[faces]
    origin = points.mean(0)
    v = np.concatenate([p, np.broadcast_to(origin, (len(p), 1, 3))], axis=1)
    weights = np.abs(np.linalg.det(p - origin)) * density / 6.0
    mass = weights.sum()
    center = (weights @ v.mean(1)) / mass
    v -= center
    s = v.sum(1)
    moment = (
        np.einsum("i,ijk,ijl->kl", weights, v, v)
        + np.einsum("i,ik,il->kl", weights, s, s)
    ) / 20.0
    inertia = np.eye(3) * np.trace(moment) - moment
    if not np.isclose(hull.volume * density, mass, rtol=1e-10, atol=1e-14):
        raise ValueError("Invalid nail hull")
    return mass, center, inertia


def combine(body, delta):
    inertia = body.find("inertial")
    m = float(inertia.get("mass"))
    p = np.fromstring(inertia.get("pos"), sep=" ")
    q = np.fromstring(inertia.get("quat"), sep=" ")
    R = Rotation.from_quat(q, scalar_first=True).as_matrix()
    J = R @ np.diag(np.fromstring(inertia.get("diaginertia"), sep=" ")) @ R.T
    extra, com, K = delta
    d = p - com
    total = m + extra
    J += K + m * extra / total * ((d @ d) * np.eye(3) - np.outer(d, d))
    eig, V = np.linalg.eigh(J)
    V[:, 2] = np.cross(V[:, 0], V[:, 1])
    quat = Rotation.from_matrix(V).as_quat(scalar_first=True)
    inertia.attrib.update(
        pos=text((m * p + extra * com) / total),
        mass=str(total),
        quat=text(quat),
        diaginertia=text(eig),
    )


def attach(root, extension=1.6, *, digits=DIGITS, friction=0.38, density=1200.0):
    """Add visible collision solids and their inertia. No extra motor or joint."""
    masses = {}
    for digit in digits:
        key = "nail_" + digit
        body = root.find(f".//body[@name='right_{digit}_DP']")
        if body is None or body.find(f"geom[@name='{key}']") is not None:
            raise ValueError(f"Missing link or repeated nail on {digit}")
        points = profile(digit, extension)
        delta = solid(points, density)
        combine(body, delta)
        masses[digit] = float(delta[0] * 1000.0)
        ET.SubElement(root.find("asset"), "mesh", name=key, vertex=text(points.ravel()))
        ET.SubElement(
            body,
            "geom",
            type="mesh",
            mesh=key,
            name=key,
            group="1",
            density="0",
            contype="1",
            conaffinity="1",
            rgba=".96 .76 .49 1",
            condim="4",
            priority="4",
            friction=text([friction, 0.00032, 0.00006]),
            solref=".0015 1",
            solimp=".95 .995 .0004",
        )
    return masses
