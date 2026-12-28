"""Free weighted pens on a fixed Wave 01. Physical truth lives only in this module.

Lengths in the trial manifest are mm, angles radians, mass g. Changing
internal ballast never moves the geometric center or the camera markings.
"""

from copy import copy, deepcopy
from functools import lru_cache
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from hand import ROOT, axis, model
from mujoco.rollout import Rollout
from scipy.spatial.transform import Rotation
from spin import placement

BASE = ROOT / "outputs/v4/pen"
WORK = ROOT / ".cache/adapt"
SOURCE = ROOT / "models/spin_feedback.npz"
PIVOT = np.array([2.25, -20.7, 89.9])
U0 = placement(2)[1]
Q0 = placement(2)[0]
TARGET = np.array([12.97, -24.69, 142.23])
FRAC = 2 / 7


def compact(root):
    """Omit visual-only meshes while retaining the original collision hulls and inertia."""
    for body in root.iter("body"):
        for geom in body.findall("geom"):
            if (
                geom.get("mesh")
                and geom.get("contype") == geom.get("conaffinity") == "0"
            ):
                assert float(geom.get("density")) == 0.0
                body.remove(geom)
    assets = root.find("asset")
    needed = {g.get("mesh") for g in root.iter("geom")}
    for a in list(assets):
        if a.tag != "mesh" or a.get("name") not in needed:
            assets.remove(a)
    return root


def xml(mass=14.0, com=14.0, mu=0.7, frac=FRAC, end_mm=None, *, audit=True, full=False):
    root = model(slug_mm=com / frac, audit=audit, as_xml=True)
    root.find("option").set("gravity", "0 0 -9.81")
    barrel = root.find(".//geom[@name='barrel']")
    barrel.set("mass", str(mass * (1 - frac) * 0.001))
    barrel.set("friction", f"{mu} .0002 .0001")
    insert = root.find(".//geom[@name='insert']")
    insert.set("mass", str(mass * frac * 0.001))
    if end_mm is not None:
        if not 8.0 < end_mm <= 57.0 or abs(com) >= frac * end_mm:
            raise ValueError("Invalid two-insert pen")
        second = deepcopy(insert)
        second.set("name", "insert_b")
        root.find(".//body[@name='pen']").append(second)
        for s, geom in ((1, insert), (-1, second)):
            geom.set("pos", f"0 0 {s * end_mm * 0.001:.12g}")
            geom.set("mass", str(0.0005 * mass * (frac + s * com / end_mm)))
    return root if full else compact(root)


def plant(*args, **kwargs):
    m = mj.MjModel.from_xml_string(
        ET.tostring(xml(*args, **kwargs), encoding="unicode")
    )
    assert (
        m.nv == 28
        and m.nu == 22
        and not m.neq
        and np.array_equal(m.opt.gravity, [0, 0, -9.81])
    )
    return m


@lru_cache(maxsize=1)
def inertias():
    # Obtain the exact centered capsule/cylinder inertias from MuJoCo.
    fractions = np.array([0.20, 0.40])
    values = np.stack(
        [plant(com=0, frac=f).body("pen").inertia.copy() / 0.014 for f in fractions]
    )
    return np.linalg.solve(np.column_stack([1 - fractions, fractions]), values)


def configure(m, mass, com, mu, frac=FRAC, end_mm=None, d=None):
    """Exact barrel plus one or two ballast inertias. All inserts are invisible
    and collisionless. The compact simulation can use a single proxy geom,
    since only the rigid body's composite inertia enters dynamics.
    """
    shift = com * 0.001
    if mass <= 0 or not 0 < frac < 1 or abs(shift / frac) > 0.05700001:
        raise ValueError("Invalid ballast")
    b = m.body("pen")
    frames = mj.mjtSameFrame
    if m.body_sameframe[b.id] not in (
        frames.mjSAMEFRAME_BODY,
        frames.mjSAMEFRAME_BODYROT,
    ):
        raise ValueError("The pen inertia axes must match its body axes")
    # A free body compiled with zero offset may have a diagonal mass matrix
    # sparsity pattern. Moving its COM would require recompiling the joints.
    if shift and m.body_simple[b.id]:
        raise ValueError("Use plant() with an off-centre template for varying ballast")
    if shift:
        m.body_sameframe[b.id] = frames.mjSAMEFRAME_BODYROT
    m.geom_sameframe[m.geom("insert").id] = frames.mjSAMEFRAME_BODYROT
    b.ipos[2] = shift
    # MuJoCo's single collision leaf is stored in the body's inertia frame.
    # mj_setConst updates dynamics but does not rebuild the compiled BVH.
    # Keep both ends inside the broad phase as the internal ballast moves.
    leaf = m.body_bvhadr[b.id]
    barrel = m.geom("barrel").id
    if (
        leaf < 0
        or m.body_bvhnum[b.id] != 1
        or m.bvh_nodeid[leaf] != barrel
        or b.iquat[0] != 1.0
        or m.geom_sameframe[barrel] != frames.mjSAMEFRAME_BODY
    ):
        raise ValueError("Unexpected pen collision or inertia frame")
    m.bvh_aabb[leaf, :3] = m.geom_aabb[barrel, :3] - b.ipos
    b.mass[0] = mass * 0.001
    m.geom("insert").pos[2] = shift / frac
    residual = shift**2 * (1 - frac) / frac
    if end_mm is not None:
        if not 8.0 < end_mm <= 57.0 or abs(com) >= frac * end_mm:
            raise ValueError("Invalid two-insert pen")
        residual = frac * (end_mm * 0.001) ** 2 - shift**2
        m.geom("insert").pos[2] = end_mm * 0.001
    tensor = np.array([1 - frac, frac]) @ inertias()
    tensor[:2] += residual
    b.inertia[:] = mass * 0.001 * tensor
    m.geom("barrel").friction[0] = mu
    mj.mj_setConst(m, d if d is not None else mj.MjData(m))


def starts(x, height=0.0, pitch=0.0, yaw=0.0, lateral=0.0, fingers=0.0):
    """Start around the geometric midpoint. No mass, inertia or friction arguments."""
    x = np.atleast_1d(x)
    out = np.zeros((len(x), 58))
    q = out[:, 1:30]
    q[:] = Q0
    q[:, :22] += fingers
    angles = np.column_stack(
        [
            np.zeros_like(x),
            np.broadcast_to(pitch, x.shape),
            np.broadcast_to(yaw, x.shape),
        ]
    )
    q[:, 25:] = (
        Rotation.from_rotvec(angles) * Rotation.from_quat(Q0[25:], scalar_first=True)
    ).as_quat(scalar_first=True)
    q[:, 22:25] += (14 * axis(Q0[25:]) + x[:, None] * axis(q[:, 25:])) * 0.001
    q[:, 24] += np.asarray(height) * 0.001
    q[:, 23] += np.asarray(lateral) * 0.001
    return out


def grasp(rng, n, strength=1.0):
    """Independent variation of pre-shape, aperture, shaft translation and axis."""

    def rnd(amplitude):
        return strength * rng.uniform(-amplitude, amplitude, n)

    q = np.zeros((n, 22))
    q[:, [0, 2, 4, 5, 7, 8, 9, 11, 12]] = rng.uniform(-0.09, 0.09, (n, 9)) * strength
    q[:, [1, 3, 6, 10]] = rng.uniform(-0.018, 0.018, (n, 4)) * strength
    q[:, [13, 18]] = rnd(0.04)[:, None] + rng.uniform(-0.020, 0.020, (n, 2)) * strength
    q[:, [14, 19]] = rng.uniform(-0.012, 0.012, (n, 2)) * strength
    q[:, [15, 16, 20, 21]] = rng.uniform(-0.06, 0.06, (n, 4)) * strength
    q[:, 17] = rng.uniform(0, 0.018, n) * strength
    return starts(rnd(4.5), rnd(2.0), rnd(0.043), rnd(0.026), rnd(0.66), q)


class Batch:
    def __init__(self, jobs=8):
        m = self.base = plant()
        self.pool = Rollout(nthread=jobs)
        self.ds = [mj.MjData(m) for _ in range(jobs)]
        self.models = []
        self.const = mj.MjData(m)
        self.size = jobs * 8

    def prepare(self, domains):
        while len(self.models) < len(domains):
            self.models.append(copy(self.base))
        for m, z in zip(self.models, domains):
            configure(m, *z, d=self.const)
        return np.arange(len(domains))

    def rollout(self, idx, x, commands):
        # Commands at 500 Hz, all contacts and state transitions at 1 kHz.
        return self.pool.rollout(
            [self.models[i] for i in idx], self.ds, x, commands.repeat(2, axis=-2)
        )

    def close(self):
        self.pool.close()
