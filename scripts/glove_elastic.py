"""Mechanics and dimensions of a modular passive Wave 01 glove.

Lengths mm, angles rad, stress MPa, external torque N m and energy J.
Local coordinates for a finger are (s toward tip, y transverse, h dorsal).
Flexion rotates s toward -h. This module has no rendering or robot state.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import root

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/glove"


# Small reference inputs for reproducible controller trials from a clean clone.
def calibration_path(path):
    """Prefer newly generated laws, fall back to the versioned calibration."""
    if path.is_file():
        return path
    return ROOT / "models/glove" / path.relative_to(OUT)


DIGITS = ("index", "middle", "ring", "pinky")
FE = np.array([5, 9, 13, 18])
AA = FE + 1
PIP = FE + 2
DIP = FE + 3
PP_LENGTH = 47.0
MP_LENGTH = 31.5

# A light, pre-curved blade passes between two symmetric straight guides.
# The distal clamp is locked. Unused stock slides freely in the rear pocket.
X, W = np.polynomial.legendre.leggauss(16)
X = 0.5 * X
W = 0.5 * W


@dataclass(frozen=True)
class Leaf:
    name: str
    a: float  # half aperture
    height: float  # height of innermost strip above hinge
    pitch: float
    count: int
    width: float
    gauge: float
    natural_radius: float
    length: float  # cut length, including straight sections
    grip: float  # distal clamp insertion
    minimum: float
    maximum: float
    E: float = 185000.0
    rho: float = 0.0079

    @property
    def EI(self):
        return self.E * self.width * self.gauge**3 / 12.0

    @property
    def mass_g(self):
        return self.count * self.width * self.gauge * self.length * self.rho

    def plane(self, j):
        return self.height + self.pitch * j

    def bend(self, q, j=0):
        # The dimensionless bending energy uses the minimum of integral k^2
        # for a monotone curve of variable length. Cauchy-Schwarz gives
        # k(theta)=A/d sqrt(cos(theta)), symmetric about the end chord.
        # The straight stock contributes constant natural-curvature energy.
        q = np.asarray(q, float)
        a = self.a
        h = self.plane(j)
        C = np.cos(q / 2.0)
        S = np.sin(q / 2.0)
        chord = 2 * (a * C + h * S)
        if np.any(chord <= 0):
            raise ValueError("Overlapping guide mouths")
        f = np.sqrt(np.cos(q[..., None] * X))
        A = q * (f @ W)
        peak = A / chord
        length = chord * ((1.0 / f) @ W) / (f @ W)
        k0 = 1.0 / self.natural_radius
        energy = 0.5 * self.EI * (self.length * k0**2 - 2 * k0 * q + A * peak)
        moment = self.EI * (k0 - peak * np.sqrt(C) + 0.5 * peak**2 * (h * C - a * S))
        stress = 0.5 * self.E * self.gauge * np.maximum(abs(peak - k0), abs(k0))
        return {
            "torque": moment * 0.001,
            "energy": energy * 0.001,
            "span": length,
            "tail": self.length - self.grip - length,
            "peak": peak,
            "stress": stress,
        }

    def total(self, q):
        a = [self.bend(q, k) for k in range(self.count)]
        return {k: sum(w[k] for w in a) for k in ("torque", "energy")}

    def trace(self, q, j=0, n=48, ends=True):
        """Reference path s,h. End tangent is (cos q,-sin q)."""
        state = self.bend(q, j)
        h = self.plane(j)
        t = np.arange(1, n + 1)[:, None]
        alpha = q * (t - 0.5 + X) / n
        scale = (
            2
            * (self.a * np.cos(q / 2) + h * np.sin(q / 2))
            / (np.sqrt(np.cos(q * X)) @ W)
        )
        measure = (scale / n) * W / np.sqrt(np.cos(alpha - q / 2))
        ds = np.column_stack(
            [(measure * np.cos(alpha)).sum(1), -(measure * np.sin(alpha)).sum(1)]
        )
        pts = np.array([-self.a, h]) + np.vstack([np.zeros(2), ds.cumsum(0)])
        if not ends:
            return pts
        return np.vstack(
            [
                pts[0] - [state["tail"], 0.0],
                pts,
                pts[-1] + self.grip * np.array([np.cos(q), -np.sin(q)]),
            ]
        )

    def slope(self, q):
        step = 1.0e-5
        return abs(self.bend(q + step, 0)["span"] - self.bend(q - step, 0)["span"]) / (
            2 * step
        )


# Start with the four long fingers. Neither thumb opposition nor cupping of
# the fifth metacarpal is reduced to a single-plane flexure.
ROOT_LEAF = Leaf("MCP", 9.0, 29.9, 0.47, 6, 6.4, 0.25, 42.0, 75.8, 4.8, -10.0, 90.0)
MIDDLE_LEAF = Leaf("PIP", 6.5, 14.35, 0.46, 3, 6.4, 0.20, 26.0, 51.0, 8.0, 0.0, 100.0)


def perpendicular(u):
    return np.stack((-u[..., 1], u[..., 0]), axis=-1)


def rotate(p, a):
    return np.cos(a)[..., None] * p + np.sin(a)[..., None] * perpendicular(p)


@dataclass(frozen=True)
class Spring:
    """Twin interleaved planar spiral flexure, hub angle fixed by MCP-AA.

    The free beam starts and ends at clamped tabs. A matching symmetric arm
    cancels translation. A separate pivot carries out-of-plane loads.
    """

    r0: float = 2.75
    r1: float = 6.55
    turns: float = 1.6
    radial: float = 0.64
    depth: float = 4.5
    E: float = 200000.0
    hub: float = 2.28
    wall: float = 7.05
    outside: float = 8.1
    rho: float = 0.00765

    @property
    def EI(self):
        return self.E * self.depth * self.radial**3 / 12.0

    def line(self, n=96):
        a = np.linspace(0.0, 1.0, n + 1)
        r = self.r0 + (self.r1 - self.r0) * a
        theta = a * 2.0 * np.pi * self.turns
        return np.column_stack([r * np.cos(theta), r * np.sin(theta)])

    def solve(self, gamma, n=96):
        # Constrained geometrically exact planar inextensible Kirchhoff beam.
        # delta = changes of material angle at nodes. Mid-edge rotation
        # preserves each element's length exactly, including large rotations.
        p = self.line(n)
        links = np.diff(p, axis=0)
        length = np.linalg.norm(links, axis=1)
        rotated = rotate(p[0], gamma)
        diag = 1.0 / length[:-1] + 1.0 / length[1:]
        off = -1.0 / length[1:-1]
        K = np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)

        def evaluate(x, details=False):
            f = x[-2:]
            delta = np.r_[gamma, x[:-2], 0.0]
            edges = rotate(links, 0.5 * (delta[1:] + delta[:-1]))
            residual = rotated + edges.sum(0) - p[-1]
            rate = np.diff(delta) / length
            if details:
                return delta, edges, residual, rate, f
            slope = 0.5 * perpendicular(edges[1:] + edges[:-1])
            gradients = np.r_[rate[:-1] - rate[1:] + slope @ f, residual]
            jac = np.empty((n + 1, n + 1))
            ds = -0.25 * edges @ f
            H = (
                K
                + np.diag(ds[:-1] + ds[1:])
                + np.diag(ds[1:-1], -1)
                + np.diag(ds[1:-1], 1)
            )
            jac[:-2, :-2] = H
            jac[:-2, -2:] = slope
            jac[-2:, :-2] = slope.T
            jac[-2:, -2:] = 0.0
            return gradients, jac

        x0 = np.r_[np.linspace(gamma, 0.0, n + 1)[1:-1], 0.0, 0.0]
        res = root(evaluate, x0, jac=True, tol=1.0e-10)
        if np.max(abs(res.fun)) > 1.0e-7:
            raise RuntimeError("Spiral equilibrium failed")
        _delta, edges, error, rate, f = evaluate(res.x, True)
        du = -rate[0] + f @ perpendicular(rotated + 0.5 * edges[0])
        energy = self.EI * (rate**2 @ length)
        points = rotated + np.vstack([np.zeros(2), edges.cumsum(0)])
        return {
            "torque": -2 * self.EI * du * 0.001,
            "energy": energy * 0.001,
            "stress": 0.5 * self.E * self.radial * abs(rate).max(),
            "residual": np.linalg.norm(error),
            "center": points,
            "length": length.sum(),
            "reaction": self.EI * np.linalg.norm(f),
            "curvature": rate,
        }


SPIRAL = Spring()
SCALE = 0.68
DEPTH = 3.25
CENTRE = 17.2
PIN = 8.8


def drive(q):
    """For +q the PP rotates towards local -y. Rotor angle is -phi.
    Return phi, dphi/dq and the distance from the crank centre to the pin.
    """
    radius2 = CENTRE**2 + PIN**2 - 2.0 * CENTRE * PIN * np.cos(q)
    return (
        np.arctan2(PIN * np.sin(q), CENTRE - PIN * np.cos(q)),
        PIN * (CENTRE * np.cos(q) - PIN) / radius2,
        np.sqrt(radius2),
    )
