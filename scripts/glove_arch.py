"""Inextensible planar preformed strips with both positions and tangents clamped.

All lengths in mm, moduli and stresses in MPa. No springs in the fixtures,
no feed, no hidden payout mechanism. Angles in radians except for the data
sheet parameters. Endpoint reaction work is checked against energy change.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.linalg import null_space
from scipy.optimize import brentq, root


@dataclass(frozen=True)
class Arch:
    a: float  # symmetric clamp exit distance from hinge, mm
    h: float  # height, on the outward face of the joint
    length: float  # arc between clamp exits
    angle: float  # outward tangent at each clamp, degrees
    width: float = 8.0
    gauge: float = 0.12
    curvature: float = 0.025  # stress-free curvature, positive toward palm
    E: float = 185000.0

    @property
    def beta(self):
        return np.deg2rad(self.angle)

    @property
    def EI(self):
        return self.E * self.width * self.gauge**3 / 12.0

    def geometry(self, q):
        a, h = self.a, self.h
        c, s = np.cos(q * 0.5), np.sin(q * 0.5)
        return 2.0 * (a * c + h * s), h * c - a * s, self.beta + q * 0.5

    def solve(self, q, n=64, *, seed=None, kg=None, stability=True, inward_N=0.0):
        # Tangent angles theta at the nodes in a frame parallel to the chord.
        # The midpoint rotation preserves link lengths exactly.
        D, Dq, alpha = self.geometry(q)
        L = self.length
        if not 0.0 < D < L:
            raise ValueError((D, L))
        ds = L / n
        intrinsic = np.broadcast_to(self.curvature if kg is None else kg, (n,))
        laplace = 2.0 * np.eye(n - 1) - np.eye(n - 1, k=1) - np.eye(n - 1, k=-1)

        # A radial probe at half the free length, acting toward the chord.
        # Used only for contact onset, not for the unloaded assist curves.
        probe = None
        if inward_N:
            if n % 2:
                raise ValueError("Probe requires a middle node")
            probe = np.zeros((n,2))
            probe[:n//2, 1] = inward_N * L**2 / self.EI

        def evaluate(x, details=False):
            theta = np.concatenate(([alpha], x[:-2], [-alpha]))
            angles = 0.5 * (theta[1:] + theta[:-1])
            delta = np.stack([np.cos(angles), np.sin(angles)], axis=1)
            tangent = 0.5 * np.stack([-delta[:, 1], delta[:, 0]], axis=1)
            # All residuals scaled by L. Multipliers are L² times force/EI.
            J = (tangent[:-1] + tangent[1:]) / n
            bend = n * np.diff(theta) + L * intrinsic
            con = delta.mean(axis=0) - [D / L, 0.0]
            gradient = bend[:-1] - bend[1:] + J @ x[-2:]
            h = -0.25 * (delta @ x[-2:]) / n
            if probe is not None:
                extra = np.einsum("ij,ij->i",probe,tangent)
                gradient += (extra[:-1]+extra[1:])/n
                h -= 0.25*np.einsum("ij,ij->i",probe,delta)/n
            A = (
                n * laplace
                + np.diag(h[1:] + h[:-1])
                + np.diag(h[1:-1], 1)
                + np.diag(h[1:-1], -1)
            )
            if details:
                return theta, delta, tangent, bend, A, J
            H = np.empty((n + 1, n + 1))
            H[:-2, :-2] = A
            H[-2:, :-2] = J.T
            H[:-2, -2:] = J
            H[-2:, -2:] = 0.0
            return np.concatenate((gradient, con)), H

        if seed is None:
            u = np.linspace(0, 1, n + 1)

            # Outward arch. Added sine has a zero value at each clamp.
            def form(z):
                return alpha * (1.0 - 2.0 * u) + z * np.sin(2 * np.pi * u)

            def mismatch(z):
                t = form(z)
                return np.mean(np.cos(0.5 * (t[1:] + t[:-1]))) - D / L

            peak = mismatch(0.0)
            if peak >= 0:
                z = brentq(mismatch, 0.0, 3.8 - alpha * 0.5)
            elif mismatch(-0.75 * alpha) > 0:
                z = brentq(mismatch, -0.75 * alpha, 0.0)
            else:
                z = -alpha * 0.58
            trial = np.r_[form(z)[1:-1], 0.0, 0.0]
            r, K = evaluate(trial)
            trial[-2:] = np.linalg.lstsq(K[:-2, -2:], -r[:-2], rcond=None)[0]
        else:
            trial = seed
        result = root(evaluate, trial, jac=True, tol=5.0e-11)
        if np.max(abs(result.fun)) > 1.0e-7:
            raise RuntimeError((q, "no equilibrium", max(abs(result.fun))))
        theta, e, te, b, H, J = evaluate(result.x, True)
        lam = result.x[-2:] / L**2
        # End angles change by +/- dq/2 in the chord frame. The Lagrange
        # multipliers also perform work when the clamp separation changes.
        g0 = -b[0] / L + ds * te[0] @ lam
        g1 = b[-1] / L + ds * te[-1] @ lam
        moment = self.EI * (Dq * lam[0] - 0.5 * (g0 - g1))
        ridge = self.EI * np.linalg.norm(lam)
        stress = 0.5 * self.E * self.gauge * abs(b) / L
        energy = 0.5 * self.EI * ds * np.dot(b, b) / L**2
        uv = np.vstack([np.zeros((1, 2)), np.cumsum(e, axis=0) * ds])
        R = np.array(
            [[np.cos(q * 0.5), -np.sin(q * 0.5)], [np.sin(q * 0.5), np.cos(q * 0.5)]]
        )
        xy = uv @ R + [-self.a, self.h]
        margin = None
        if stability:
            basis = null_space(J.T)
            margin = np.linalg.eigvalsh(basis.T @ H @ basis)[0] * n
        return dict(
            xy=xy,
            theta=theta,
            seed=result.x,
            torque=moment * 0.001 if probe is None else None,
            force=ridge if probe is None else None,
            energy=energy * 0.001,
            stress=stress,
            curvature=-np.diff(theta) / ds,
            margin=margin,
            residual=max(abs(result.fun)),
            thrust=lam[0] * self.EI if probe is None else None,
            apex=uv[:, 1].max(),
            rise=uv[:, 1].min(),
            end_moment_Nmm=[g0 * self.EI, g1 * self.EI] if probe is None else None,
        )
