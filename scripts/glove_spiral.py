"""Geometry of a monolithic two-arm rotary return insert and stress model.

Plane stress, quadratic triangles, finite rotations and a clamped centre and
rim. This checks in-plane motion only. It is not a fatigue qualification.
"""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from time import monotonic

import numpy as np
import shapely as sh
from glove_elastic import OUT, SPIRAL, rotate
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from shapely.geometry import LineString, Point, Polygon, box


def disk(r, n=40):
    return Point(0.0, 0.0).buffer(r, quad_segs=n)


def outline(s=SPIRAL, fillet=0.23, steps=176, *, plate=True):
    # Cut a two-arm spiral from plate. Local s,y in the MCP-FE carrier.
    # Rounded root transitions reduce the bending peak at the clamping shoes.
    hub = disk(s.hub)
    rim = disk(s.outside).intersection(box(-9, -7.84, 9, 7.84)).difference(disk(s.wall))
    p = s.line(steps)
    arm = LineString(p).buffer(s.radial / 2, quad_segs=8, join_style="mitre")
    for i, side in ((0, -1), (-1, 1)):
        end = p[i]
        unit = end / np.linalg.norm(end)
        transverse = np.array([-unit[1], unit[0]])
        # A wider shoe where the beam ends. Neither blade is attached by
        # a point or a friction weld to the carrier.
        xy = np.array([[-0.04, -0.36], [0.68, -0.54], [0.68, 0.54], [-0.04, 0.36]])
        root = end + side * xy[:, :1] * unit + xy[:, 1:] * transverse
        arm = arm.union(Polygon(root))
    material = sh.union_all(
        [arm, sh.affinity.rotate(arm, 180, origin=(0, 0)), hub, rim]
    )
    m = material.buffer(fillet, quad_segs=10).buffer(-fillet, quad_segs=10)
    if plate:
        bore = disk(1.52).intersection(box(-1.30, -2.0, 1.30, 2.0))
        m = m.difference(bore)
    else:
        # Remove only material that rotates rigidly during testing.
        m = m.difference(disk(s.hub - 0.07)).intersection(disk(s.wall + 0.07))
    m = m.simplify(0.0008, preserve_topology=True)
    if m.geom_type != "Polygon" or len(m.interiors) != 3 or not m.is_valid:
        raise ValueError("Insert voids or connectivity invalid")
    return m


def quadratic(poly, area, max_angle=27.0):
    import triangle

    nodes = []
    segments = []
    holes = []
    for j, line in enumerate([poly.exterior, *poly.interiors]):
        i = len(nodes)
        ring = list(line.coords)[:-1]
        nodes += ring
        n = len(ring)
        segments += [(i + k, i + (k + 1) % n) for k in range(n)]
        if j:
            holes.append(Polygon(line).representative_point().coords[0])
    parts = triangle.triangulate(
        {"vertices": nodes, "segments": segments, "holes": holes},
        f"pq{max_angle:.0f}a{area:.6f}Q",
    )
    el = parts["triangles"]
    v = parts["vertices"]
    lines = el[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    unique, inv = np.unique(np.sort(lines, axis=1), axis=0, return_inverse=True)
    points = np.vstack((v, v[unique].mean(1)))
    cells = np.column_stack([el, len(v) + inv.reshape(-1, 3)])
    return points, cells


def canonical(t):
    # Derivatives of six quadratic shape functions with respect to r and s.
    a, b, c = t
    return np.array(
        [
            [1.0 - 4 * a, 1.0 - 4 * a],
            [4 * b - 1.0, 0.0],
            [0.0, 4 * c - 1.0],
            [4 * (a - b), -4 * b],
            [4 * c, 4 * b],
            [-4 * c, 4 * (a - c)],
        ]
    )


class Plate:
    def __init__(self, s, area, fillet=0.23):
        self.s = s
        self.shape = outline(s, fillet, plate=False)
        self.X, self.tri = quadratic(self.shape, area)
        self.ne = len(self.tri)
        p = self.X[self.tri]
        edges = p[:, 1:3] - p[:, :1]
        det = np.linalg.det(edges)
        assert np.min(det) > 0.0
        self.volume = det * 0.5 * s.depth
        C = np.stack([canonical(np.roll([2 / 3, 1 / 6, 1 / 6], j)) for j in range(3)])
        self.grad = C[None] @ np.linalg.inv(edges)[:, None].swapaxes(-1, -2)
        # Verify the affine patch test at each quadrature point.
        self.volume = self.volume[:, None] / len(C)
        np.testing.assert_allclose(
            (p.transpose(0, 2, 1)[:, None] @ self.grad) - np.eye(2), 0.0, atol=1.0e-8
        )
        radius = np.linalg.norm(self.X, axis=1)
        self.hub = radius < s.hub - 0.058
        self.rim = radius > s.wall + 0.058
        self.lock = np.repeat(self.hub | self.rim, 2)
        self.active = np.flatnonzero(~self.lock)
        self.dofs = (2 * self.tri[:, :, None] + np.arange(2)).reshape(-1, 12)
        self.r = np.repeat(self.dofs, 12, axis=1).ravel()
        self.c = np.tile(self.dofs, (1, 12)).ravel()
        nu = 0.29
        self.D = (
            s.E
            / (1 - nu**2)
            * np.array([[1.0, nu, 0.0], [nu, 1.0, 0.0], [0.0, 0.0, (1 - nu) / 2]])
        )
        self.start = self.X.copy()
        self.ang = 0.0

    def system(self, x):
        g = self.grad
        F = x[self.tri].transpose(0, 2, 1)[:, None] @ g
        eps = 0.5 * (F.swapaxes(-1, -2) @ F - np.eye(2))
        vec = eps[..., [0, 1, 0], [0, 1, 1]] * [1.0, 1.0, 2.0]
        stress = vec @ self.D
        S = stress[..., [[0, 2], [2, 1]]]
        dx = g[:, :, :, 0, None, None]
        dy = g[:, :, :, 1, None, None]
        fx = F[:, :, None, :, 0, None]
        fy = F[:, :, None, :, 1, None]
        B = np.concatenate([dx * fx, dy * fy, dx * fy + dy * fx], axis=-1).reshape(
            self.ne, -1, 12, 3
        )
        v = self.volume[..., None, None]
        load = (B @ stress[..., None] * v).sum(axis=1).reshape(-1)
        force = np.bincount(self.dofs.ravel(), weights=load, minlength=self.X.size)
        k = (B @ self.D @ B.swapaxes(-1, -2) * v).sum(axis=1)
        kg = (g @ S @ g.swapaxes(-1, -2) * v).sum(axis=1)
        k[:, 0::2, 0::2] += kg
        k[:, 1::2, 1::2] += kg
        K = coo_matrix((k.ravel(), (self.r, self.c)), shape=(x.size, x.size)).tocsr()
        strain_energy = 0.5 * ((vec * stress).sum(axis=-1) * self.volume).sum()
        return K, force, strain_energy, F, S

    def solve(self, gamma):
        X = self.X
        active = self.active
        x = self.start.copy()
        # Increment the boundary in the tangent problem before Newton updates.
        K, f, *_ = self.system(x)
        dx = np.zeros_like(x)
        dx[self.hub] = rotate(X[self.hub], gamma) - x[self.hub]
        rhs = -f - K @ dx.ravel()
        dx.ravel()[active] = spsolve(K[active, :][:, active], rhs[active])
        x += dx
        for k in range(32):
            K, f, energy, F, S = self.system(x)
            err = abs(f[active]).max()
            if err < 2.0e-6:
                break
            dx = spsolve(K[active, :][:, active], -f[active])
            x.ravel()[active] += dx
        if err > 2.0e-5:
            raise RuntimeError(f"Equilibrium residual {err}")
        self.start = x
        self.ang = gamma
        arm = x[self.hub]
        r = f.reshape(-1, 2)[self.hub]
        torque = arm[:, 0] @ r[:, 1] - arm[:, 1] @ r[:, 0]
        scale = np.linalg.det(F)
        if scale.min() <= 0.0:
            raise ValueError("Inverted element")
        sigma = F @ S @ F.swapaxes(-1, -2) / scale[..., None, None]
        a, b, c = sigma[..., 0, 0], sigma[..., 1, 1], sigma[..., 0, 1]
        vm = np.sqrt(a * a - a * b + b * b + 3 * c * c)
        vm_max = vm.max(1)
        vertex = self.tri[vm_max.argmax(), :3]
        self.vm = vm_max
        contours = []
        # A valid deformed mesh boundary excludes inter-arm contact.
        from scipy.spatial import cKDTree

        tree = cKDTree(self.X)
        for ring in [self.shape.exterior, *self.shape.interiors]:
            dist, index = tree.query(np.asarray(ring.coords))
            if dist.max() > 1e-6:
                raise RuntimeError("Lost boundary node")
            contours.append(x[index])
        shape = Polygon(contours[0], contours[1:])
        return {
            "angle_deg": float(np.rad2deg(gamma)),
            "torque": float(-0.001 * torque),
            "energy": float(0.001 * energy),
            "peak_MPa": float(vm.max()),
            "p99_MPa": float(np.quantile(vm, 0.99)),
            "peak_xy_mm": X[vertex].mean(0).tolist(),
            "residual_N": float(err),
            "min_det": float(scale.min()),
            "no_crossing": bool(shape.is_valid),
            "iterations": k,
        }


def analyze(o):
    s = replace(SPIRAL, turns=o.turns, radial=o.width, depth=o.depth)
    start = monotonic()
    a = Plate(s, o.area, o.radius)
    print(len(a.X), len(a.tri), round(a.shape.area, 2), flush=True)
    rows = []
    o.out.parent.mkdir(parents=True, exist_ok=True)
    for sign in (1, -1):
        a.start = a.X.copy()
        for deg in o.angles:
            angle = np.deg2rad(sign * deg)
            result = a.solve(angle)
            rod = s.solve(angle)
            rows.append(
                dict(
                    result,
                    beam_torque=float(rod["torque"]),
                    beam_MPa=float(rod["stress"]),
                )
            )
            print(
                round(monotonic() - start, 1),
                sign * deg,
                result["iterations"],
                np.round(
                    [
                        result["torque"] * 1.0e3,
                        result["peak_MPa"],
                        result["p99_MPa"],
                        *result["peak_xy_mm"],
                    ],
                    2,
                ),
                result["no_crossing"],
                flush=True,
            )
            if deg == o.angles[-1] or abs(deg - 20.0) < 0.0001:
                np.savez_compressed(
                    o.out.with_name(o.out.stem + f"_{sign * deg:+g}.npz"),
                    X=a.X,
                    x=a.start,
                    cells=a.tri,
                    stress=a.vm,
                )
    rec = {
        "rows": rows,
        "area": o.area,
        "radius": o.radius,
        "turns": o.turns,
        "width": o.width,
        "depth": o.depth,
        "nodes": len(a.X),
        "cells": len(a.tri),
    }
    o.out.write_text(json.dumps(rec, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--area", type=float, default=0.04)
    p.add_argument("--radius", type=float, default=0.23)
    p.add_argument("--width", type=float, default=SPIRAL.radial)
    p.add_argument("--depth", type=float, default=SPIRAL.depth)
    p.add_argument("--turns", type=float, default=SPIRAL.turns)
    p.add_argument(
        "--angles", type=float, nargs="+", default=[2.0, 5.0, 10.0, 15.0, 20.0, 22.0]
    )
    p.add_argument("--out", type=Path, default=OUT / "fea/rotor.json")
    analyze(p.parse_args())
