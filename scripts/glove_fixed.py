"""Two-end fixed dorsal arch glove. All frames tied to the Wave kinematics.

Oriented sliding sleeves of the older design are not part of this assembly.
Each slot ends in a potted tab. A carrier follows the appropriate *upstream*
link, so the next side-swing DOF never has to twist the arch.
"""

from functools import lru_cache

import numpy as np
import shapely as sh
from shapely.geometry import LineString, Polygon, box
import trimesh as tm

from glove_bow import ROOT, MIDDLE, THUMB, TIP, BASAL, bank, interpolate
from glove_elastic import FE, PP_LENGTH, DEPTH
from glove_parts import (
    Datum,
    Piece,
    compact_head,
    smaller,
    spiral_plate,
    rounded,
    transform,
    fixed,
    PIVOT_H,
    IP_ROOF,
    LID_H,
)

SYSTEMS = ("three", "thumb", "base", "thumb_base")
LEVELS = {"mc": 27.83, "ip": 13.22, "tm": 23.82, "ti": 13.2, "tc": 28.55}
THUMB_PP = 39.0


@lru_cache(maxsize=32)
def clamp(pack, side, holder, shift=0.0):
    p = pack.first
    b = pack.layer(pack.count - 1)
    half = p.width * 0.5 + 0.44
    zero = LEVELS[pack.key]
    f = np.array([side * np.cos(p.beta), -np.sin(p.beta)])
    bottom = np.array([side * np.sin(p.beta), np.cos(p.beta)])
    x = np.array([p.a * side + shift, p.h])
    y = np.array([b.a * side + shift, b.h])
    margin = 0.49
    pitch = (y - x) / np.dot(bottom, y - x)
    first = x - margin * pitch
    last = y + margin * pitch
    reach = (pack.grip + 0.64) * f
    # One comb, closed backs. All steps come from the same layer program.
    shape = Polygon([first, last, last + reach, first + reach])
    base = sh.MultiPoint(
        [*shape.exterior.coords, (first[0], zero), ((last + reach)[0], zero)]
    ).convex_hull
    if pack.key == "tc":
        # At the thumb base the two exits point away from the joint.
        base = sh.MultiPoint(
            [*shape.exterior.coords, (first[0], zero), (last[0], zero)]
        ).convex_hull
    for j in range(pack.count):
        k = pack.layer(j)
        e = np.array([k.a * side + shift, k.h])
        notch = LineString([e - 1.6 * f, e + (pack.grip + 0.04) * f]).buffer(
            0.5 * k.gauge + 0.013, cap_style="flat"
        )
        base = base.difference(notch)
    if base.geom_type != "Polygon":
        items = sorted(base.geoms, key=lambda x: -x.area)
        if sum(x.area for x in items[1:]) > 0.045:
            raise ValueError((pack.key, [(u.area, u.bounds) for u in items]))
        base = items[0]
    assert base.is_valid
    return Piece(
        pack.key + ("_prox" if side < 0 else "_dist"),
        holder,
        "carrier",
        base,
        -half,
        half,
        "y",
    )


def leaves(pack, angle, holder, shift):
    paths = interpolate(bank(pack), angle, "positions")
    for j, line in enumerate(paths):
        arc = pack.layer(j)
        pts = pack.tabs(line, angle, j)
        pts[:, 0] += shift
        shape = LineString(pts).buffer(
            arc.gauge * 0.5, cap_style="flat", join_style="mitre"
        )
        yield Piece(
            f"{pack.key}_strip_{j + 1:02d}",
            holder,
            "middle" if pack in (MIDDLE, TIP) else "root",
            shape,
            -0.5 * arc.width,
            0.5 * arc.width,
            "y",
        )


def block(tag, holder, a, b, h1, h2, width, kind="arm", r=0.18):
    rect = rounded(a, h1, b, h2, min(r, (b - a) * 0.4, (h2 - h1) * 0.4))
    return Piece(tag, holder, kind, rect, -width * 0.5, width * 0.5, "y")


@lru_cache(maxsize=4)
def support(has_arch):
    kit = []
    for p in compact_head(has_arch):
        if p.name in ("datum_mast", "datum_lug"):
            continue
        kit.append(p)
    if has_arch:
        # Integral metal cover, low bridge above the rotating output lever.
        plate = next(v for v in kit if v.name == "shield")
        kit[kit.index(plate)] = Piece(
            "bridge_cap", "fe", "arm", plate.poly, plate.lo, plate.hi
        )
        kit.extend(
            [
                block(
                    "bridge", "fe", 2.46, 23.20, LID_H + 0.49, LEVELS["mc"], 6.8, "axle"
                ),
                block("rib", "fe", 6.26, 23.2, 24.15, LID_H + 0.49, 5.6, "arm", 0.32),
                block("upper", "pp", 12.8, 21.0, 12.15, IP_ROOF, 7.6, "carrier"),
                block("lower", "pp", 21.0, 33.05, 12.15, LEVELS["ip"], 7.6, "carrier"),
            ]
        )
    return tuple(kit)


def pairs(i, system, index):
    if i < 4 and (i > 0 or index == "full"):
        yield ROOT, "base", "fe", FE[i], 0.0
        yield MIDDLE, "pp", "mp", FE[i] + 2, PP_LENGTH
    if i == 4:
        if system in ("thumb", "thumb_base"):
            yield THUMB, "tm", "tv", 2, 0.0
            yield TIP, "tp", "td", 4, THUMB_PP
        if system in ("base", "thumb_base"):
            yield BASAL, "ta", "tc", 1, 0.0


class Frame(Datum):
    def __init__(self, left=False, *, index="free", system="thumb_base", vis=True):
        super().__init__(left, vis=vis, index=index)
        if system not in SYSTEMS:
            raise ValueError(system)
        self.system = system
        self.digits = range(4 if system == "three" else 5)
        m, d = self.m, self.d
        b = m.jnt_bodyid
        self.parents[4] = {
            "ta": b[0],
            "tr": b[0],
            "tc": b[1],
            "tm": b[1],
            "tv": b[2],
            "tp": b[3],
            "td": b[4],
        }

        def foundation(j, v, offset=0.0):
            y = d.xaxis[j] * self.sign
            s = v - np.dot(v, y) * y
            s /= np.linalg.norm(s)
            h = np.cross(s, y) * self.sign
            return fixed(
                1000.0 * d.xanchor[j] + offset * y, np.stack([s, y, h], axis=1)
            )

        A = foundation(1, d.xanchor[2] - d.xanchor[1], 10.7)
        M = foundation(2, d.xanchor[4] - d.xanchor[2])
        self.thumb = {
            "ta": A,
            "tr": A @ fixed([0.0, -10.52, 0.0]),
            "tc": A,
            "tm": M,
            "tv": M,
            "tp": M,
            "td": M @ fixed([THUMB_PP, 0.0, 0.0]),
        }

    def frames(self, i):
        if i != 4:
            return super().frames(i)
        return {
            name: self.move[b] @ self.thumb[name] for name, b in self.parents[4].items()
        }

    @lru_cache(maxsize=64)
    def contour(self, i, holder):
        if i != 4:
            return super().local_mesh(i, holder)
        meshes = [a for b, a in self.meshes.values() if b == self.parents[4][holder]]
        return tm.util.concatenate(meshes).apply_transform(
            np.linalg.inv(self.thumb[holder])
        )

    def seat(self, i, name, holder, a, b, height, width):
        # Deliberate allowance for an in-place bedding layer on each shell.
        m = self.contour(i, holder)
        s = np.linspace(a, b, 23)
        y = np.linspace(-width / 2, width / 2, 15)
        v = np.stack(np.broadcast_arrays(s[:, None], y[None, :], 110.0), -1).reshape(
            -1, 3
        )
        hit, idx, _ = m.ray.intersects_location(
            v, np.broadcast_to([0.0, 0.0, -1.0], v.shape), multiple_hits=False
        )
        val = np.full(len(v), -np.inf)
        val[idx] = hit[:, 2]
        trim = val.reshape(len(s), -1).max(1) + 0.045
        if not np.isfinite(trim).all() or trim.max() > height - 0.04:
            raise ValueError((i, name, holder, trim.min(), trim.max(), height))
        poly = Polygon([*zip(s, trim), (b, height), (a, height)]).simplify(0.01)
        return Piece(name, holder, "pad", poly, -width / 2, width / 2, "y")

    @lru_cache(maxsize=16)
    def bedding(self, i):
        if i < 4:
            if i == 0 and self.index == "free":
                return ()
            k = [self.seat(i, "knuckle", "fe", 3.2, 5.3, 10.84, 8.95)]
            active = i > 0 or self.index == "full"
            k.append(
                self.seat(i, "saddle", "pp", 13.4, 20.6, 12.15 if active else 13.2, 7.1)
            )
            if active:
                k.extend(
                    [
                        self.seat(
                            i, "back", "base", -23.32, -19.53, LEVELS["mc"], 7.54
                        ),
                        self.seat(i, "proximal", "pp", 24.3, 32.6, 12.15, 7.12),
                        self.seat(i, "middle", "mp", 13.8, 17.58, LEVELS["ip"], 7.32),
                    ]
                )
            return tuple(k)
        k = []
        if self.system in ("thumb", "thumb_base"):
            k.extend(
                [
                    self.seat(i, "thumb_back", "tm", -22.30, -19.0, LEVELS["tm"], 8.0),
                    self.seat(i, "first", "tv", 3.7, 8.04, 10.54, 5.8),
                    self.seat(i, "second", "tp", 23.42, 26.96, LEVELS["ti"], 6.96),
                    self.seat(i, "end", "td", 11.83, 15.25, LEVELS["ti"], 6.98),
                ]
            )
        if self.system in ("base", "thumb_base"):
            k.extend(
                [
                    self.seat(i, "basal", "tr", -2.24, 2.25, 12.18, 4.50),
                    self.seat(i, "root", "tc", 15.45, 19.65, LEVELS["tc"], 7.0),
                ]
            )
        return tuple(k)

    def halves(self, i, part):
        for pack, first, last, j, offset in pairs(i, self.system, self.index):
            if part.name.startswith(pack.key + "_strip"):
                from dataclasses import replace

                for holder, x1, x2 in ((first, -210.0, offset), (last, offset, 210.0)):
                    yield (
                        holder,
                        replace(
                            part,
                            poly=part.poly.intersection(box(x1, -180.0, x2, 180.0)),
                        ),
                    )
                return
        raise ValueError(part.name)

    def module(self, i, *, flex=True, soft=True, rotor=True):
        if i < 4:
            if not i and self.index == "free":
                return
            yield from support(i > 0 or self.index == "full")
            if flex and rotor:
                yield Piece(
                    "spiral",
                    "fe",
                    "rotor",
                    smaller(spiral_plate(self.d.qpos[FE[i] + 1])),
                    PIVOT_H,
                    PIVOT_H + DEPTH,
                )
        else:
            if self.system in ("thumb", "thumb_base"):
                # Pass through the narrow window between the metacarpal
                # (extension) and the phalanx (abduction). Maximise the
                # footprint below this window. Use a metal neck here.
                neck=Polygon([(7.52,10.54),(8.35,10.54),(8.35,12.80),(9.9,15.15),
                              (9.9,20.82),(6.85,20.82),(7.52,16.8)])
                yield Piece("thumb_web","tv","axle",neck.buffer(-.14).buffer(.14,quad_segs=4),-2.025,2.025,"y")
                yield block("thumb_beam", "tv", 6.68, 22.43, 20.82, LEVELS["tm"], 7.55)
            if self.system in ("base", "thumb_base"):
                flange=Polygon([(-2.24,12.18),(2.25,12.18),(2.25,13.03),(.53,14.38),(.53,22.85),(-1.33,22.85),(-1.33,15.75),(-2.24,12.94)])
                yield Piece("basal_web","tr","axle",flange.buffer(-.18).buffer(.18,quad_segs=3),-1.75,1.75,"y")
                yield block("basal_beam", "tr", -12.6, .53, 22.85, 25.55, 3.50, "axle")
                yield Piece(
                    "basal_arm",
                    "ta",
                    "arm",
                    rounded(-19.73, -11.88, -10.95, 3.55, 0.53),
                    25.55,
                    LEVELS["tc"],
                )
        if soft:
            yield from self.bedding(i)
        for pack, first, last, j, origin in pairs(i, self.system, self.index):
            yield clamp(pack, -1, first, origin)
            yield clamp(pack, 1, last)
            if flex:
                yield from leaves(pack, self.d.qpos[j], first, origin)
