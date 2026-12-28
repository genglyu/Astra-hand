"""A thin playing card as an inextensible strip across the full card width.

One free central panel, with a passive chain extending to each end. Identical
cuboids carry the mass and contacts. Their neutral surfaces meet exactly at
the hinge axes. Adjacent panels belong to one sheet. No props are attached
to a finger, and there are no drives or external forces on these hinges.
"""

from dataclasses import dataclass
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from t800_model import text

WIDTH = 0.0635
LENGTH = 0.0889
COUNT = 56
# Preserve the apparent density of the project's earlier 1.83 g, 0.32 mm card.
DENSITY = 0.00183 / (WIDTH * LENGTH * 0.00032)


@dataclass(frozen=True)
class Stock:
    thickness_mm: float = 0.20
    modulus_gpa: float = 3.0
    panels: int = 9
    loss_s: float = 0.00082

    def __post_init__(self):
        if not (
            self.panels > 0
            and self.panels % 2 == 1
            and self.modulus_gpa > 0
            and self.thickness_mm > 0
            and self.loss_s >= 0
        ):
            raise ValueError(
                "An odd positive panel count and physical material parameters are required"
            )

    @property
    def thickness(self):
        return self.thickness_mm * 0.001

    @property
    def mass(self):
        return WIDTH * LENGTH * self.thickness * DENSITY

    @property
    def EI(self):
        return self.modulus_gpa * 1e9 * WIDTH * self.thickness**3 / 12.0

    @property
    def pitch(self):
        return LENGTH / self.panels

    @property
    def stiffness(self):
        # Sum of 0.5*k*(delta angle)^2 approximates integral(EI*curvature^2/2).
        return self.EI / self.pitch

    @property
    def deck_mm(self):
        return self.thickness_mm * COUNT

    def specs(self):
        return {
            "count": COUNT,
            "deck_mm": self.deck_mm,
            "card_mm": [WIDTH * 1000, LENGTH * 1000, self.thickness_mm],
            "mass_g": self.mass * 1000.0,
            "density_kg_m3": DENSITY,
            "panels": self.panels,
            "modulus_gpa": self.modulus_gpa,
            "bending_rigidity_nm2": self.EI,
            "loss_s": self.loss_s,
            "spring_nm_rad": self.stiffness if self.panels > 1 else None,
        }

    def add(self, parent, name="ace", *, free=True, clamp=False):
        """Free card or a cantilever anchored at the edge for a material test."""
        panel_names = []

        def piece(node, i, side=0):
            label = name if not i else f"{name}_{'top' if side > 0 else 'bottom'}_{i}"
            vec = np.r_[0.0, side * self.pitch, 0.0]
            if not i:
                vec *= 0.0
            if clamp and i == 1:
                vec[1] *= 0.5
            bit = ET.SubElement(node, "body", name=label, pos=text(vec))
            if i:
                # The clamp is only half a panel away from the first midpoint.
                k = self.stiffness * (2.0 if clamp and i == 1 else 1.0)
                ET.SubElement(
                    bit,
                    "joint",
                    name=label + "_bend",
                    type="hinge",
                    axis="1 0 0",
                    pos=text([0.0, -side * self.pitch * 0.5, 0.0]),
                    stiffness=str(k),
                    damping=str(k * self.loss_s),
                    armature="0",
                    frictionloss="0",
                    limited="false",
                )
            elif free:
                ET.SubElement(bit, "freejoint", name=name + "_free")
            geom = label + "_paper"
            ET.SubElement(
                bit,
                "geom",
                name=geom,
                type="box",
                size=text([WIDTH * 0.5, self.pitch * 0.5, self.thickness * 0.5]),
                mass=str(self.mass / self.panels),
                condim="4",
                priority="2",
                rgba=".962 .853 .596 1",
                friction=".91 .0014 .0001",
                solref=".00055 1",
                solimp=".985 .999 .00012",
            )
            panel_names.append(geom)
            return bit

        if clamp:
            node = parent
            for i in range(1, self.panels + 1):
                node = piece(node, i, 1)
        else:
            center = piece(parent, 0)
            for side in (-1, 1):
                node = center
                for i in range(1, 1 + self.panels // 2):
                    node = piece(node, i, side)
        return panel_names

    def body_names(self, name="ace"):
        n = self.panels // 2
        return (
            [f"{name}_bottom_{j}" for j in range(n, 0, -1)]
            + [name]
            + [f"{name}_top_{j}" for j in range(1, n + 1)]
        )

    def midline(self, m, d, name="ace"):
        ids = [m.body(key).id for key in self.body_names(name)]
        ends = d.xmat[ids].reshape(-1, 3, 3)[:, :, 1] * self.pitch * 0.5
        centers = d.xpos[ids]
        return np.vstack([centers - ends, centers[-1] + ends[-1]])


def sag_test(stock, dt=0.000125, duration=1.55):
    """Gravity step and rebound of a card clamped across its entire short edge."""
    root = ET.Element("mujoco")
    ET.SubElement(
        root, "option", timestep=str(dt), gravity="0 0 -9.81", integrator="implicitfast"
    )
    stock.add(ET.SubElement(root, "worldbody"), clamp=True)
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    d = mj.MjData(m)
    assert m.nv == stock.panels and m.nu == m.neq == 0
    i = m.body("ace_top_" + str(stock.panels)).id
    y = []
    for j in range(round(duration / dt)):
        mj.mj_step(m, d)
        y.append(-1000.0 * (d.xpos[i, 2] + d.xmat[i, 7] * stock.pitch * 0.5))
    g = 9.81
    # Linear small-deflection limit, used only as an independent diagnostic.
    ideal = stock.mass * g * LENGTH**3 / (8.0 * stock.EI) * 1000.0
    freq = (
        (1.875104068711961**2)
        / (2.0 * np.pi)
        * np.sqrt(stock.EI / (stock.mass * LENGTH**3))
    )
    y = np.array(y)
    maxima = np.flatnonzero((y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:])) + 1
    if len(maxima) < 3 or not np.isfinite(y).all():
        raise RuntimeError("No valid free response")
    actual = 1.0 / (np.median(np.diff(maxima[:6])) * dt)
    from scipy.optimize import root as solve

    def balance(x):
        d.qpos[:] = x
        d.qvel[:] = 0.0
        mj.mj_forward(m, d)
        return d.qfrc_passive - d.qfrc_bias

    static = solve(balance, np.zeros(m.nq))
    if np.linalg.norm(balance(static.x)) > 1.0e-11:
        raise ValueError("Static bending residual too large")
    equilibrium = -1000.0 * float(d.xpos[i, 2] + d.xmat[i, 7] * stock.pitch * 0.5)
    return dict(
        **stock.specs(),
        dt_s=dt,
        linear_sag_mm=ideal,
        measured_sag_mm=equilibrium,
        first_peak_mm=float(y[maxima[0]]),
        second_peak_mm=float(y[maxima[1]]),
        linear_frequency_hz=float(freq),
        measured_frequency_hz=float(actual),
        peak1_time_ms=float(maxima[0] * dt * 1000.0),
    ), y


if __name__ == "__main__":
    for n in (5, 7, 9, 13, 17):
        info, _ = sag_test(Stock(panels=n))
        print(
            n,
            *(
                round(info[k], 4)
                for k in (
                    "linear_sag_mm",
                    "measured_sag_mm",
                    "first_peak_mm",
                    "linear_frequency_hz",
                    "measured_frequency_hz",
                )
            ),
            flush=True,
        )
