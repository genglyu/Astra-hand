"""Non-linear independent joint elasticity with pre-sliding hysteresis.

A synthetic robustness family, not a fit to any hardware. All torques are
work-conjugate joint torques, positive in increasing encoder coordinates.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from glove_control import Glove
from glove_torsion import ANGLE, ASSISTED, REST, TAU, D, K, profile


@dataclass(frozen=True)
class Spiral:
    model: str = "memory"
    shape: float = 1.0
    hysteresis: float = 1.0
    initial: float = 0.0
    scatter: bool = True
    ratios: tuple[float, ...] | None = None


WIDTH = np.deg2rad([0.8, 5.0])
SHARE = np.array([0.4, 0.6])
# Width of the half-loop in N m. Each joint has its own two slip states.
BAND = np.array([0.019, 0.025, 0.018, 0.006, *([0.019, 0.007, 0.013, 0.005] * 3)])
END = np.deg2rad(ANGLE)
FLEX = ANGLE > 0.0
SPAN = np.where(FLEX, END, np.deg2rad(20.0))


def table(alpha=1.0, slip=1.0, width=1.0, scale=1.0, damper=0.0, initial=0.0):
    # Bend a monotone characteristic without changing its end torque.
    # Effective stiffness is lowest in the middle and higher near either end.
    q = np.deg2rad(np.arange(-320.0, 1131.0) * 0.1)
    y0 = np.where(FLEX, END, REST)
    x = (y0[:, None] - q) / SPAN[:, None]
    scale = np.broadcast_to(scale, K.shape)
    a = np.broadcast_to(alpha, K.shape)[:, None]
    if not np.all((a >= 0.0) & (a < 2.0)):
        raise ValueError("Nonmonotone parameter")
    curve = np.where(
        FLEX[:, None],
        x + a * x * (1.0 - x) * (1.0 - 2.0 * x),
        x * (1.0 - 0.25 * a + 0.25 * a * x * x),
    )
    torque = scale[:, None] * (
        K[:, None] * SPAN[:, None] * curve + TAU[:, None] * FLEX[:, None]
    )
    dq = q[1] - q[0]
    energy = np.c_[
        np.zeros(len(K)),
        -np.cumsum(0.5 * (torque[:, :-1] + torque[:, 1:]) * dq, axis=1),
    ]
    energy -= energy.min(1, keepdims=True)
    result = {
        "joints": ASSISTED.copy(),
        "q0": q[0],
        "dq": dq,
        "Nm": torque,
        "J": energy,
        "Ns": D * damper,
        "drag": np.zeros_like(torque),
    }
    if np.any(np.asarray(slip) > 0.0):
        result.update(
            width=WIDTH[:, None] * np.broadcast_to(width, K.shape)[None, :],
            plateau=SHARE[:, None] * (np.asarray(slip) * BAND * scale)[None, :],
            initial=np.broadcast_to(initial, K.shape).copy(),
        )
    return result


@lru_cache(maxsize=8)
def nominal(model, damper=0.0):
    if model == "linear":
        return profile(damper)
    if model not in ("elastic", "memory"):
        raise ValueError(model)
    return table(slip=float(model == "memory"), damper=damper)


def thumb_variant(law, fraction):
    """Change spring and slider strengths of the four thumb axes only.

    The velocity damper is a separate element. Keep its coefficients and
    each slider's angular width even in the zero-preload control.
    """
    if not np.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
        raise ValueError("The thumb fraction must be between zero and one")
    if fraction == 1.0:
        return law
    thumb = law["joints"] < 5
    scale = np.where(thumb, fraction, 1.0)
    result = {**law, "Nm": law["Nm"] * scale[:, None], "J": law["J"] * scale[:, None]}
    if "plateau" in law:
        result["plateau"] = law["plateau"] * scale[None, :]
    return result


def size_elements(law, ratios):
    """Scale spring and slider effort on each local axis, preserving damping."""
    if ratios is None:
        return law
    scale = np.asarray(ratios, dtype=float)
    if scale.shape != law["joints"].shape or not np.all((scale >= 0) & (scale <= 1)):
        raise ValueError("Expected one finite 0..1 coefficient for each assisted joint")
    result = {**law, "Nm": law["Nm"] * scale[:, None], "J": law["J"] * scale[:, None]}
    if "plateau" in law:
        result["plateau"] = law["plateau"] * scale[None, :]
    return result


def reference(config, damper=0.0):
    return size_elements(nominal(config.model, damper), config.ratios)


def damping_only(law):
    """Remove stored spring and slider torque but preserve viscous effort."""
    zeros = {k: np.zeros_like(law[k]) for k in ("Nm", "J", "plateau") if k in law}
    return {**law, **zeros}


def plant(c, config, damper=0.0, *, thumb=1.0, springs=True, ratios=None):
    if config.ratios is not None:
        if ratios is not None or thumb != 1.0:
            raise ValueError("Apply element ratios once only")
        ratios = config.ratios
    # Parameters are randomized once per physical unit. None are passed
    # to the nominal controller, including the initial static friction state.
    rng = np.random.default_rng(c.seed + 8473)
    n = len(K)
    scale = c.scale * rng.uniform(1.0 - c.scatter, 1.0 + c.scatter, n)
    if config.scatter:
        alpha = rng.uniform(0.55, 1.4, n)
        slip = rng.uniform(0.55, 1.45, n)
        width = rng.uniform(0.65, 1.4, n)
        init = rng.uniform(-1.0, 1.0, n)
    else:
        alpha = slip = width = 1.0
        init = config.initial
    spec = table(
        alpha * config.shape,
        slip * config.hysteresis,
        width,
        scale,
        damper * (1.0 + c.damping),
        init,
    )
    law = thumb_variant(spec, thumb) if springs else damping_only(spec)
    return Glove(size_elements(law, ratios), viscous=1.0)


class StopBuffer:
    """Optional compressive element at the lower pinky metacarpal stop.

    The material response uses just this joint angle. No virtual spring
    connects two fingers. Neither command nor simulation limits are changed.
    """

    axis = 17
    travel = np.deg2rad(1.0)
    moment = 0.05285

    def __init__(self, glove):
        if self.axis in glove.indices:
            raise ValueError("Stop buffer expects an unassisted metacarpal")
        self.base = glove
        self.last = np.zeros(22)

    @classmethod
    def torque(cls, angle):
        z = max(0.0, min(1.0, 1.0 - angle / cls.travel))
        return cls.moment * z * z * (3.0 - 2.0 * z)

    @classmethod
    def energy(cls, angle):
        z = 1.0 - angle / cls.travel
        u = max(0.0, min(1.0, z))
        return cls.moment * cls.travel * (u**3 - 0.5 * u**4 + max(0.0, z - 1.0))

    @classmethod
    def augment(cls, law):
        """Append one conservative row to an independently calibrated reference table."""
        if cls.axis in law["joints"]:
            raise ValueError("Buffer coordinate already occupied")
        # A 1-degree legacy grid would replace the entire curved stop by a
        # straight chord. Keep all existing knots and refine each interval.
        steps = int(np.ceil(law["dq"] / cls.travel * 10 - 1e-10))
        if steps > 1:
            old = np.arange(law["Nm"].shape[1])
            nodes = np.arange(old[-1] * steps + 1) / steps
            law = {**law, "dq": law["dq"] / steps}
            for key in ("Nm", "J", "drag"):
                law[key] = np.stack([np.interp(nodes, old, row) for row in law[key]])
        q = law["q0"] + law["dq"] * np.arange(law["Nm"].shape[1])
        row = np.asarray([cls.torque(u) for u in q])
        well = np.asarray([cls.energy(u) for u in q])
        result = {
            **law,
            "joints": np.r_[law["joints"], cls.axis],
            "Nm": np.vstack((law["Nm"], row)),
            "J": np.vstack((law["J"], well)),
            "Ns": np.r_[law["Ns"], 0.0],
            "drag": np.vstack((law["drag"], np.zeros_like(row))),
        }
        if "width" in law:
            # Nonzero denominator and no slider force at the local stop.
            result.update(
                width=np.column_stack((law["width"], np.ones(law["width"].shape[0]))),
                plateau=np.column_stack(
                    (law["plateau"], np.zeros(law["plateau"].shape[0]))
                ),
                initial=np.r_[law["initial"], 0.0],
            )
        return result

    def passive(self, m, d):
        self.base.passive(m, d)
        j = self.axis
        self.last[:] = self.base.last
        self.last[j] = self.torque(d.qpos[j] - m.jnt_range[j, 0])
        d.qfrc_passive[j] += self.last[j]


class EndStops:
    """Separable compressive reaction near each end of an assisted axis.

    Independent of the simulator's own joint limits. Equal and opposite
    signs at the two ends. No friction term and no coupling across axes.
    """

    def __init__(self, glove, m, scale=1.0):
        if not 0.8 <= scale <= 1.2:
            raise ValueError("Invalid end stop tolerance")
        self.base = glove
        self.axes = np.sort(np.r_[glove.indices, StopBuffer.axis])
        if len(np.unique(self.axes)) != len(self.axes):
            raise ValueError("Duplicate travel stop")
        self.low, self.high = m.jnt_range[self.axes].T.copy()
        self.cap = np.minimum(0.13, 0.5 * m.actuator_forcerange[self.axes, 1]) * scale
        self.width = StopBuffer.travel * scale
        if np.any(self.high - self.low <= 2 * self.width) or np.any(self.cap <= 0):
            raise ValueError("Invalid travel or stop effort")
        self.last = np.zeros(22)

    def normalized(self, q):
        # Positive near the lower limit, negative near the upper limit.
        return (
            np.maximum(self.low + self.width - q, 0)
            - np.maximum(q - self.high + self.width, 0)
        ) / self.width

    def compensate(self, q, lead, kp, ticks):
        """Subtract the nominal stop reaction at planned opening setpoints only.

        The lookup covers both ends in 0.1-degree increments. No measured
        joint state, contact signal, or sample-specific stop parameters.
        """
        grid = np.linspace(-1, 1, 21)
        values = grid * abs(grid) * (3 - 2 * abs(grid))
        selection = np.ix_(ticks, self.axes)
        fraction = np.interp(self.normalized(q[selection]), grid, values)
        lead[selection] -= fraction * self.cap / kp[self.axes]

    def torque(self, q):
        x = np.clip(self.normalized(q), -1, 1)
        return self.cap * x * abs(x) * (3 - 2 * abs(x))

    def energy(self, q):
        raw = abs(self.normalized(q))
        z = np.minimum(raw, 1)
        return self.cap * self.width * (z**3 - 0.5 * z**4 + np.maximum(0, raw - 1))

    def passive(self, m, d):
        self.base.passive(m, d)
        u = self.torque(d.qpos[self.axes])
        self.last[:] = self.base.last
        self.last[self.axes] += u
        d.qfrc_passive[self.axes] += u
