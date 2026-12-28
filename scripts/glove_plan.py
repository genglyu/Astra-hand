"""Short-horizon geometry on an independent hand, with no plant access.

Use collision normals to control 22 local clocks. Small smooth corrections
to the nominal path move the nearest pair apart in joint coordinates.
"""

import mujoco as mj
import numpy as np
from glove_rig import Trial, scene
from spin import HIGH, LOW


class Clearance:
    def __init__(self, model=None, *, shell=0):
        self.m = (
            scene(
                Trial(shape="cylinder", design="free", system="thumb_base"),
                empty=True,
                shell=shell,
            )
            if model is None
            else model
        )
        m = self.m
        assert m.nq == m.nv == 22
        self.d = mj.MjData(m)
        self.A, self.B = np.zeros((2, 3, 22))
        # Only a replica is expanded. Actual physical margins are unchanged.
        m.geom_margin[:] = 0.0013
        self.axis = m.geom_bodyid.copy()
        self.names = tuple(m.body(i).name for i in range(m.nbody))
        self.palm = np.array(
            [n in ("right_hand_C_MC", "right_pinky_MC") for n in self.names]
        )
        self.thumb = np.array(["thumb" in n for n in self.names])

    def rows(self, q, threshold=1.0):
        """Closest point per pair, signed mm and d(clearance)/dq in mm/rad."""
        m, d = self.m, self.d
        d.qpos[:] = q
        mj.mj_fwdPosition(m, d)
        pairs = {}
        for contact in d.contact:
            dist = 1000.0 * contact.dist
            if dist >= threshold:
                continue
            a, b = self.axis[contact.geom]
            key = (a, b)
            if key in pairs and pairs[key][0] <= dist:
                continue
            mj.mj_jac(m, d, self.A, None, contact.pos, a)
            mj.mj_jac(m, d, self.B, None, contact.pos, b)
            g = 1000.0 * (contact.frame[:3] @ (self.B - self.A))
            pairs[key] = (dist, g)
        return pairs

    def unload(self, measured, *, buffer=1.4, cap_deg=12.0):
        """Find a reachable first command on the measured side of contact.

        The unpowered hand can leave the command range. Clipping first can
        place a fingertip *through* the opposing pad in the planning model
        and flip its normal. Form the half-spaces before applying limits.
        """
        rows = self.rows(measured, 2.0)
        clipped = measured.clip(LOW, HIGH)
        cap = np.deg2rad(cap_deg)
        lo, hi = np.maximum(LOW, clipped - cap), np.minimum(HIGH, clipped + cap)
        goal = clipped.copy()
        for _ in range(6):
            changed = False
            for (a, b), (dist, normal) in rows.items():
                if self.palm[a] or self.palm[b]:
                    continue
                thumb = self.thumb[a] != self.thumb[b]
                margin = buffer if thumb else 0.35
                gap = dist + normal @ (goal - measured)
                if gap >= margin - 1e-5:
                    continue
                # Move the opposing thumb before disturbing support fingers.
                direction = normal.copy()
                if thumb:
                    direction[5:] *= 0.08
                direction[
                    ((direction > 0) & (goal >= hi)) | ((direction < 0) & (goal <= lo))
                ] = 0.0
                scale = normal @ direction
                if scale > 1.0:
                    goal = (goal + direction * ((margin - gap) / scale)).clip(lo, hi)
                    changed = True
            if not changed:
                break
        return goal

    def clocks(self, begin, end):
        # Positive contributions are useful *now*. A negative contribution
        # consumes clearance, even if a neighbouring joint opens safely.
        nearby = self.rows(begin, 2.0)
        thumb = [
            (d, g)
            for (a, b), (d, g) in nearby.items()
            if self.thumb[a] != self.thumb[b] and not (self.palm[a] or self.palm[b])
        ]
        wait = np.zeros(22)
        if thumb:
            effect = np.array(
                [
                    g * (end - begin) * np.clip((2.0 - d) / 2.0, 0.0, 1.0)
                    for d, g in thumb
                ]
            )
            positive = np.max(effect, 0).clip(min=0.0)
            negative = -np.min(effect, 0).clip(max=0.0)
            # Keep the long fingers back when the thumb can withdraw.
            # Let useful proximal joints and sides advance independently.
            out = max(np.sum(e[:5]) for e in effect)
            lead = np.clip(out / 30.0, 0.0, 1.0)
            wait[5:] = 225.0 * lead
            wait[:5] = 80.0 * (1.0 - lead)
            wait -= np.minimum(positive * 5.5, 150.0)
            wait += np.minimum(negative * 5.0, 155.0)
            wait[:5] = np.minimum(wait[:5], 175.0)
            wait[5:] = np.minimum(wait[5:], 325.0)
            # Releasing a tip usually requires abduction before extension.
            # Only advance a side joint if its contribution is helpful.
        return wait.clip(0.0, 325.0)

    def project(self, base, times, *, buffer=0.65, max_passes=7, cap_deg=10.0):
        """Project the smooth path onto local half spaces with a time kernel.

        Adjacent samples share corrections. Recompute normals after each pass.
        An unresolved gap is retained in the diagnostics. This is a heuristic,
        not a certificate of clearance between frames.
        """
        times = np.asarray(times, float)
        kernel = np.exp(-0.5 * ((times[:, None] - times[None, :]) / 158.0) ** 2)
        cap = np.deg2rad(cap_deg)
        lower = np.maximum(LOW, base - cap)
        upper = np.minimum(HIGH, base + cap)
        x = base.copy()
        worst = []
        for _ in range(max_passes):
            gmin = buffer
            changes = 0
            for i, z in enumerate(x):
                for (a, b), (dist, g) in self.rows(z, buffer).items():
                    margin = buffer if self.thumb[a] != self.thumb[b] else 0.55 * buffer
                    if self.palm[a] or self.palm[b]:
                        margin = 0.15
                    if dist >= margin:
                        continue
                    gmin = min(gmin, dist)
                    # Do not allocate displacement to saturated joints.
                    free = ((g > 0.0) & (z < upper[i] - 1e-6)) | (
                        (g < 0.0) & (z > lower[i] + 1e-6)
                    )
                    g[~free] = 0.0
                    length = g @ g
                    if length < 1.0:
                        continue
                    dq = g * ((margin - dist) / length)
                    # A kernel-limited local correction, not a discontinuous
                    # change to one reference sample.
                    x += kernel[:, i, None] * dq
                    np.clip(x, lower, upper, out=x)
                    changes += 1
            worst.append(float(gmin))
            if not changes or gmin >= 0.2:
                break
        return x, worst


def spline(control, spacing, t):
    """Uniform cubic B-spline. Convex combinations respect joint limits."""
    pos = t / spacing - 1.0
    i = np.floor(pos).astype(int)
    s = (pos - i)[:, None]
    a, b, c, d = [control[(i + j).clip(0, len(control) - 1)] for j in range(-1, 3)]
    x0 = (a + 4.0 * b + c) / 6.0
    x1 = (c - a) * 0.5
    x2 = (a - 2.0 * b + c) * 0.5
    x3 = (-a + 3.0 * b - 3.0 * c + d) / 6.0
    scale = 1000.0 / spacing
    return (
        x0 + s * (x1 + s * (x2 + s * x3)),
        (x1 + s * (2.0 * x2 + 3.0 * s * x3)) * scale,
        (2.0 * x2 + 6.0 * s * x3) * scale**2,
    )
