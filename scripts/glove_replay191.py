"""Rebuild free-body holds from motor signals. Attribute external load by surface."""

import argparse
import json
from multiprocessing import get_context
from pathlib import Path

import mujoco as mj
import numpy as np
from glove_contact import CUT, OFF, Gauge, prepare, ramp
from glove_cross import digest
from glove_hold191 import LIFT, OUT, components, signature
from glove_model import write_json
from glove_reopen import Reopen
from glove_rig import LABELS
from glove_shapes import silhouette

SURFACES = ("grip", "bridge", "lower", "body", "external")


def surface(name):
    if name == "sample_grip":
        return 0
    if name in ("sample_guard", "sample_blank"):
        return 1
    if name in (
        "sample_well",
        "sample_upper_curve",
        "sample_mid_curve",
        "sample_lower_curve",
        "sample_toe",
    ):
        return 2
    return 3


class Support:
    def __init__(self, m):
        self.gauge = m.body("gauge").id
        self.groups = np.array([surface(m.geom(i).name) for i in range(m.ngeom)])
        self.bodies = m.geom_bodyid
        self.digits = Gauge(m, False).label
        self.parallel = -m.opt.gravity / np.linalg.norm(m.opt.gravity)
        self.force = np.zeros(6)
        self.net = np.zeros((len(LABELS), len(SURFACES)))
        self.normal = np.zeros_like(self.net)
        self.n = 0

    def read(self, m, d):
        self.n += 1
        for index, c in enumerate(d.contact):
            g, h = c.geom
            a, b = self.bodies[g], self.bodies[h]
            if self.gauge not in (a, b):
                continue
            row = self.digits[b if a == self.gauge else a]
            column = self.groups[g if a == self.gauge else h] if row != 6 else 4
            mj.mj_contactForce(m, d, index, self.force)
            # Contact frame maps world to local. The reported wrench is
            # on geom 2, so negate only when the gauge is geom 1.
            f = self.force[:3] @ c.frame.reshape(3, 3)
            self.net[row, column] += (-1 if a == self.gauge else 1) * (
                self.parallel @ f
            )
            self.normal[row, column] += self.force[0]

    def result(self, m):
        by_contact = self.net / self.n
        weight = float(m.body("gauge").mass[0] * np.linalg.norm(m.opt.gravity))
        return {
            "normal_N": (self.normal / self.n).tolist(),
            "vertical_N": by_contact.tolist(),
            "vertical_by_region_N": dict(
                zip(SURFACES, by_contact.sum(0).tolist(), strict=True)
            ),
            "vertical_by_digit_N": dict(
                zip(LABELS, by_contact.sum(1).tolist(), strict=True)
            ),
            "samples": self.n,
            "weight_N": weight,
            "balance_error_N": float(by_contact.sum() - weight),
        }


def replay(path):
    row = json.loads(path.with_suffix(".json").read_text())
    if signature(path) != row["archive_sha256"]:
        raise ValueError("Corrupt trajectory")
    c = Reopen(**row["test"])
    if "pct" in row or row.get("preload") == 250:
        from glove_bias191 import mechanics
        from glove_control import Glove

        law, estimate = mechanics(row["unit"], row.get("pct", row.get("preload")))
        plant = Glove(law, viscous=1.0)
    else:
        estimate, plant = components(row["unit"], c.system == "stock")
    _, m, d, obj = prepare(c, reference_law=estimate, test_spring=plant)
    payload = m.body("gauge")
    assert m.neq == m.nsensor == 0 and m.nmocap == 1
    assert np.isclose(np.linalg.norm(m.opt.gravity), 9.81, rtol=0, atol=1.0e-10)
    assert np.isclose(payload.mass[0], c.mass, rtol=0, atol=1.0e-8)
    assert (m.actuator_trnid[:, 0] < 22).all() and np.all(m.actuator_forcelimited)
    with np.load(path) as z:
        q, command, ff, tau, passive, contacts = (
            z[k] for k in ("q", "command", "feed", "tau", "passive", "contacts")
        )
        end = int(z["stop"])
        strength = z["authority"]
    assert end == 32700 and digest(q[: end + 1]) == row["hold_state_sha256"]
    assert digest(tau[:end]) == row["hold_tau_sha256"] and np.array_equal(d.qpos, q[0])
    descent = 0.82 if silhouette(c.shape) else 0.218
    forces = Support(m)
    y = Gauge(m, False)
    test = np.empty_like(contacts)
    kp = m.actuator_gainprm[:, 0].copy()
    kv = -m.actuator_biasprm[:, 2].copy()
    if obj is not None:
        mj.set_mjcb_passive(obj.passive)
    try:
        for i, alpha in enumerate(strength):
            d.mocap_pos[0, 1] = -0.072 - descent * ramp(i - LIFT, 480.0)
            if c.off and i == CUT:
                m.opt.disableflags |= OFF
            if i == end:
                m.opt.disableflags &= ~OFF
            if not (c.off and CUT <= i < end) and (
                alpha != 1 or (i and alpha != strength[i - 1])
            ):
                m.actuator_gainprm[:, 0] = alpha * kp
                m.actuator_biasprm[:, 1] = -alpha * kp
                m.actuator_biasprm[:, 2] = -np.sqrt(alpha) * kv
            d.ctrl[:] = command[i]
            m.actuator_biasprm[:, 0] = ff[i] * alpha
            mj.mj_step(m, d)
            if (
                not np.array_equal(q[i + 1], d.qpos)
                or not np.array_equal(tau[i], d.qfrc_actuator[:22])
                or (obj and not np.array_equal(passive[i], obj.last))
            ):
                raise ValueError((row["key"], i, "divergent mechanical state"))
            test[i] = y.inspect(m, d)[0]
            if CUT + 1500 <= i < end:
                forces.read(m, d)
    finally:
        mj.set_mjcb_passive(None)
    assert np.array_equal(test, contacts)
    assert (
        not np.any(d.qfrc_applied)
        and not np.any(d.xfrc_applied)
        and not any(w.number for w in d.warning)
    )
    if c.off:
        assert not np.any(tau[CUT:end])
    if not obj:
        assert not np.any(passive[:end])
    info = forces.result(m)
    np.testing.assert_allclose(
        np.sum(info["normal_N"], axis=1)[:6],
        row["hand_normal_N"],
        atol=1e-9,
        rtol=1e-11,
    )
    if (
        row.get("success", row.get("full", False))
        and abs(info["balance_error_N"]) > 0.01
    ):
        raise AssertionError("Mean vertical reaction inconsistent with static weight")
    return dict(
        info,
        key=row["key"],
        verified_steps=len(strength),
        hold_until_ms=end,
        offset_mm=(payload.ipos * 1000).tolist(),
        inertia_kg_m2=payload.inertia.tolist(),
        tape=row["archive_sha256"],
        state=row["hold_state_sha256"],
        tau=row["hold_tau_sha256"],
    )


def run(o):
    files = sorted((o.folder / "trials").glob("*.npz"))
    if not files:
        raise ValueError("No captures")
    with get_context("spawn").Pool(o.jobs) as pool:
        rows = []
        for r in pool.imap(replay, files):
            rows.append(r)
            print(len(rows), r["key"], r["balance_error_N"], flush=True)
    write_json(o.folder / "playback.json", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=OUT / "hold")
    p.add_argument("--jobs", type=int, default=1)
    run(p.parse_args())
