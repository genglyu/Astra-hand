"""Fast checks for the calibrated, preloaded Wave concept. No motor interface."""

import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import glove_accuracy as tracking
import mujoco as mj
import numpy as np
from glove_balance import absolute, solution, weights
from glove_bus import arrivals
from glove_compact import checked_profile
from glove_contact import Test, cases, prepare, simulate
from glove_control import Glove
from glove_coupling import CUT, TRANSFER_MS, Probe, tangent_step
from glove_cycles import Cycle, block, trial
from glove_export import DEST, HandTree, pack_tree, validate_tree
from glove_hysteresis import (
    EndStops,
    Spiral,
    StopBuffer,
    damping_only,
    nominal,
    plant,
    size_elements,
    table,
    thumb_variant,
)
from glove_identify import FIELDS, history, identify, pack, read
from glove_isolation import measure_pair, pulse
from glove_modes import crossing
from glove_phase import DIGIT, EXTENDED, FIST, Sequence
from glove_plan import Clearance, spline
from glove_precision import protocol, reduce
from glove_preload import ASSISTED, FLEX, passive, preload
from glove_reserve import FixedReserve, Spec
from glove_response import FINGER, fit, read_weights, verify
from glove_runtime import Servo
from glove_servo import (
    ADAPTIVE,
    BALANCED,
    CAPPED,
    DAMPED,
    GUARDED,
    PREDICT,
    TORSION,
    Local,
)
from glove_support import Support
from glove_torsion import REST, K
from glove_unload import Relax
from spin import HIGH, LOW


class SpringTests(unittest.TestCase):
    def test_inverse(self):
        tree, _ = tracking.reference_model(False)
        self.assertLess(validate_tree(HandTree(pack_tree(tree)), tree, 128), 1e-10)

    def test_stale_encoders(self):
        x = arrivals(
            10,
            np.arange(5),
            np.array([2, 5, 2, 1, 3]),
            np.array([False, False, False, False, True]),
        )
        np.testing.assert_array_equal(x, [0, 0, 0, 0, 3, 3, 3, 3, 3, 3])
        z = np.zeros(22)
        servo = Servo(DEST)
        q = tracking.pose(False, True)[0]
        for _ in range(100):
            servo.tick(q + 0.05, q, q, z, z, age_s=0.080)
        np.testing.assert_array_equal(servo.control.bias, z)
        with self.assertRaises(ValueError):
            servo.tick(q, q, q, z, z, age_s=-0.005)

    def test_calibration(self):
        servo = Servo(DEST)
        np.testing.assert_array_equal(servo.control.glove.effort, preload()["Nm"])
        self.assertEqual(servo.control.g, ADAPTIVE)
        clean = Servo(DEST, "drive", release=True)
        self.assertEqual(clean.control.g, GUARDED)
        with self.assertRaises(ValueError):
            clean.reopen(np.zeros(22), elapsed_ms=4)

    def test_energy(self):
        law = preload()
        spring = passive()
        mid = 0.5 * (law["Nm"][:, :-1] + law["Nm"][:, 1:])
        average = -np.diff(law["J"], axis=1) / law["dq"]
        np.testing.assert_allclose(average, mid, atol=1e-12, rtol=1.0e-11)
        self.assertTrue(np.all(law["Ns"] >= 0.0))
        self.assertFalse(set(ASSISTED).intersection(range(5, 9)))
        positions = np.searchsorted(ASSISTED, FLEX)
        velocity = np.zeros(22)
        for angle in np.linspace(LOW, HIGH, 161):
            static = spring.torque(angle, velocity)
            self.assertGreater(static[positions].min(), 0.05)
            for scale in [-2.0, 0.1, 3.0]:
                v = np.full(22, scale)
                self.assertLess((spring.torque(angle, v) - static) @ v[ASSISTED], 0.0)
        self.assertGreater(spring.stored(LOW) - spring.stored(HIGH), 1.0)

    def test_start_clearance(self):
        # A tiny yaw at radius 22.257 mm formerly triggered a 136 mm
        # deep initial contact when the bench and bottom face coincided.
        for name, c, _ in cases("paired", 35, 134398):
            if name == "034_preload":
                _, m, d, _ = prepare(c)
                self.assertEqual(d.ncon, 0)
                self.assertAlmostEqual(m.body("gauge").mass[0], c.mass)
                return
        self.fail("missing case")

    def test_pair_gradient(self):
        hand = Clearance()
        q = EXTENDED * 0.3 + FIST * 0.7
        hits = hand.rows(q, 0.0)
        pair = min(hits, key=lambda k: hits[k][0])
        depth, g = hits[pair]
        self.assertLess(depth, -2.0)
        self.assertTrue(any(hand.thumb[b] for b in pair))
        unit = g / np.linalg.norm(g)
        a = hand.rows(q + 1.0e-5 * unit)[pair][0]
        b = hand.rows(q - 1.0e-5 * unit)[pair][0]
        self.assertAlmostEqual((a - b) / 2.0e-5, g @ unit, delta=0.05 * abs(g @ unit))

    def test_spline(self):
        rng = np.random.default_rng(5)
        x = rng.uniform(LOW, HIGH, (9, 22))
        t = np.arange(-10, 600, dtype=float)
        q, v, a = spline(x, 40.0, t)
        self.assertLessEqual(max((q - HIGH).max(), (LOW - q).max()), 1.0e-12)
        h = 1.0e-3
        qb, vb, _ = spline(x, 40.0, t + h)
        qa, va, _ = spline(x, 40.0, t - h)
        np.testing.assert_allclose((qb - qa) * 0.5e3 / h, v, atol=1.0e-5)
        np.testing.assert_allclose((vb - va) * 0.5e3 / h, a, atol=0.25)
        np.testing.assert_allclose(q[0], x[0])
        np.testing.assert_allclose(q[-1], x[-1])

    def test_independent_torsion(self):
        spec = Cycle(system="torsion", damper=0.0)
        _, m, d, hidden = prepare(spec)
        self.assertIsNone(hidden)
        self.assertFalse(m.ntendon or m.neq)
        before = d.qfrc_spring.copy()
        d.qpos[9] += np.deg2rad(1.0)
        mj.mj_forward(m, d)
        np.testing.assert_allclose(
            d.qfrc_spring[ASSISTED], K * (REST - d.qpos[ASSISTED]), atol=1.0e-14
        )
        self.assertEqual(np.flatnonzero(d.qfrc_spring - before).tolist(), [9])
        self.assertFalse(d.qfrc_spring[5:9].any())
        case = tracking.Case(estimate_ms=4)
        records = []
        for motion in (1.0, 0.0):
            x, r = tracking.simulate(
                case, "drive", TORSION, damper=0.0, trajectory=pulse(9, motion)
            )
            self.assertEqual(x["depth_mm"], 0.0)
            records.append(r)
        item = measure_pair(*records, 9, 1.0)
        self.assertAlmostEqual(item["amplitude_deg"], 1.0, delta=0.04)
        self.assertLess(item["adjacent_paired_deg"], 1.0e-10)
        self.assertLess(item["adjacent_raw_deg"], 0.05)

    def test_history_and_passivity(self):
        tab = nominal("memory")
        np.testing.assert_allclose(
            table(alpha=0, slip=0)["Nm"][:, 320], K * REST, atol=1.0e-12
        )
        self.assertTrue((np.diff(tab["Nm"], axis=1) < 0).all())
        g = Glove(tab)
        v = np.zeros(22)
        y = v.copy()
        trace = []
        # Cyclic loading after initial settling. Every joint except #9
        # stays at zero, so leakage into other springs is measurable.
        for d in np.r_[np.arange(91), np.arange(89, -1, -1)]:
            y[9] = np.deg2rad(d)
            trace.append(g.torque(y, v))
        t = np.stack(trace)
        j = int(np.flatnonzero(ASSISTED == 9)[0])
        self.assertGreater(t[135, j] - t[45, j], 0.03)
        self.assertEqual(np.flatnonzero(np.ptp(t, axis=0) > 1.0e-9).tolist(), [j])
        for _ in range(100):
            np.testing.assert_allclose(g.torque(y, v), t[-1])
        self.assertLess(
            np.trapezoid(
                t[:, j], np.deg2rad(np.r_[np.arange(91), np.arange(89, -1, -1)])
            ),
            0.0,
        )
        g.reset_memory()
        np.testing.assert_allclose(g.torque(y, v), t[0])
        # A short reversal remains inside the wider minor loop.
        y[9] = 0.1
        g.torque(y, v)
        y[9] -= 0.001
        g.torque(y, v)
        self.assertGreater(g.bristle[1, j], 0.0)

    def test_matched_load_accepts_one_separate_pair_of_spring_models(self):
        from glove_mixed import controller, mixed_hand
        from glove_reopen import conditions

        c = conditions(next(block("cylinder", 1, 4441))[1], "powered", 100, False)
        c = replace(c, spring=1.0, scatter=0.0, viscous=0.0, thumb=1.0, ratios=None)
        unit = Glove(mixed_hand(3), viscous=1.0)
        ref = controller(3, "nominal")
        for setup, estimated, physical in (
            (c, None, unit),
            (c, ref, None),
            (replace(c, system="stock"), ref, unit),
            (replace(c, ratios=weights()), ref, unit),
            (replace(c, springs=False), ref, unit),
            (c, {**ref, "joints": ref["joints"][::-1]}, unit),
        ):
            with self.assertRaises(ValueError):
                prepare(setup, reference_law=estimated, test_spring=physical)
        tab, _, _, actual = prepare(c, reference_law=ref, test_spring=unit)
        self.assertIs(tab["law"], ref)
        self.assertIs(actual.base, unit)
        self.assertFalse(np.array_equal(ref["Nm"], unit.effort))
        # Nominal coefficients must agree with the old scaled design.
        expected = prepare(replace(c, thumb=0.5, ratios=weights()))[0]["law"]
        for k, arr in expected.items():
            np.testing.assert_array_equal(arr, ref[k])
        unit.torque(np.zeros(22), np.zeros(22))
        with self.assertRaises(ValueError):
            prepare(c, reference_law=ref, test_spring=unit)

    def test_split_fixed_palm_keeps_geometry_and_dynamics(self):
        from glove_paths import Mount
        from glove_rig import assembly, fixed_branches

        c = Mount(system="spiral", shape="cylinder", init="ready")
        xml = assembly(c.scene)
        xml.find("worldbody/body").set("pos", "1 0 0")
        with self.assertRaises(ValueError):
            fixed_branches(xml)
        _, m, d, _ = prepare(c)
        _, alt, other, _ = prepare(replace(c, split_palm=True))
        self.assertEqual(len(set(m.body_rootid[m.jnt_bodyid[:22]])), 1)
        self.assertEqual(len(set(alt.body_rootid[alt.jnt_bodyid[:22]])), 5)
        for key in (
            "body_mass",
            "body_inertia",
            "geom_contype",
            "geom_conaffinity",
            "exclude_signature",
            "jnt_range",
            "jnt_axis",
            "dof_frictionloss",
            "actuator_gainprm",
            "actuator_biasprm",
            "geom_size",
            "geom_bodyid",
        ):
            np.testing.assert_array_equal(getattr(m, key), getattr(alt, key))
        rng = np.random.default_rng(3201)
        for _ in range(15):
            other.qpos[:22] = d.qpos[:22] = rng.uniform(LOW, HIGH)
            other.qvel[:22] = d.qvel[:22] = rng.uniform(-5, 5, 22)
            mj.mj_forward(m, d)
            mj.mj_forward(alt, other)
            for key in (
                "geom_xpos",
                "geom_xmat",
                "xanchor",
                "xaxis",
                "qM",
                "qfrc_bias",
                "qfrc_passive",
                "qfrc_actuator",
            ):
                np.testing.assert_allclose(
                    getattr(d, key),
                    getattr(other, key),
                    rtol=0.0,
                    atol=1e-13,
                    err_msg=key,
                )
            np.testing.assert_array_equal(d.contact.geom, other.contact.geom)
            np.testing.assert_allclose(
                d.contact.dist, other.contact.dist, rtol=0.0, atol=1e-13
            )

    def test_fixed_palm_inertia_and_transmission(self):
        """Inspect the original shared palm before the contact solve."""
        from glove_paths import Mount

        _, m, d, _ = prepare(Mount(system="spiral", shape="cylinder", init="ready"))
        self.assertEqual((m.nu, m.nv, m.ntendon, m.neq), (22, 28, 0, 0))
        np.testing.assert_array_equal(m.actuator_trnid[:, 0], np.arange(22))
        self.assertTrue(np.all(m.actuator_trntype == mj.mjtTrn.mjTRN_JOINT))
        own = DIGIT[:, None] == DIGIT
        self.assertEqual(np.count_nonzero(~own), 386)
        eye = np.eye(m.nv)
        inertia = np.empty_like(eye)
        response = np.empty_like(eye[:22])
        rng = np.random.default_rng(4741850)
        for _ in range(32):
            # Arbitrary configurations, not a rollout or a feasible grasp.
            d.qpos[:22] = rng.uniform(LOW, HIGH)
            mj.mj_forward(m, d)
            np.testing.assert_array_equal(d.moment_rownnz, np.ones(22))
            np.testing.assert_array_equal(
                d.moment_colind[d.moment_rowadr], np.arange(22)
            )
            np.testing.assert_array_equal(
                d.actuator_moment[d.moment_rowadr], np.ones(22)
            )
            # Unit probes work with both sparse and dense inertia storage.
            for k, u in enumerate(eye):
                mj.mj_mulM(m, d, inertia[k], u)
            mj.mj_solveM(m, d, response, eye[:22])
            np.testing.assert_allclose(response @ inertia, eye[:22], atol=1e-12, rtol=0)
            for mat in (inertia, response):
                self.assertFalse(mat[:22, :22][~own].any())
                self.assertFalse(mat[:22, 22:].any())
                # There is still inertia coupling within each serial chain.
                for finger in range(5):
                    block = mat[:22, :22][np.ix_(DIGIT == finger, DIGIT == finger)]
                    self.assertTrue(np.triu(block, k=1).any())

    def test_all_22_axes_leave_every_other_passive_torque_unchanged(self):
        # Replay paired encoder histories directly into the passive laws.
        # The source alone crosses both compressed stops, reverses near
        # the midpoint, and changes velocity at a fixed angle.
        from glove_mixed import mixed_hand

        m, _ = tracking.reference_model(True)
        limits = m.jnt_range[:22].T
        frac = np.array([0.5, 0.001, 0.999, 0.45, 0.51, 0.5, 0.5])
        position = limits[0] + frac[:, None] * (limits[1] - limits[0])
        speed = np.array([0.0, -1.0, 1.0, -1.0, 0.1, -0.1, 1.0])
        quiet = position[0].copy()
        # Use a private data object. This diagnostic never steps the plant.
        d = mj.MjData(m)
        for law in (nominal("memory", 1.0), mixed_hand(5)):
            for j in range(22):
                plain, moved = (EndStops(Glove(law, viscous=1.0), m) for _ in range(2))
                observed = []
                for k, v in enumerate(speed):
                    for device in (plain, moved):
                        d.qfrc_passive[:] = 0.0
                        d.qpos[:] = quiet
                        d.qvel[:] = 0.0
                        if device is moved:
                            d.qpos[j] = position[k, j]
                            d.qvel[j] = v
                        device.passive(m, d)
                        np.testing.assert_array_equal(d.qfrc_passive, device.last)
                    observed.append(moved.last - plain.last)
                    unaffected = moved.base.indices != j
                    np.testing.assert_array_equal(
                        moved.base.bristle[:, unaffected],
                        plain.base.bristle[:, unaffected],
                    )
                changed = np.flatnonzero(np.any(observed, axis=0))
                self.assertEqual(changed.tolist(), [j] if j in moved.axes else [])

    def test_separate_thumb_preload_keeps_the_same_damping(self):
        full = nominal("memory", 1.0)
        thumb = full["joints"] < 5
        for f in (0.0, 0.5, 1.0):
            law = thumb_variant(full, f)
            for key in ("Nm", "J", "plateau"):
                a = full[key].T if key == "plateau" else full[key]
                b = law[key].T if key == "plateau" else law[key]
                np.testing.assert_array_equal(a[~thumb], b[~thumb])
                np.testing.assert_array_equal(a[thumb] * f, b[thumb])
            for key in ("width", "Ns", "initial", "joints"):
                np.testing.assert_array_equal(law[key], full[key])
        self.assertTrue(np.any(full["plateau"][:, thumb] > 0.0))
        for f in (-0.2, np.nan, 1.2):
            with self.assertRaises(ValueError):
                thumb_variant(full, f)

    def test_damping_ablation_and_motor_emulation(self):
        cfg = Spec(system="spiral", control="capped", thumb=0.5)
        law = nominal("memory", 1.0)
        plain = damping_only(law)
        damper = Glove(plain, viscous=1.0)
        for q in (EXTENDED, FIST, EXTENDED):
            v = np.linspace(-0.3, 0.5, 22)
            np.testing.assert_allclose(damper.torque(q, v), -law["Ns"] * v[ASSISTED])
            np.testing.assert_array_equal(damper.torque(q, np.zeros(22)), 0.0)
            self.assertEqual(damper.stored(q), 0.0)
        self.assertTrue(np.any(law["Nm"]) and np.any(law["plateau"]))
        ctl = Local(tracking.calibration(True, True), "drive", CAPPED)
        y = EXTENDED.copy()
        start = 0.25 * FIST + 0.75 * y
        bias = np.full(22, 0.05)
        for p in (0, 50, 100):
            seq = FixedReserve(cfg, p, False)
            for t in (0, 640, 1200):
                cmd, ff, _ = seq.maintain(ctl, y, CUT + t, t, start, bias, None)
                f = 1.0 if not t else p / 100
                np.testing.assert_allclose(cmd, start * f + (1 - f) * y)
                np.testing.assert_allclose(ff, bias * f)
        # Only the encoder of a single assisted axis is changed.
        seq = FixedReserve(cfg, 0, True)
        seq.closing(y)
        seq.update(y, CUT, seq.nominal.copy())
        before = seq.emulated.copy()
        y[9] += np.deg2rad(0.2)
        seq.update(y, CUT + 2, seq.nominal.copy())
        np.testing.assert_array_equal(np.flatnonzero(seq.emulated - before), [9])
        np.testing.assert_array_equal(seq.emulated[[3, 5, 6, 7, 8, 17]], 0.0)

    def test_stop_buffer_is_local_conservative_and_passive(self):
        h = 1e-7
        law = StopBuffer
        self.assertEqual(law.torque(law.travel), 0.0)
        self.assertEqual(law.torque(-1.0), law.moment)
        for angle in np.linspace(-0.01, 2 * law.travel, 83):
            derivative = (law.energy(angle + h) - law.energy(angle - h)) / (2 * h)
            self.assertAlmostEqual(law.torque(angle), -derivative, places=8)
            self.assertGreaterEqual(law.energy(angle), 0)
        m, _ = tracking.reference_model(True)
        self.assertEqual(m.jnt_range[law.axis, 0], 0.0)
        a, b = mj.MjData(m), mj.MjData(m)
        ref = Glove(nominal("memory", 1.0), viscous=1)
        pad = StopBuffer(Glove(nominal("memory", 1.0), viscous=1))
        for q in (0.004, 0.0, 0.015, 0.02, 0.01):
            a.qpos[:] = b.qpos[:] = EXTENDED
            a.qpos[law.axis] = b.qpos[law.axis] = q
            a.qfrc_passive[:] = b.qfrc_passive[:] = 0
            ref.passive(m, a)
            pad.passive(m, b)
            np.testing.assert_allclose(
                b.qfrc_passive - a.qfrc_passive,
                np.eye(22)[law.axis] * law.torque(q),
                atol=1e-15,
            )
            np.testing.assert_array_equal(ref.bristle, pad.base.bristle)

    def test_trim_has_no_cross_joint_action(self):
        from glove_trim import START, Settle

        m, _ = tracking.reference_model(True)
        stops = EndStops(Glove(nominal("memory", 1)), m)
        cap = m.actuator_forcerange[:22, 1]
        servo = Settle(stops, EXTENDED, "local")
        np.testing.assert_array_equal(servo.axes[servo.enabled], [4, 11, 15, 20])
        ff = np.zeros(22)
        y = EXTENDED.copy()
        y[11] += np.deg2rad(0.25)
        y[15] -= np.deg2rad(0.50)
        y[6] += np.deg2rad(0.22)
        y[20] += np.deg2rad(0.009)
        np.testing.assert_array_equal(servo.apply(START - 2, y, ff, cap), ff)
        prev = ff
        for j in range(START, START + 1200, 2):
            out = servo.apply(j, y, ff, cap)
            np.testing.assert_array_equal(np.flatnonzero(out), [11])
            self.assertLessEqual(abs(out[11] - prev[11]), 0.000960001)
            prev = out
        self.assertAlmostEqual(out[11], -0.13)
        np.testing.assert_array_equal(ff, np.zeros(22))
        y[11] += np.deg2rad(0.45)
        for j in range(START + 1200, START + 1600, 2):
            out = servo.apply(j, y, ff, cap)
        np.testing.assert_array_equal(out, ff)
        nominal_controller = Settle(stops, EXTENDED, "late")
        out = nominal_controller.apply(START, EXTENDED, ff, cap)
        np.testing.assert_array_equal(out, ff)
        for j in range(START + 2, START + 300, 2):
            out = nominal_controller.apply(j, EXTENDED, ff, cap)
        np.testing.assert_array_equal(np.flatnonzero(out), [4, 11, 15, 20])
        np.testing.assert_allclose(
            out[stops.axes], -stops.torque(EXTENDED[stops.axes]), atol=1e-12
        )

    def test_end_stops_are_local_potential_gradients(self):
        m, _ = tracking.reference_model(True)
        hand = Glove(nominal("memory", 1))
        stops = EndStops(hand, m)
        self.assertEqual(set(range(22)) - set(stops.axes), {3, 5, 6, 7, 8})
        h = 1e-7
        rest = (stops.low + stops.high) * 0.5
        self.assertTrue(np.all(stops.torque(rest) == 0))
        for start, sign in ((stops.low, 1), (stops.high, -1)):
            for f in (-0.5, 0.0, 0.2, 0.5, 0.85, 1.0, 1.1):
                q = start + sign * f * stops.width
                energy_grad = (stops.energy(q - h) - stops.energy(q + h)) / (2 * h)
                np.testing.assert_allclose(
                    stops.torque(q), energy_grad, atol=2e-9, rtol=1e-8
                )
                self.assertTrue(np.all(sign * stops.torque(q) >= 0))
                self.assertTrue(np.all(stops.energy(q) >= 0))
            for i in range(len(rest)):
                q = rest.copy()
                q[i] = start[i] + sign * stops.width / 2
                out = stops.torque(q)
                np.testing.assert_array_equal(np.flatnonzero(out), [i])
                self.assertAlmostEqual(out[i], sign * stops.cap[i] / 2, places=12)
        # Nominal compensation follows the planned positions and is limited
        # to the stored ticks and profiles. No other motor may see an offset.
        ticks = np.arange(0, 37, 2)
        goals = np.zeros((37, 22))
        goals[np.ix_(ticks, stops.axes)] = (
            stops.low + np.linspace(0, 1.2, len(ticks))[:, None] * stops.width
        )
        gains = np.arange(1, 23, dtype=float)
        lead = np.zeros_like(goals)
        stops.compensate(goals, lead, gains, ticks)
        np.testing.assert_allclose(
            -lead[np.ix_(ticks, stops.axes)] * gains[stops.axes],
            stops.torque(goals[np.ix_(ticks, stops.axes)]),
            atol=0.001,
        )
        self.assertFalse(lead[:, [3, 5, 6, 7, 8]].any())
        self.assertFalse(lead[1::2].any())
        self.assertFalse(lead[-1].any())
        # Check the force actually installed in MuJoCo. No new command,
        # position constraint or contact-dependent spring input is involved.
        data = mj.MjData(m)
        data.qpos[stops.axes] = stops.low + 0.2 * stops.width
        stops.passive(m, data)
        changed = data.qfrc_passive[:22] - hand.last
        np.testing.assert_allclose(
            changed[stops.axes], stops.torque(data.qpos[stops.axes]), atol=1e-15
        )
        self.assertFalse(changed[[3, 5, 6, 7, 8]].any())

    def test_hard_stop_reference_is_local_and_independent_of_actual_force(self):
        rng = np.random.default_rng(20261228)
        for kind in ("linear", "elastic", "memory"):
            base = nominal(kind, 1.0)
            augmented = StopBuffer.augment(base)
            with self.assertRaises(ValueError):
                StopBuffer.augment(augmented)
            hand = Glove(base, viscous=1.0)
            full = Glove(augmented, viscous=1.0)
            for goal in rng.uniform(-0.1, 1.5, 101):
                q = rng.uniform(-0.1, 1.2, 22)
                q[17] = np.deg2rad(goal)
                vel = rng.uniform(-1, 1, 22)
                a = hand.torque(q, vel)
                b = full.torque(q, vel)
                np.testing.assert_allclose(a, b[:-1], rtol=0, atol=1e-14)
                # Max interpolation error for the 0.1 degree grid.
                self.assertLess(abs(b[-1] - StopBuffer.torque(q[17])), 0.0004)
                self.assertGreaterEqual(b[-1], 0)
                self.assertLessEqual(b[-1], StopBuffer.moment + 1e-12)

    def test_individual_strengths_and_calibration_order(self):
        scale = np.array(absolute())
        self.assertEqual(len(scale), 16)
        self.assertGreaterEqual(min(scale), 0.125)
        current = nominal("memory", 1)
        sized = size_elements(current, scale)
        for k in ("Ns", "width", "joints", "initial"):
            np.testing.assert_array_equal(current[k], sized[k])
        np.testing.assert_array_equal(
            sized["plateau"], current["plateau"] * scale[None, :]
        )
        case = tracking.Case()
        a = plant(case, Spiral(ratios=absolute()), 1)
        b = plant(case, Spiral(), 1, thumb=0.5, ratios=weights())
        for k in ("effort", "plateau", "energy", "damping", "bristle"):
            np.testing.assert_array_equal(getattr(a, k), getattr(b, k))
        with self.assertRaises(ValueError):
            size_elements(current, scale[:-1])
        with self.assertRaises(ValueError):
            plant(case, Spiral(ratios=absolute()), 1, thumb=0.5)
        # Changing one joint's statistics cannot change a neighbor's setting.
        z = np.zeros(16)
        np.testing.assert_array_equal(solution(z, z), np.full(16, 0.5))
        for i in range(16):
            change = solution(np.eye(16)[i], z)
            np.testing.assert_array_equal(np.flatnonzero(change != 0.5), [i])

    def test_spiral_cut(self):
        c = Cycle(
            system="spiral",
            close="guard",
            release="plan",
            damper=0.0,
            feedback_ms=230,
            blend_ms=150,
            fade_ms=520,
        )
        x, r = trial(c)
        k = int(r["stop"])
        self.assertFalse(r["tau"][c.dark : k].any())
        self.assertGreater(x["final_normal_N"], 5.0)
        self.assertLess(x["stroke_rms_22_deg"], 0.15)
        self.assertLess(x["reopen_pp_all_deg"], 0.05)
        self.assertLess(x["speed_ratio"], 1.0)
        self.assertLess(x["powerup_jump_Nm"], 0.05)
        self.assertFalse(mj.get_mjcb_passive())
        self.assertEqual(x["firmware_violations"] + x["saturated"], 0)

    def test_restore_before_clipping(self):
        # A free index can move outside the software command range. At 576
        # ms the clipped first target crosses the opposing distal phalanx.
        case = dict(block("blackout", 22, 84044673))[21]
        c = replace(
            case,
            system="spiral",
            damper=0.0,
            feedback_ms=230,
            blend_ms=150,
            close="guard",
            release="recover",
        )
        self.assertEqual(c.interruption, 576)
        x, r = trial(c)
        i = int(r["stop"])
        measured = r["q"][i, :22]
        self.assertGreater(measured[6] - HIGH[6], np.deg2rad(9.0))
        model = Clearance()
        old = measured.clip(LOW, HIGH)
        safe = model.unload(measured)
        self.assertLess(min(d for d, _ in model.rows(old).values()), -8.0)
        self.assertTrue(np.all((safe >= LOW) & (safe <= HIGH)))
        self.assertFalse(any(d < -0.1 for d, _ in model.rows(safe).values()))
        self.assertEqual(x["firmware_violations"] + x["saturated"], 0)
        self.assertEqual(x["stroke"]["peak_N"], 0.0)
        self.assertLess(x["stroke_peak_22_deg"], 1.0)
        self.assertLess(x["reopen_pp_all_deg"], 0.05)

    def test_ordered_damping_and_split(self):
        config = Cycle(
            system="spiral",
            damper=1.0,
            interruption=0,
            close="guard",
            release="recover",
            init="flat",
            feedback_ms=230,
            blend_ms=150,
        )
        x, r = trial(config)
        self.assertLess(x["dark"]["velocity_ratio"], 1.0)
        self.assertEqual(x["stroke"]["peak_N"], 0.0)
        self.assertFalse(r["tau"][: int(r["stop"])].any())
        self.assertGreater(x["min_normal_N"], 1.0)
        c = tracking.Case(end="micro", duration=230, estimate_ms=6)
        score, _ = tracking.simulate(c, "drive", DAMPED, damper=1.0, spiral=Spiral())
        self.assertTrue(reduce(score)["pass"])

    def test_low_friction_stability(self):
        # Repeat a recorded low-friction, slow-bus failure on an unsprung
        # joint. No new force source and no change to the physical plant.
        c = replace(list(protocol(28, 936160224, "challenge"))[-1][1], estimate_ms=6)
        before = crossing(
            7,
            PREDICT,
            feedback_ms=c.encoder_ms,
            command_ms=c.transmit_ms,
            p=c.torque,
            d=c.kd,
        )
        after = crossing(
            7,
            CAPPED,
            feedback_ms=c.encoder_ms,
            command_ms=c.transmit_ms,
            p=c.torque,
            d=c.kd,
        )
        self.assertGreater(before["gain"], 1.0)
        self.assertAlmostEqual(before["hz"], 5.0, delta=0.1)
        self.assertLess(after["gain"], 0.9)
        score, r = tracking.simulate(c, "drive", CAPPED, damper=1.0, spiral=Spiral())
        self.assertTrue(reduce(score)["pass"])
        self.assertLess(np.rad2deg(np.ptp(r["q"][-601:-1, 7])), 0.06)
        self.assertEqual(float(abs(r["passive"][:, 5:9]).max()), 0.0)

    def test_independent_damping_budget(self):
        tab = tracking.calibration(True, True)
        for damping in (0.0, 1.0):
            tab["law"] = nominal("memory", damping)
            ctl = Local(tab, "drive", BALANCED)
            expected = np.zeros(22)
            expected[ASSISTED] = 0.75 * tab["law"]["Ns"] / tab["kd"][ASSISTED]
            np.testing.assert_allclose(ctl.extra_p, expected)
            np.testing.assert_array_equal(ctl.extra_p[5:9], 0.0)
            self.assertTrue(np.all(ctl.hold_kp <= 0.45 + expected))
        self.assertEqual(crossing(7, CAPPED), crossing(7, BALANCED))
        c = Cycle(
            system="spiral",
            damper=1.0,
            close="guard",
            release="recover",
            feedback_ms=230,
            blend_ms=150,
            fade_ms=520,
            shape="cylinder",
            init="ready",
            control="balanced",
        )
        x, r = trial(c)
        self.assertTrue(x["retained"])
        self.assertEqual(x["test"]["control"], "balanced")
        self.assertFalse(r["tau"][c.dark : int(r["stop"])].any())
        self.assertLess(x["reopen_pp_all_deg"], 0.1)

    def test_helper_motion_stays_inside_one_digit(self):
        tab = tracking.calibration(True, True)
        tab["law"] = nominal("memory", 1.0)
        ctl = Local(tab, "drive", BALANCED)
        z = np.zeros(22)
        ctl.glove.torque(FIST, z)
        memory = ctl.glove.bristle.copy()
        for j in range(22):
            for pad, limit in ((False, 1.0), (True, 2.5)):
                help_step = tangent_step(ctl, j, EXTENDED, EXTENDED, z, pad=pad)
                np.testing.assert_array_equal(help_step[DIGIT != DIGIT[j]], 0.0)
                self.assertEqual(help_step[j], 0.0)
                self.assertLessEqual(np.linalg.norm(help_step), limit + 1e-12)
        np.testing.assert_array_equal(ctl.glove.bristle, memory)
        np.testing.assert_array_equal(ctl.glove.previous, FIST[ASSISTED])

    def test_bench_identification_is_causal_and_monotone(self):
        folder = Path(__file__).resolve().parents[1] / "research/elastic"
        data = read(folder / "middle_mcp_synthetic.csv")
        laws, rows = identify(data)
        score = {v["model"]: v["rms_mNm"] for v in rows}
        self.assertLess(score["memory"], score["curve"] / 4)
        self.assertGreater(rows[0]["excluded_test"], 0)
        self.assertEqual(set(data), {9})
        # Withheld torques can change reported error but no fitted coefficient.
        data[9]["test"][0][2][:] += 0.1
        other, changed = identify(data)
        self.assertGreater(changed[-1]["rms_mNm"], 90)
        for kind, law in laws.items():
            for k, v in law.items():
                np.testing.assert_array_equal(v, other[kind][k])
            self.assertLessEqual(np.diff(law["Nm"], axis=1).max(), 1e-10)
            self.assertTrue(np.all(law["plateau"] >= 0))
            self.assertGreaterEqual(law["Ns"].min(), 0)
        device = Glove(laws["memory"], viscous=1.0)
        q = np.zeros(22)
        tau = []
        for deg in (0, 50, 47, 45, 45, 43, 45):
            q[9] = np.deg2rad(deg)
            tau.append(device.torque(q, np.zeros_like(q))[0])
        self.assertEqual(tau[3], tau[4])
        self.assertGreater(tau[3], tau[-1])

    def test_selection_keeps_axes_and_scoring_independent(self):
        from copy import deepcopy

        folder = Path(__file__).resolve().parents[1] / "research/elastic"
        scans = read(folder / "middle_mcp_synthetic.csv")
        with self.assertRaises(ValueError):
            identify(scans, select=True)
        # A second axis copied only for the unit test. Altering either
        # scoring torque, or fitting the other joint, cannot alter axis 9.
        scans[9]["select"] = deepcopy(scans[9]["test"])
        scans[13] = deepcopy(scans[9])
        controls, rows = identify(scans, select=True)
        self.assertEqual(
            [v["model"] for v in rows if v["chosen"]], ["memory", "memory"]
        )
        for q, v, tau in scans[13]["fit"] + scans[13]["select"]:
            tau[:] = 0.29 - 0.14 * q - 0.02 * v
        scans[9]["test"][0][2][:] -= 0.2
        changed, scores = identify(scans, select=True)
        self.assertEqual(
            [v["model"] for v in scores if v["chosen"]], ["memory", "linear"]
        )
        for key in ("Nm", "J", "Ns", "range_rad"):
            np.testing.assert_array_equal(
                controls["chosen"][key][0], changed["chosen"][key][0]
            )
        for law in (controls, changed):
            np.testing.assert_array_equal(
                law["chosen"]["plateau"][:, 0], law["memory"]["plateau"][:, 0]
            )
        self.assertFalse(changed["chosen"]["plateau"][:, 1].any())
        self.assertEqual(
            [r["select_rms_mNm"] for r in rows[:3]],
            [r["select_rms_mNm"] for r in scores[:3]],
        )
        self.assertGreater(scores[2]["rms_mNm"], 190)
        with TemporaryDirectory() as dst:
            csvfile = Path(dst) / "reused.csv"
            csvfile.write_text(
                ",".join(FIELDS) + "\n9,select,a,0,0,0,0\n9,test,a,0,0,0,0\n"
            )
            with self.assertRaisesRegex(ValueError, "more than one"):
                read(csvfile, select=True)
            with self.assertRaisesRegex(ValueError, "Invalid scan label"):
                read(csvfile)

    def test_full_identified_controller_requires_consistent_tables(self):
        # Use an artificial but physically signed table with four separate
        # sliders. Every coordinate must cover the full command interval.
        ref = nominal("memory", 1.0)
        models = {
            j: {
                "Nm": ref["Nm"][i],
                "Ns": ref["Ns"][i],
                "plateau": np.repeat(ref["plateau"][:, i] / 2, 2),
                "range_rad": [LOW[j], HIGH[j]],
            }
            for i, j in enumerate(ASSISTED)
        }
        with TemporaryDirectory() as dest:
            path = Path(dest) / "memory.npz"
            np.savez(path, **pack(models))
            verified = checked_profile(path)
            self.assertEqual(verified["width"].shape, (4, 16))
            np.savez(path, **pack({9: models[9]}))
            with self.assertRaises(ValueError):
                checked_profile(path)
            for k, i, v in (
                ("joints", 1, 9),
                ("width", (0, 1), 0.0),
                ("Nm", (0, 2), np.nan),
                ("J", (0, 2), 12.0),
                ("range_rad", (0, 0), 0.0),
                ("Ns", 0, -0.01),
                ("plateau", (3, 2), -0.1),
            ):
                with self.subTest(field=k):
                    bad = pack(models)
                    bad[k][i] = v
                    np.savez(path, **bad)
                    with self.assertRaises(ValueError):
                        checked_profile(path)

    def test_unknown_history_and_incomplete_csv(self):
        _, ok = history(np.deg2rad([0.0, 2.0, 2.0, 4.0, 12.0, 11.0, 10.0]))
        np.testing.assert_array_equal(ok, [False] * 4 + [True] * 3)
        with TemporaryDirectory() as dest:
            f = Path(dest) / "malformed.csv"
            f.write_text(",".join(FIELDS) + "\n9,fit,a,0,0,0,nan\n")
            with self.assertRaises(ValueError):
                read(f)
            f.write_text("axis,split\n")
            with self.assertRaises(ValueError):
                read(f)

    def test_learned_support_cannot_cross_fingers(self):
        np.testing.assert_array_equal(DIGIT, FINGER)
        h = read_weights()
        self.assertGreater(np.linalg.norm(h), 0.1)
        self.assertEqual(h.shape, (22, 22))
        identity = np.broadcast_to(np.eye(22), (2, 40, 22, 22))
        np.testing.assert_array_equal(fit(identity), 0.0)
        for k, v in ((1, 0.1), (5, 0.0001), (4, 2.51), (0, np.nan)):
            bad = h.copy()
            bad[k, 1] = v
            with self.assertRaises(ValueError):
                verify(bad)

    def test_matched_transfer_timing(self):
        spec = next(block("cylinder", 1, 6921))[1]
        cfg = replace(spec, close="guard", release="recover", system="spiral")
        initial = EXTENDED + 0.003
        expected = Sequence(
            False,
            "guard",
            "recover",
            seed=cfg.seed,
            jitter_ms=cfg.jitter_ms,
            rate=cfg.rate,
        ).closing(initial)
        support = Support(5700, timing=cfg)
        seated = Probe(np.deg2rad(1), "seated", 5700, 2, timing=cfg)
        hold, pulse = support.closing(initial), seated.closing(initial)
        for ref, a, b in zip(expected, hold, pulse, strict=True):
            np.testing.assert_array_equal(ref, a[: len(ref)])
            np.testing.assert_array_equal(
                a[: CUT + TRANSFER_MS], b[: CUT + TRANSFER_MS]
            )
        np.testing.assert_allclose(
            np.rad2deg(pulse[0][-1] - hold[0][-1]), np.eye(22)[2]
        )
        with self.assertRaises(ValueError):
            Probe(0.0, "finger", axis=2)

    def test_local_unload(self):
        cfg = next(block("cylinder", 1, 6921))[1]
        seq = Relax(cfg, "transfer", "short")
        low, high = seq.travel.T
        y = (low + high) / 2
        y[[0, 3, 17]] = low[[0, 3, 17]] + np.deg2rad(1)
        y[15] = high[15] - np.deg2rad(1)
        # Move away from a lower and an upper stop. Also include an axis
        # moving toward its near stop, a stationary axis and a distant axis.
        delta = np.zeros(22)
        delta[[0, 15, 3, 10]] = np.deg2rad([2.5, -8, -0.5, 10])
        q, v, a = [
            s * delta
            for s in tracking.minimum_jerk(np.arange(1001)[:, None] - 400, 600)
        ]
        q += y
        before = [t.copy() for t in (q, v, a)]
        out = seq.advance_from_limits(y, q, v, a)
        np.testing.assert_array_equal(np.flatnonzero(seq.advance), [0, 15])
        np.testing.assert_allclose(np.rad2deg(seq.advance[[0, 15]]), [2.5, -4])
        np.testing.assert_allclose(out[0][280], y + seq.advance)
        for prev, now in zip(before, out, strict=True):
            np.testing.assert_array_equal(
                prev[:, seq.advance == 0], now[:, seq.advance == 0]
            )
            np.testing.assert_allclose(prev[[0, -1]], now[[0, -1]], atol=1e-12)
        seq.advance_from_limits((high + low) / 2, *before)
        self.assertFalse(seq.advance.any())

    def test_buffer_retreat(self):
        cfg = next(block("cylinder", 1, 6921))[1]
        seq = Relax(cfg, "transfer", "short")
        seq.edge_only = True
        low, high = seq.travel.T
        axes = np.r_[ASSISTED, StopBuffer.axis]
        for start, sign in ((low, 1.0), (high, -1.0)):
            # Sweep all 22 axes at once. No advance on an unbuffered
            # joint, beyond the edge, towards a stop or past the endpoint.
            for gap, move, expected in (
                (0.4, 9, 0.6),
                (0.4, 0.3, 0.3),
                (0.4, -0.2, 0),
                (1.0, 8, 0),
                (1.2, 4, 0),
                (0.5, 0, 0),
            ):
                y = start + sign * np.deg2rad(gap)
                qs = [
                    v * sign * np.deg2rad(move) * np.ones(22)
                    for v in tracking.minimum_jerk(np.arange(1001)[:, None] - 400, 600)
                ]
                qs[0] += y
                old = [t.copy() for t in qs]
                seq.advance_from_limits(y, *qs)
                change = np.zeros(22)
                change[axes] = sign * expected
                np.testing.assert_allclose(np.rad2deg(seq.advance), change, atol=1e-10)
                np.testing.assert_allclose(
                    qs[0][280], y + np.deg2rad(change), atol=1e-13
                )
                for orig, altered in zip(old, qs, strict=True):
                    np.testing.assert_array_equal(
                        orig[:, change == 0], altered[:, change == 0]
                    )
                    np.testing.assert_allclose(
                        orig[[0, -1]], altered[[0, -1]], atol=1e-12
                    )

    def test_local_clearance_veto(self):
        from types import SimpleNamespace

        cfg = next(block("cylinder", 1, 6921))[1]
        seq = Relax(cfg, "transfer", "short")
        seq.edge_only = seq.guard_extra = True
        low, high = seq.travel.T
        y = (low + high) / 2
        y[[0, 17]] = low[[0, 17]] + np.deg2rad(0.4)
        y[15] = high[15] - np.deg2rad(0.4)
        move = np.zeros(22)
        move[[0, 15, 17, 19]] = np.deg2rad([5, -5, 5, 2])
        path = [
            v * move for v in tracking.minimum_jerk(np.arange(1001)[:, None] - 400, 600)
        ]
        path[0] += y
        # One finger pair is too close. Two affected axes open the
        # gap, and another consumes it. Veto only the last one.
        normal = np.zeros(22)
        normal[[0, 15, 17, 19]] = (10, -3, -50, -10)
        seq.model = SimpleNamespace(
            rows=lambda point, threshold: {(0, 1): (0.6, normal)},
            palm=[False, False],
            thumb=[False, False],
        )
        result = seq.advance_from_limits(y, *(p.copy() for p in path))
        np.testing.assert_allclose(
            np.rad2deg(seq.advance[[0, 15, 17]]), [1.6, -1.6, 0.6]
        )
        unchanged = np.setdiff1d(np.arange(22), [0, 15, 17])
        for old, new in zip(path, result, strict=True):
            np.testing.assert_array_equal(old[:, unchanged], new[:, unchanged])
            np.testing.assert_allclose(old[[0, -1]], new[[0, -1]], atol=1e-12)
        seq.model.rows = lambda point, threshold: {(0, 1): (0.9, normal)}
        seq.advance_from_limits(y, *(p.copy() for p in path))
        self.assertAlmostEqual(np.rad2deg(seq.advance[17]), 1.6)
        seq.model.thumb[0] = True
        seq.advance_from_limits(y, *(p.copy() for p in path))
        self.assertAlmostEqual(np.rad2deg(seq.advance[17]), 0.6)

    def test_rebound_probe_is_not_a_command(self):
        from types import SimpleNamespace

        cfg = next(block("cylinder", 1, 6921))[1]
        seq = Relax(cfg, "transfer", "short")
        seq.edge_only = seq.guard_extra = True
        low, high = seq.travel.T
        y = (low + high) / 2
        y[17] = low[17] + np.deg2rad(0.5)
        move = np.zeros(22)
        move[17] = np.deg2rad(3.5)
        path = [
            v * move for v in tracking.minimum_jerk(np.arange(1001)[:, None] - 400, 600)
        ]
        path[0] += y
        # At a proximal angle of 2 degrees the reference still clears.
        # A nearby ring segment is only exposed during the first 400 ms.
        path[0][:, 13] += np.deg2rad(np.clip((np.arange(1001) - 400) / 600, 0, 1))
        gradient = np.zeros(22)
        gradient[17] = -60

        def clearance(q, threshold):
            if q[13] > y[13] or q[17] <= low[17] + np.deg2rad(2.5):
                return {}
            return {(1, 0): (0.4, gradient)}

        seq.model = SimpleNamespace(
            rows=clearance, palm=[False, False], thumb=[False, False]
        )

        def test_pose():
            return seq.advance_from_limits(y, *(p.copy() for p in path))

        direct = test_pose()
        self.assertAlmostEqual(np.rad2deg(direct[0][280, 17]), 2)
        seq.allow_rebound = True
        corrected = test_pose()
        self.assertAlmostEqual(np.rad2deg(corrected[0][280, 17]), 1)
        mask = np.arange(22) != 17
        for a, b in zip(direct, corrected, strict=True):
            np.testing.assert_array_equal(a[:, mask], b[:, mask])
            np.testing.assert_allclose(a[[0, -1]], b[[0, -1]], atol=1e-12)
        seq.model.rows = lambda q, threshold: {}
        for a, b in zip(direct, test_pose(), strict=True):
            np.testing.assert_array_equal(a, b)

    def test_dorsal_envelope(self):
        base = Cycle()
        _, plain, _, _ = prepare(base)
        _, cover, d, _ = prepare(Cycle(shell=70))
        np.testing.assert_allclose(plain.body_mass, cover.body_mass)
        self.assertEqual(plain.nq, cover.nq)
        self.assertEqual(d.ncon, 0)
        self.assertGreater(cover.ngeom, plain.ngeom)
        self.assertEqual(cover.neq, 0)
        self.assertEqual(cover.nu, 22)

    def test_order(self):
        seq = Sequence(True, "last", "plan")
        ref, _, _ = seq.closing(EXTENDED)
        np.testing.assert_allclose(ref[-1], FIST)
        sync, _ = trial(Cycle(close="sync", release="sync"))
        fixed, f = trial(Cycle(close="last", release="thumb"))
        plan, r = trial(Cycle(close="last", release="plan"))
        b = int(r["stop"])
        np.testing.assert_array_equal(f["q"][: b + 1], r["q"][: b + 1])
        self.assertTrue(sync["closing"]["peak_N"] > 10.0)
        self.assertEqual(plan["closing"]["peak_N"], 0.0)
        self.assertGreater(plan["final_normal_N"], 5.0)
        self.assertLess(plan["stroke_peak_22_deg"], fixed["stroke_peak_22_deg"] * 0.3)
        self.assertLess(plan["stroke"]["peak_N"], 0.01)
        self.assertEqual(plan["saturated"] + plan["firmware_violations"], 0)
        self.assertLess(plan["reopen_pp_all_deg"], 0.06)

    def test_opening_feedback(self):
        for end, mode in [("work", "local"), ("edge", "drive")]:
            result, _ = tracking.simulate(tracking.Case(end=end), mode, ADAPTIVE)
            score = reduce(result)
            self.assertTrue(score["pass"], score)
            self.assertLess(score["worst_tail_abs_deg"], 0.10)
            self.assertLess(score["motor_pp_Nm"], 0.05)

    def test_no_power(self):
        for obj in ["empty", "cylinder"]:
            c = Test(
                shape=obj,
                duration=2.0,
                init="flat" if obj == "empty" else "ready",
                mode="start_off" if obj == "empty" else "cut",
            )
            info, trace = simulate(c)
            self.assertIsNone(mj.get_mjcb_passive())
            self.assertFalse(trace["tau"][c.dark : int(trace["stop"])].any())
            self.assertFalse(trace["feed"][c.dark : int(trace["stop"])].any())
            self.assertEqual(info["external"], 0.0)
            self.assertLess(info["actuator_replay_error_Nm"], 1.0e-10)
            self.assertGreater(info["min_normal_N"], 5.0)
            self.assertTrue(info["opened"])
            self.assertLess(info["reopen_tail_max_abs_deg"], 0.15)
            self.assertEqual(info["firmware_violations"], 0)
            if obj == "empty":
                self.assertTrue(info["compresses_palm"])
            else:
                self.assertTrue(info["retained"])
                self.assertGreater(info["min_opposed_x_N"], 5.0)
                self.assertEqual(info["support_peak_N"], 0.0)


if __name__ == "__main__":
    unittest.main()
