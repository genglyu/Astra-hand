"""Desk regression tests with synthetic packets only. No RGB logs or physics."""

import sys
import unittest
from types import SimpleNamespace

import numpy as np
from desk_analysis import selected
from desk_once import once_only
from desk_readout import predict, variable_history
from desk_score import per_placement
from desk_segments import Pairs, decision, split
from desk_signals import Packet
from monitor import load
from observer import STEPS
from turn_sense import REVISE

D = [14.0, 14.0, 0.7, 38.0]


def fresh(t=100, side=1, order=1, probe=14.0, revision=14.0, retained=True):
    info = {"side": side, "direction": order}
    return [
        {"t": t - 1, "state": "transfer", **info},
        {
            "t": t,
            "state": "spin",
            **info,
            "probe_ms": 80,
            "probe_valid": 3,
            "received": 86,
            "readable": 86,
            "retained": retained,
            "forecast": {"readable": 84, "approved": True},
            "before": [D[0], probe, *D[2:]],
            "after": [D[0], revision, *D[2:]],
        },
    ]


def repeat():
    e = fresh()[1]
    return [
        {"t": 3540, "state": "retained"},
        e | {"t": 3540, "probe_ms": 0, "received": 84, "readable": 84},
    ]


def packet(s, serial=0):
    model = load()[0]
    q = np.zeros((STEPS, 22))
    q[:, 13:] = model["base_q"][:, :9]
    u = q.copy()
    u[1:, 13:] += model["base_q"][1:, 18:]
    return Packet(
        serial,
        s,
        q,
        u,
        model["base_px"][::2],
        np.array([s.event["before"], s.event["after"]]),
    )


def signals(v):
    return {
        "flags": np.ones((len(v), STEPS, 4)),
        "valid": np.ones((len(v), STEPS), bool),
        "width": np.ones((len(v), STEPS, 3, 2)),
        "age": np.full((len(v), STEPS), 20),
        "properties": np.stack([np.tile([item, 14, 0.7], (STEPS, 1)) for item in v]),
    }


class TestDesk(unittest.TestCase):
    def test_release_switch(self):
        history = fresh() + repeat() + fresh(8000, 0, -1, -14, -14)
        s = split(history, 12000)
        self.assertEqual([(v.segment, v.turn) for v in s], [(0, 0), (0, 1), (1, 0)])
        packets = list(map(packet, s))
        actor = np.stack([p.actor for p in packets])
        _, values, reports = variable_history(packets, signals([14, 14, -14]), actor)
        self.assertTrue((reports[:2, 12:] == 1).all())
        self.assertTrue((reports[-1, 12:] == -1).all())
        np.testing.assert_allclose(values[-1, 12:, 1], -14.0)

    def test_illegal_inheritance(self):
        for key, value in (
            ("side", 0),
            ("direction", -1),
            ("t", 3541),
            ("before", [14, 0, 0.7, 38]),
        ):
            seq = fresh() + repeat()
            seq[-1][key] = value
            with self.assertRaises(ValueError):
                split(seq, 8000)
        with self.assertRaises(ValueError):
            split(fresh(retained=False) + repeat(), 8000)
        with self.assertRaises(ValueError):
            variable_history(
                [packet(split(fresh() + repeat(), 8000)[1])],
                signals([14]),
                np.array([[D] * STEPS]),
            )

    def test_probe_lock_and_revision(self):
        p = packet(split(fresh(probe=0.0), 4000)[0])
        used, _, reports = variable_history([p], signals([14]), p.actor[None])
        self.assertTrue(used[:, REVISE:].all())
        self.assertFalse(reports.any())
        other = packet(split(fresh(revision=-14.0), 4000)[0])
        _, _, reports = variable_history([other], signals([14]), other.actor[None])
        self.assertTrue((reports[:, 12:REVISE] == 1).all())
        self.assertFalse(reports[:, REVISE:].any())

    def test_duplicate_actor_source(self):
        # Numerically equal values from an actual update are two sources.
        p = packet(split(fresh(probe=6.5, revision=6.5), 4000)[0])
        y = signals([2.1])
        used, _, sign = variable_history([p], y, p.actor[None])
        base = SimpleNamespace(report=sign, used=used, y=y)
        result, _, duplicate, _ = once_only([p], base)
        self.assertTrue(duplicate[0, :REVISE].all())
        self.assertFalse(duplicate[0, REVISE:].any())
        self.assertEqual((sign[0, 12], result[0, 12]), (1, 0))
        p.images[:19] = np.nan
        _, _, duplicate, _ = once_only([p], base)
        self.assertTrue(duplicate.all())

    def test_no_future_actor_or_physics(self):
        a, b = [packet(split(seq, 4000)[0]) for seq in (fresh(), fresh(revision=-14.0))]
        assets = load(dual=True)
        x = predict([a], assets)
        y = predict([b], assets)
        for name in ("old", "sign", "values", "report", "lead_ok"):
            np.testing.assert_array_equal(
                getattr(x, name)[:, :REVISE], getattr(y, name)[:, :REVISE]
            )
        self.assertFalse(np.array_equal(x.old[:, REVISE:], y.old[:, REVISE:]))
        predict([a, b], assets, blind=True)
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("mujoco", sys.modules)

    def test_blank_unknown_and_double_failure(self):
        series = split(fresh(), 4000)
        rows = [
            {
                "id": i,
                "case": {"group": "a", "sign": s, "pair": 0, "z": [14, 14 * s, 0.7]},
                "transferred": False,
                "sensor_stop": False,
                "spin": [{"success": False, "prefix_safe": False}],
            }
            for i, s in enumerate((-1, 1))
        ]
        self.assertEqual(decision(rows[0], series, 0)["both_invalid"], 1)
        data = [
            per_placement("x", rows[0], [], [], [], None),
            per_placement("x", rows[1], series, [], [], None),
        ]
        self.assertIsNone(data[1]["sensor_ever"])
        result = selected(data, np.ones(2, bool), Pairs(rows))
        self.assertEqual(result["no_spin"], 1)
        self.assertEqual(result["not_saved"], 1)
        self.assertEqual(result["sensor"]["silent_observed"], 0)
        self.assertEqual(result["stops"]["fusion"]["known_no_call"], 1)


if __name__ == "__main__":
    unittest.main()
