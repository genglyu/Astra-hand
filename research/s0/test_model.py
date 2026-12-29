"""CPU-only contract checks. No simulation or training."""

import unittest
from pathlib import Path

import numpy as np
import torch

from .model import AXES, HandS0, Intent, history, project
from .reward import Costs, reward


class ContractTests(unittest.TestCase):
    def test_no_future_commands_or_measurements(self):
        q = torch.arange(90 * AXES).float().view(-1, AXES)
        sent = q + 1
        t = torch.tensor([65])
        x = history(q, sent, t)
        self.assertTrue(torch.equal(x[0, :, -1, 1], sent[0]))
        sent[65:] = float("nan")
        q[66:] = float("nan")
        self.assertTrue(torch.equal(x, history(q, sent, t)))
        with self.assertRaises(ValueError):
            history(q, sent, torch.tensor([64]))

    @torch.no_grad()
    def test_archived_shapes(self):
        # Historical commands serve only as previous setpoints, not ground truth.
        edge = Path(__file__).resolve().parents[2] / "deploy/hand_edge"
        net = HandS0().eval()
        for run in (0, 1):
            with (
                np.load(edge / f"sensors_{run}.npz") as sensors,
                np.load(edge / f"expected_{run}.npz") as commands,
            ):
                for segment, key in (("picking", "pick"), ("turning", "turn")):
                    q = torch.tensor(sensors[segment], dtype=torch.float32)
                    u = torch.tensor(commands[key], dtype=torch.float32)
                    ticks = torch.arange(65, len(q), 2)
                    x = history(q, u, ticks)
                    ref = u[ticks - 1]
                    bounds = torch.full_like(ref, 0.01)
                    mode = ticks % len(Intent)  # Exercise all encodings, no labels.
                    action, contact, risk = net(x, ref, -bounds, bounds, mode)
                    self.assertEqual(contact.shape, (len(x), 5))
                    self.assertEqual(risk.shape, (len(x), 1))
                    self.assertTrue(
                        torch.isfinite(contact).all() and torch.isfinite(risk).all()
                    )
                    self.assertTrue(torch.equal(action, torch.zeros_like(ref)))

    def test_projection(self):
        v = torch.ones(1, AXES)
        action = v.clone()
        action[:, 1] = -1
        high = v.clone()
        high[:, 0] = 0
        ref = v * 0.97
        out = project(action, ref, -v, high, ref, -v, v, v * 0.1)
        self.assertTrue(torch.allclose(out[0, :3], torch.tensor([0.97, 0.87, 1.0])))
        with self.assertRaises(ValueError):
            project(v, v, 0 * v, 0 * v, 0 * v, -v, v, 0.1 * v)
        with self.assertRaises(ValueError):
            project(v * float("nan"), ref, -v, v, ref, -v, v, v)

    def test_reward(self):
        c = Costs(0, 0.3, 0, 0, 0.5, 0, 0)
        self.assertAlmostEqual(reward(c, dt_s=0.002), 2 * reward(c, dt_s=0.001))
        self.assertGreater(reward(c, dt_s=0.002, success=True), 0)
        self.assertLess(reward(c, dt_s=0.002, failure=True), -7)
        with self.assertRaises(ValueError):
            reward(c, dt_s=0.002, success=True, failure=True)
        with self.assertRaises(ValueError):
            reward(Costs(0, 0, 0, float("nan"), 0, 0, 0), dt_s=0.002)


if __name__ == "__main__":
    unittest.main()
