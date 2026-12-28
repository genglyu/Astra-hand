"""Exercise the delayed camera controller off robot, with no dynamics engine."""

from pathlib import Path
from time import perf_counter

import numpy as np
from spin_camera import Agent


def test(path):
    agent = Agent(path / "spin_feedback.npz", retain=True)
    with np.load(path / "example.npz") as data:
        times = data["when_ms"]
        frames = {k: v for k, v in zip(times, data["rgb"])}
        now = int(times[-1] + 20)
        cold = agent.net["steer"][int(agent.net["steerfallback"])]
        for _ in range(3):
            motion, _idx, valid, _pred = agent.step(now, frames)
        t = perf_counter()
        for _ in range(40):
            motion, _idx, valid, _pred = agent.step(now, frames)
        print(
            "Mean CPU time per 3-frame decision (ms)",
            round((perf_counter() - t) * 25.0, 3),
        )
        np.testing.assert_allclose(data["command_rad"], motion, rtol=0.0, atol=1.0e-10)
        assert valid.all() and motion.shape == (240, 22)
        # Neither a motor fallback nor command retention supplies a position estimate.
        held, _act, mask, pose = agent.step(now + 480, {})
        np.testing.assert_array_equal(motion, held)
        assert np.isnan(pose).all() and not mask.any()
        blind, _, mask, pose = agent.step(now + 960, {})
        np.testing.assert_array_equal(cold, blind)
        assert np.isnan(pose).all() and not mask.any()
        stop, _, _, _ = agent.step(now + 1440, {}, stop=True)
        assert stop.shape == (360, 22)
        print("Passed RGB, single-window hold, prolonged loss, stop")


if __name__ == "__main__":
    test(Path(__file__).resolve().parent)
