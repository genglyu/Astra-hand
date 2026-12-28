"""NumPy-only camera inference on the CPU. Does not communicate with hardware."""

from pathlib import Path

import numpy as np
from optics import H, W, measure
from sight import SETUPS, Linear, extract, unit


def decide(net, mode, g, x):
    """Map image features to an estimated state, then to one of ten motor sequences."""
    key = f"{mode}{g}_"
    obs = Linear.load(net, key + "tracker_")(x)[0]
    z = np.clip((obs - net[key + "mu"]) * net[key + "scale"], -5.0, 5.0)
    for i in range(3):
        z = z @ net[key + f"w{i}"] + net[key + f"b{i}"]
        if i < 2:
            z = np.maximum(z, 0.0)
    return obs, int(z.argmax())


class CameraPolicy:
    """One profile per sensor configuration. Process measurements in acquisition order."""

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as f:
            self.net = dict(f)
        self.mode = str(self.net["mode"])
        self.gates = tuple(map(int, self.net["gates"]))
        self.required = {t: self.net[f"frames{i}"] for i, t in enumerate(self.gates)}
        self.frames = {}
        self.latest = -1
        self.next_gate = 0
        self.targets = self.net["base"].copy()

    def ingest(self, view, stamp, rgb, depth=None):
        if rgb.shape != (H, W, 3) or rgb.dtype != np.uint8:
            raise ValueError("Expected uint8 RGB frames at 480 by 360")
        if (
            view == 2
            and SETUPS[self.mode].depth
            and (depth is None or depth.shape != (H, W) or not np.isfinite(depth).all())
        ):
            raise ValueError("Expected registered head depth in metres")
        if stamp < 0 or not isinstance(stamp, (int, np.integer)):
            raise ValueError("Timestamps must be nonnegative integer milliseconds")
        m, h = measure(rgb, depth)
        self.frames[view, stamp] = (m, h.astype(np.float16))

    def step(self, t):
        if self.next_gate >= len(self.gates) or self.gates[self.next_gate] != t:
            raise ValueError("Advance through the four control times in order")
        g = self.next_gate
        self.next_gate += 1
        required = self.required[t]
        if not np.all(required[:, 1] <= t - 20):
            raise ValueError("Input schedule violates latency")
        valid = all(tuple(k) in self.frames for k in required)
        choice = 0
        state = None
        if valid:
            stamps = {
                int(c): required[required[:, 0] == c, 1]
                for c in np.unique(required[:, 0])
            }

            def read(c, times):
                return tuple(
                    np.stack(a)[None]
                    for a in zip(*(self.frames[c, int(i)] for i in times))
                )

            x, _ = extract(SETUPS[self.mode], stamps, read)
            state, choice = decide(self.net, self.mode, g, x)
        # Incomplete image sets retain the initial fixed plan for this segment.
        if valid:
            segment = self.net[f"bank{g}"][choice]
            start = t // 2
            self.targets[start : start + len(segment), self.net["cols"]] = segment
        self.frames = {k: v for k, v in self.frames.items() if k[1] > t - 20}
        self.latest = t
        return {
            "gate": t,
            "choice": choice,
            "missing": not valid,
            "center_m": None if not valid else state[:3].tolist(),
            "axis": None if not valid else unit(state[3:6]).tolist(),
        }


def replay(path):
    policy = CameraPolicy(path / "mono25.npz")
    with np.load(path / "frames.npz", allow_pickle=False) as saved:
        images = dict(saved)
    for t in policy.gates:
        for c, s in reversed(policy.required[t]):
            policy.ingest(int(c), int(s), images[f"rgb_{c}_{s}"])
        out = policy.step(t)
        print(
            t,
            "ms",
            out["choice"],
            "center mm",
            (np.asarray(out["center_m"]) * 1000).round(3),
        )
    np.testing.assert_array_equal(policy.targets, images["expected_commands"])
    print("Commands verified", policy.targets.shape)


if __name__ == "__main__":
    replay(Path(__file__).resolve().parent)
